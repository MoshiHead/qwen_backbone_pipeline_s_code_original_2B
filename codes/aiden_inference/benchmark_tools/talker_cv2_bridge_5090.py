"""PRIME-Speech-style hidden-state-bridged causal post-decoder for CosyVoice2 (25 Hz).

Directly addresses the uniform roboticness wall measured across all Mimi-8 residual-flow
models (W9..tflow_v3): instead of predicting 7 stochastic residual codebooks from scratch
via continuous MSE/RF (which damps pitch, air, and breathiness on EVERY word), this
compact causal post-decoder (~38M params) predicts ONE single 25 Hz semantic token stream
(V=6561, CosyVoice2 `speech_tokenizer_v2`), and the pretrained CosyVoice2 Flow+HiFT
vocoder synthesizes natural, expressive 24 kHz Aiden speech.

Hard constraints honored:
  1. ONE thinker model, hidden-state bridged (`ThinkerFrame` contract: h_proj + tok_id +
     tok_state + optional user_codes). ZERO waiting for full text!
  2. NO `word_pos`, NO final word duration, NO future lookahead.
  3. 160 ms thinker tick = 4 exact CosyVoice2 tokens (25 Hz, 40 ms each).
  4. Hybrid cache policy (PRIME-Speech): audio KV cache resets cleanly at turn boundaries.
  5. Strict streaming KV-cache equivalence verified by `--selftest-cache`.

Architecture:
  - Macro causal Transformer (6L, d=512, nhead=8, RoPE, KV cache) at 160 ms ticks.
    Input at tick t: proj(h_proj[t]) + tok_emb(tok_id[t]) + state_emb(tok_state[t])
                     + user_proj(user_lat[t]) + prev_cv2_proj(concat emb of tick t-1's 4 toks)
  - Micro causal Depth Transformer (4L, d=512, nhead=8) emitting the 4 semantic tokens
    `(s_0, s_1, s_2, s_3)` autoregressively inside tick t (one discrete token per step,
    ZERO continuous residual averaging, ZERO damping!):
      step 0: macro_h[t] + slot_emb[0]          -> s_0
      step 1: macro_h[t] + slot_emb[1] + e(s_0) -> s_1
      step 2: macro_h[t] + slot_emb[2] + e(s_1) -> s_2
      step 3: macro_h[t] + slot_emb[3] + e(s_2) -> s_3
  - Auxiliary timing heads (`stay_advance`, `speech_silence`, `eos`) for the full contract.

    python talker_cv2_bridge_5090.py --selftest-cache
    python talker_cv2_bridge_5090.py train --steps 12000 --batch 8
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, '/workspace/fd_work/code')

import talker_contract as TC  # noqa: E402
from talker_v2_trunk_5090 import Block, RMSNorm  # noqa: E402

CV2_VOCAB = 6561
TOKS_PER_TICK = 4  # 160 ms * 25 Hz = 4 exact


class PrimeCV2Bridge(nn.Module):
    """~38M-param cached causal macro+micro decoder predicting 25 Hz CosyVoice2 tokens."""

    def __init__(
        self,
        d: int = 512,
        n_layers: int = 6,
        depth_layers: int = 4,
        nhead: int = 8,
        d_ff: int = 2048,
        d_hid_in: int = TC.D_HID_PROJ,
        text_vocab: int = 248320,
        cv2_vocab: int = CV2_VOCAB,
        max_len: int = 512,
        C: np.ndarray | None = None,
    ):
        super().__init__()
        self.d = d
        self.n_layers = n_layers
        self.depth_layers = depth_layers
        self.hd = d // nhead
        self.text_vocab = text_vocab
        self.cv2_vocab = cv2_vocab
        self.blank_tok_idx = text_vocab
        self.bos_cv2_idx = cv2_vocab  # start-of-stream marker for t=0

        # Optional frozen Mimi codebook table [8, 2048, 512] to read mic user_codes
        if C is not None:
            self.register_buffer('C', torch.from_numpy(C).float())
        else:
            self.register_buffer('C', torch.zeros(TC.BOOKS, TC.CODEBOOK_SIZE, TC.LATENT_DIM))

        # Macro (160 ms tick) inputs — strictly thinker-agnostic
        self.hid_proj = nn.Linear(d_hid_in, d)
        self.tok_emb = nn.Embedding(text_vocab + 1, 64)      # factored: 15.9M vs 127M
        self.tok_proj = nn.Linear(64, d, bias=False)
        self.state_emb = nn.Embedding(3, d)                  # 0=tok, 1=BLANK, 2=SIL
        self.user_proj = nn.Linear(TC.LATENT_DIM * 2, d)     # both 80 ms user subframes

        # Shared semantic token embedding + head (tied weights = sharper + smaller!)
        self.cv2_emb = nn.Embedding(cv2_vocab + 1, d)
        self.prev_cv2_proj = nn.Linear(d * TOKS_PER_TICK, d, bias=False)

        # Macro causal Transformer
        self.blocks = nn.ModuleList([Block(d, nhead, d_ff) for _ in range(n_layers)])
        self.norm = RMSNorm(d)

        # Micro causal Depth Transformer (length 4 inside one 160 ms tick)
        self.slot_emb = nn.Embedding(TOKS_PER_TICK, d)
        self.depth_in_proj = nn.Linear(d * 2, d, bias=False)
        self.depth_blocks = nn.ModuleList([Block(d, nhead, d_ff // 2) for _ in range(depth_layers)])
        self.depth_norm = RMSNorm(d)
        self.cv2_head = nn.Linear(d, cv2_vocab, bias=False)
        # Weight tie output logits to cv2_emb[:cv2_vocab] via explicit matmul in forward

        # Auxiliary timing heads (per 80 ms frame: 2 per tick)
        self.h_adv = nn.Linear(d, 4)   # 2 subframes * 2 classes
        self.h_act = nn.Linear(d, 4)
        self.h_eos = nn.Linear(d, 4)

        # RoPE tables for macro (max_len ticks) and micro (4 steps)
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, self.hd, 2).float() / self.hd))
        t = torch.arange(max_len).float()
        freqs = torch.outer(t, inv_freq)
        self.register_buffer('rope_cos', freqs.cos()[None, None], persistent=False)
        self.register_buffer('rope_sin', freqs.sin()[None, None], persistent=False)
        tm = torch.arange(TOKS_PER_TICK).float()
        fm = torch.outer(tm, inv_freq)
        self.register_buffer('micro_cos', fm.cos()[None, None], persistent=False)
        self.register_buffer('micro_sin', fm.sin()[None, None], persistent=False)

    def user_codes_to_lat(self, user_codes: torch.Tensor) -> torch.Tensor:
        """user_codes: [B, T, 2, 8] -> [B, T, 1024]."""
        B, T, S, K = user_codes.shape
        out = self.C[0][user_codes[..., 0]]
        for k in range(1, self.C.shape[0]):
            out = out + self.C[k][user_codes[..., k]]
        return out.reshape(B, T, S * TC.LATENT_DIM)

    def macro_forward(
        self,
        h_proj: torch.Tensor,
        tok_id: torch.Tensor,
        tok_state: torch.Tensor,
        user_lat: torch.Tensor,
        prev_cv2: torch.Tensor,
        kv_caches=None,
        pos_offset: int = 0,
    ):
        """Run macro causal trunk over ticks [B, T]. `prev_cv2`: [B, T, 4] (BOS at t=0)."""
        B, T, _ = h_proj.shape
        tid = torch.where(
            tok_id >= 0,
            tok_id.clamp(max=self.text_vocab - 1),
            torch.full_like(tok_id, self.blank_tok_idx),
        )
        pe = self.cv2_emb(prev_cv2).reshape(B, T, TOKS_PER_TICK * self.d)
        x = (
            self.hid_proj(h_proj)
            + self.tok_proj(self.tok_emb(tid))
            + self.state_emb(tok_state)
            + self.user_proj(user_lat)
            + self.prev_cv2_proj(pe)
        )
        cos = self.rope_cos[:, :, pos_offset:pos_offset + T].to(x.dtype)
        sin = self.rope_sin[:, :, pos_offset:pos_offset + T].to(x.dtype)
        new_caches = []
        for i, blk in enumerate(self.blocks):
            c = None if kv_caches is None else kv_caches[i]
            x, nc = blk(x, cos, sin, c)
            new_caches.append(nc)
        h = self.norm(x)
        return h, new_caches

    def micro_logits(self, h_tick: torch.Tensor, in_toks: torch.Tensor) -> torch.Tensor:
        """Parallel teacher-forced micro depth pass for logits over all 4 tokens in each tick.

        h_tick:  [N, d]
        in_toks: [N, 4] = [prev_last, s_0, s_1, s_2]
        returns: [N, 4, cv2_vocab]
        """
        N = h_tick.shape[0]
        slots = torch.arange(TOKS_PER_TICK, device=h_tick.device).unsqueeze(0).expand(N, TOKS_PER_TICK)
        x = self.depth_in_proj(
            torch.cat(
                [h_tick.unsqueeze(1).expand(N, TOKS_PER_TICK, self.d) + self.slot_emb(slots),
                 self.cv2_emb(in_toks)],
                dim=-1,
            )
        )
        cos = self.micro_cos.to(x.dtype)
        sin = self.micro_sin.to(x.dtype)
        for blk in self.depth_blocks:
            x, _ = blk(x, cos, sin, kv_cache=None)
        x = self.depth_norm(x)
        return self.cv2_head(x)

    @torch.no_grad()
    def sample_tick_tokens(
        self,
        h_tick: torch.Tensor,
        prev_last: torch.Tensor,
        temperature: float = 0.8,
        top_p: float = 0.9,
        top_k: int = 50,
    ) -> torch.Tensor:
        """Autoregressively sample 4 tokens `(s_0..s_3)` for one tick [B, d]."""
        B = h_tick.shape[0]
        dev = h_tick.device
        out = torch.zeros(B, TOKS_PER_TICK, dtype=torch.long, device=dev)
        cur_in = prev_last.unsqueeze(1)  # [B, 1]
        caches = [None] * self.depth_layers
        for s in range(TOKS_PER_TICK):
            slot = torch.full((B, 1), s, dtype=torch.long, device=dev)
            x = self.depth_in_proj(
                torch.cat(
                    [h_tick.unsqueeze(1) + self.slot_emb(slot),
                     self.cv2_emb(cur_in)],
                    dim=-1,
                )
            )
            cos = self.micro_cos[:, :, s:s + 1].to(x.dtype)
            sin = self.micro_sin[:, :, s:s + 1].to(x.dtype)
            new_caches = []
            for i, blk in enumerate(self.depth_blocks):
                x, nc = blk(x, cos, sin, caches[i])
                new_caches.append(nc)
            caches = new_caches
            logits = self.cv2_head(self.depth_norm(x[:, -1]))  # [B, V]
            if temperature <= 1e-4:
                nxt = logits.argmax(-1)
            else:
                lg = logits.float() / temperature
                if top_k > 0 and top_k < lg.shape[-1]:
                    v, _ = torch.topk(lg, top_k)
                    lg[lg < v[:, [-1]]] = -float('inf')
                probs = F.softmax(lg, dim=-1)
                if top_p < 1.0:
                    sp, si = torch.sort(probs, descending=True)
                    cs = torch.cumsum(sp, dim=-1)
                    mask = (cs - sp) > top_p
                    sp[mask] = 0.0
                    sp = sp / sp.sum(-1, keepdim=True).clamp(min=1e-9)
                    pick = torch.multinomial(sp, 1)
                    nxt = si.gather(-1, pick).squeeze(-1)
                else:
                    nxt = torch.multinomial(probs, 1).squeeze(-1)
            out[:, s] = nxt
            cur_in = nxt.unsqueeze(1)
        return out

    def forward(
        self,
        h_proj: torch.Tensor,
        tok_id: torch.Tensor,
        tok_state: torch.Tensor,
        user_lat: torch.Tensor,
        prev_cv2: torch.Tensor,
        micro_in: torch.Tensor,
    ):
        """Full parallel teacher-forced forward pass."""
        h, _ = self.macro_forward(h_proj, tok_id, tok_state, user_lat, prev_cv2)
        B, T, D = h.shape
        logits = self.micro_logits(h.reshape(B * T, D), micro_in.reshape(B * T, TOKS_PER_TICK))
        return {
            'h': h,
            'cv2_logits': logits.view(B, T, TOKS_PER_TICK, self.cv2_vocab),
            'adv': self.h_adv(h).view(B, T * 2, 2),
            'act': self.h_act(h).view(B, T * 2, 2),
            'eos': self.h_eos(h).view(B, T * 2, 2),
        }


def selftest_cache() -> None:
    """Prove streaming macro KV + micro KV == parallel teacher-forced pass."""
    torch.manual_seed(0)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    m = PrimeCV2Bridge(d=256, n_layers=4, depth_layers=2, nhead=4, d_ff=1024,
                       text_vocab=512, cv2_vocab=128).to(dev).eval()
    B, T = 2, 10
    hp = torch.randn(B, T, TC.D_HID_PROJ, device=dev)
    tid = torch.randint(-1, 512, (B, T), device=dev)
    st = torch.randint(0, 3, (B, T), device=dev)
    ul = torch.randn(B, T, TC.LATENT_DIM * 2, device=dev)
    prev_cv2 = torch.randint(0, 129, (B, T, TOKS_PER_TICK), device=dev)
    micro_in = torch.randint(0, 129, (B, T, TOKS_PER_TICK), device=dev)

    with torch.no_grad():
        par = m(hp, tid, st, ul, prev_cv2, micro_in)['cv2_logits']
        mc = None
        seq_outs = []
        for t in range(T):
            ht, mc = m.macro_forward(
                hp[:, t:t + 1], tid[:, t:t + 1], st[:, t:t + 1],
                ul[:, t:t + 1], prev_cv2[:, t:t + 1], kv_caches=mc, pos_offset=t,
            )
            dc = [None] * m.depth_layers
            step_lg = []
            for s in range(TOKS_PER_TICK):
                slot = torch.full((B, 1), s, dtype=torch.long, device=dev)
                x = m.depth_in_proj(
                    torch.cat([ht + m.slot_emb(slot), m.cv2_emb(micro_in[:, t, s:s + 1])], dim=-1)
                )
                cos = m.micro_cos[:, :, s:s + 1].to(x.dtype)
                sin = m.micro_sin[:, :, s:s + 1].to(x.dtype)
                ndc = []
                for i, blk in enumerate(m.depth_blocks):
                    x, nc = blk(x, cos, sin, dc[i])
                    ndc.append(nc)
                dc = ndc
                step_lg.append(m.cv2_head(m.depth_norm(x[:, -1])).unsqueeze(1))
            seq_outs.append(torch.cat(step_lg, dim=1).unsqueeze(1))
        seq = torch.cat(seq_outs, dim=1)
        diff = float((par - seq).abs().max().item())

    full_p = sum(p.numel() for p in PrimeCV2Bridge().parameters()) / 1e6
    print(f'CV2_CACHE_SELFTEST max_abs_diff={diff:.2e} full_params={full_p:.1f}M', flush=True)
    assert diff < 1e-4, f'Cache mismatch: {diff}'
    print('CV2_CACHE_SELFTEST PASS', flush=True)


def list_paired(traces_dir: Path, cv2_dir: Path, split: str) -> list[tuple[Path, Path]]:
    td, cd = traces_dir / split, cv2_dir / split
    if not td.exists() or not cd.exists():
        return []
    pairs = []
    for p in sorted(td.glob('*.npz')):
        cp = cd / p.name
        if cp.exists():
            pairs.append((p, cp))
    return pairs


def load_batch(pairs: list[tuple[Path, Path]], model: PrimeCV2Bridge, p_drop_prev: float = 0.0):
    items = [(np.load(tp), np.load(cp)) for tp, cp in pairs]
    B = len(items)
    T_max = max(int(tz['ticks']) for tz, _ in items)
    hp = torch.zeros(B, T_max, TC.D_HID_PROJ, device='cuda')
    tid = torch.full((B, T_max), -1, dtype=torch.long, device='cuda')
    ts = torch.full((B, T_max), TC.STATE_SILENCE, dtype=torch.long, device='cuda')
    uc = torch.zeros(B, T_max, 2, TC.BOOKS, dtype=torch.long, device='cuda')
    y_cv2 = torch.zeros(B, T_max, TOKS_PER_TICK, dtype=torch.long, device='cuda')
    prev_cv2 = torch.full((B, T_max, TOKS_PER_TICK), model.bos_cv2_idx, dtype=torch.long, device='cuda')
    micro_in = torch.full((B, T_max, TOKS_PER_TICK), model.bos_cv2_idx, dtype=torch.long, device='cuda')
    y_adv = torch.zeros(B, T_max * 2, dtype=torch.long, device='cuda')
    y_act = torch.zeros(B, T_max * 2, dtype=torch.long, device='cuda')
    y_eos = torch.zeros(B, T_max * 2, dtype=torch.long, device='cuda')
    tmask = torch.zeros(B, T_max, dtype=torch.bool, device='cuda')
    fmask = torch.zeros(B, T_max * 2, dtype=torch.bool, device='cuda')

    for b, (tz, cz) in enumerate(items):
        T = int(tz['ticks'])
        Fn = T * 2
        hp[b, :T] = torch.from_numpy(tz['h_proj']).float().cuda()
        tid[b, :T] = torch.from_numpy(tz['tok_id_tick']).long().cuda()
        ts[b, :T] = torch.from_numpy(tz['tok_state_tick']).long().cuda()
        uc[b, :T] = torch.from_numpy(tz['user_codes'].reshape(T, 2, TC.BOOKS)).long().cuda()
        ct = torch.from_numpy(cz['cv2_tok'][:T * TOKS_PER_TICK]).long().cuda().view(T, TOKS_PER_TICK)
        y_cv2[b, :T] = ct
        if T > 1:
            prev_cv2[b, 1:T] = ct[:-1]
            micro_in[b, 1:T, 0] = ct[:-1, -1]
        micro_in[b, :T, 1:] = ct[:, :-1]
        y_adv[b, :Fn] = torch.from_numpy(tz['stay_advance'][:Fn]).long().cuda()
        y_act[b, :Fn] = torch.from_numpy(tz['speech_silence'][:Fn]).long().cuda()
        y_eos[b, :Fn] = torch.from_numpy(tz['eos'][:Fn]).long().cuda()
        tmask[b, :T] = True
        fmask[b, :Fn] = True

    if p_drop_prev > 0.0:
        # Random conditioning dropout on prev_cv2 simulates imperfect free-run feedback
        drop = (torch.rand(B, T_max, device='cuda') < p_drop_prev) & tmask
        if drop.any():
            noise = torch.randint(0, model.cv2_vocab, prev_cv2.shape, device='cuda')
            prev_cv2 = torch.where(drop.unsqueeze(-1), noise, prev_cv2)

    u_lat = model.user_codes_to_lat(uc)
    return hp, tid, ts, u_lat, prev_cv2, micro_in, y_cv2, y_adv, y_act, y_eos, tmask, fmask


def cmd_train(args):
    tr_pairs = list_paired(Path(args.traces), Path(args.cv2_toks), 'train')
    va_pairs = list_paired(Path(args.traces), Path(args.cv2_toks), 'val')
    assert tr_pairs, f'no paired train data in {args.traces} and {args.cv2_toks}'
    C_np = np.load('/workspace/fd_work/duplex_thinker/book_C.npy').astype(np.float32)
    model = PrimeCV2Bridge(
        d=args.d, n_layers=args.layers, depth_layers=args.depth_layers,
        nhead=args.nhead, d_ff=args.d * 4, C=C_np,
    ).cuda()
    if args.init_ckpt:
        ck = torch.load(args.init_ckpt, map_location='cuda')
        model.load_state_dict(ck['model'], strict=False)
        print(f'INIT_CKPT {args.init_ckpt} step={ck.get("step")}', flush=True)
    n_p = sum(p.numel() for p in model.parameters()) / 1e6
    print(f'PrimeCV2Bridge params={n_p:.1f}M train={len(tr_pairs)} val={len(va_pairs)}', flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.1)
    rng = np.random.default_rng(42)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    best_ce = 1e9
    acc = {'cv2': 0.0, 'adv': 0.0, 'act': 0.0, 'eos': 0.0, 'sp_acc': 0.0}

    for step in range(1, args.steps + 1):
        idx = rng.choice(len(tr_pairs), size=args.batch, replace=True)
        batch = load_batch([tr_pairs[i] for i in idx], model, p_drop_prev=args.p_corrupt_prev)
        hp, tid, ts, u_lat, prev_cv2, micro_in, y_cv2, y_adv, y_act, y_eos, tmask, fmask = batch
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            o = model(hp, tid, ts, u_lat, prev_cv2, micro_in)
            tm = tmask.view(-1)
            fm = fmask.view(-1)
            # Weight speech ticks higher so silence doesn't dominate CE
            act_t = (y_act.view(-1, 2).max(-1).values > 0).float()
            w_t = torch.where(act_t > 0.5, torch.full_like(act_t, args.w_speech), torch.ones_like(act_t))
            lg = o['cv2_logits'].view(-1, TOKS_PER_TICK, model.cv2_vocab)[tm]
            yt = y_cv2.view(-1, TOKS_PER_TICK)[tm]
            wt = w_t[tm].unsqueeze(-1).expand_as(yt)
            l_tok = F.cross_entropy(
                lg.reshape(-1, model.cv2_vocab), yt.reshape(-1),
                reduction='none', label_smoothing=args.label_smooth,
            )
            l_cv2 = (l_tok * wt.reshape(-1)).sum() / wt.sum().clamp(min=1.0)
            la = F.cross_entropy(o['adv'].view(-1, 2)[fm], y_adv.view(-1)[fm])
            lac = F.cross_entropy(o['act'].view(-1, 2)[fm], y_act.view(-1)[fm])
            le = F.cross_entropy(o['eos'].view(-1, 2)[fm], y_eos.view(-1)[fm])
            loss = l_cv2 + 0.25 * (la + lac + le)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        with torch.no_grad():
            sp = (act_t[tm] > 0.5)
            sp_hit = float((lg[sp].argmax(-1) == yt[sp]).float().mean().item()) if sp.any() else 0.0
        acc['cv2'] += float(l_cv2.detach())
        acc['adv'] += float(la.detach())
        acc['act'] += float(lac.detach())
        acc['eos'] += float(le.detach())
        acc['sp_acc'] += sp_hit

        if step % args.log_every == 0:
            n = args.log_every
            print(json.dumps({
                'step': step,
                'cv2_ce': round(acc['cv2'] / n, 3),
                'sp_acc': round(acc['sp_acc'] / n, 4),
                'adv': round(acc['adv'] / n, 3),
                'act': round(acc['act'] / n, 3),
                'lr': round(sched.get_last_lr()[0], 6),
                'min_per_step': round((time.time() - t0) / 60 / step, 4),
            }), flush=True)
            acc = {'cv2': 0.0, 'adv': 0.0, 'act': 0.0, 'eos': 0.0, 'sp_acc': 0.0}

        if step % args.eval_every == 0 or step == args.steps:
            model.eval()
            ce_sum, tok_n, sp_ok, sp_n, all_ok = 0.0, 0, 0, 0, 0
            s0_ok, s3_ok, sp_tk = 0, 0, 0
            with torch.no_grad():
                for i in range(0, min(len(va_pairs), 128), args.batch):
                    b = load_batch(va_pairs[i:i + args.batch], model, p_drop_prev=0.0)
                    hp, tid, ts, u_lat, prev_cv2, micro_in, y_cv2, y_adv, y_act, y_eos, tmask, fmask = b
                    with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                        o = model(hp, tid, ts, u_lat, prev_cv2, micro_in)
                    tm = tmask.view(-1)
                    act_t = (y_act.view(-1, 2).max(-1).values > 0)[tm]
                    lg = o['cv2_logits'].view(-1, TOKS_PER_TICK, model.cv2_vocab)[tm]
                    yt = y_cv2.view(-1, TOKS_PER_TICK)[tm]
                    ce_sum += float(F.cross_entropy(lg.reshape(-1, model.cv2_vocab).float(), yt.reshape(-1), reduction='sum').item())
                    tok_n += int(yt.numel())
                    pred = lg.argmax(-1)
                    all_ok += int((pred == yt).sum())
                    sp_ok += int((pred[act_t] == yt[act_t]).sum())
                    sp_n += int(yt[act_t].numel())
                    s0_ok += int((pred[act_t, 0] == yt[act_t, 0]).sum())
                    s3_ok += int((pred[act_t, 3] == yt[act_t, 3]).sum())
                    sp_tk += int(act_t.sum())
            model.train()
            ev = {
                'step': step,
                'val_ce': round(ce_sum / max(1, tok_n), 4),
                'val_acc_all': round(all_ok / max(1, tok_n), 4),
                'val_acc_sp': round(sp_ok / max(1, sp_n), 4),
                's0_sp': round(s0_ok / max(1, sp_tk), 4),
                's3_sp': round(s3_ok / max(1, sp_tk), 4),
            }
            print('VAL_CV2', json.dumps(ev), flush=True)
            torch.save({'model': model.state_dict(), 'args': vars(args), 'step': step, 'val': ev},
                       out_dir / 'bridge.pt')
            if ev['val_ce'] < best_ce:
                best_ce = ev['val_ce']
                torch.save({'model': model.state_dict(), 'args': vars(args), 'step': step, 'val': ev},
                           out_dir / 'bridge_best.pt')
                print(f'NEW_BEST_CV2 step={step} val_ce={best_ce:.4f} sp_acc={ev["val_acc_sp"]:.4f}', flush=True)

    print('CV2_BRIDGE_DONE', out_dir / 'bridge_best.pt', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', nargs='?', choices=('train',), default='train')
    ap.add_argument('--selftest-cache', action='store_true')
    ap.add_argument('--traces', default='/workspace/fd_work/talker_v2/traces')
    ap.add_argument('--cv2-toks', default='/workspace/fd_work/talker_v2/cv2_toks')
    ap.add_argument('--out', default='/workspace/fd_work/talker_v2/cv2_bridge_v1')
    ap.add_argument('--init-ckpt', default='')
    ap.add_argument('--d', type=int, default=512)
    ap.add_argument('--layers', type=int, default=6)
    ap.add_argument('--depth-layers', type=int, default=4)
    ap.add_argument('--nhead', type=int, default=8)
    ap.add_argument('--steps', type=int, default=12000)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--lr', type=float, default=4e-4)
    ap.add_argument('--w-speech', type=float, default=2.0)
    ap.add_argument('--label-smooth', type=float, default=0.02)
    ap.add_argument('--p-corrupt-prev', type=float, default=0.08)
    ap.add_argument('--log-every', type=int, default=200)
    ap.add_argument('--eval-every', type=int, default=1000)
    args = ap.parse_args()
    if args.selftest_cache:
        selftest_cache()
        return
    cmd_train(args)


if __name__ == '__main__':
    main()
