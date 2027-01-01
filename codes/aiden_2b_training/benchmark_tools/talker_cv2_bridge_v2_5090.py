"""PRIME-Speech + CosyVoice2 bridge v2 (zero-cheat, pretrained Qwen embeddings, real p_own).

Upgrades over `cv2_bridge_v1` (every change targets a measured defect from Step 1 Audit):
  1. Replaces 15.9M RANDOM `tok_emb(248k x 64)` (overfit @5k, blind to rare cities like
     Milan/Barcelona/Stockholm) with FROZEN pretrained Qwen3.5 `embed_tokens` projected
     into the EXACT SAME 256-d orthonormal subspace as `h_proj` (`qwen_tok_proj_256.pt`).
  2. Adds causal `last_active_tok` persistence (+ `age_emb[0..15]`) across `STATE_BLANK`
     ticks (resets cleanly on `STATE_SILENCE`). ZERO lookahead, ZERO `word_pos`/duration.
  3. Fixes `pred_tok_tick` special-token mapping: `248082 -> STATE_SILENCE` (96.7% accurate!),
     `248077 -> STATE_BLANK`, `< 248044 -> STATE_TOKEN` (Step 1 mistakenly wiped silence!).
  4. Honest zero-cheat training mix per batch: 40% `gt_tok`, 35% `pred_tok` (Qwen's own
     live stream!), 25% `hid_only` (`h_proj` only, zero text/state!). Forces `h_proj` to
     carry the full speech plan and arbitrate noisy `pred_tok`s instead of blindly trusting them.
  5. Fixes overfitting (`val_ce 2.46 -> 2.71` in v1) with dropout 0.15, input dropout 0.10,
     weight decay 0.05, label smoothing 0.04, and REAL scheduled sampling (`--p-own 0.25`)
     on `prev_cv2` using the model's own predicted tokens.
  6. Tracks & saves `bridge_best_pred.pt` (best val CE on ZERO-CHEAT `pred_tok`!).

    python talker_cv2_bridge_v2_5090.py --build-tok-proj
    python talker_cv2_bridge_v2_5090.py --selftest-cache
    python talker_cv2_bridge_v2_5090.py train --steps 10000 --batch 8
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import talker_contract as TC  # noqa: E402
from talker_v2_trunk_5090 import RMSNorm, apply_rope  # noqa: E402

CV2_VOCAB = 6561
TOKS_PER_TICK = 4          # 160 ms * 25 Hz = 4 exact
SPECIAL_TOK_START = 248044
TOK_TEXT_BLANK = 248077    # verified from s33_polish pred_tok_tick
TOK_SILENCE = 248082       # verified from s33_polish pred_tok_tick (96.7% exact!)
MAX_TOK_AGE = 15
QWEN_TOK_PROJ_PATH = Path('/workspace/fd_work/talker_v2/qwen_tok_proj_256.pt')


def build_qwen_tok_proj(
    out_path: Path = QWEN_TOK_PROJ_PATH,
    model_dir: Path = Path('/workspace/chroma_duplex_demo/models/qwen3.5-4b'),
    proj_path: Path = Path('/workspace/fd_work/talker_v2/traces/proj_2560_to_256.npy'),
) -> Path:
    """Project frozen Qwen3.5 `embed_tokens` into the exact 256-d trace subspace (~127 MB)."""
    if out_path.exists():
        print(f'EXISTS {out_path}', flush=True)
        return out_path
    from safetensors import safe_open
    shard = model_dir / 'model.safetensors-00001-of-00002.safetensors'
    with safe_open(str(shard), framework='pt', device='cpu') as f:
        emb = f.get_tensor('model.language_model.embed_tokens.weight').float()  # [248320, 2560]
    proj = torch.from_numpy(np.load(proj_path)).float()  # [2560, 256]
    assert emb.shape[1] == proj.shape[0], f'dim mismatch {emb.shape} vs {proj.shape}'
    emb_proj = (emb @ proj).half()  # [248320, 256]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'emb_proj': emb_proj, 'vocab': int(emb.shape[0]), 'd': int(proj.shape[1])}, out_path)
    print(f'SAVED {out_path} shape={tuple(emb_proj.shape)} mb={out_path.stat().st_size/1e6:.1f}', flush=True)
    return out_path


def pred_tok_to_inputs(pt_np: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Map Qwen's own `pred_tok_tick` -> `(tok_id_tick, tok_state_tick)` preserving SILENCE."""
    pt = np.asarray(pt_np, dtype=np.int64)
    tid = np.where(pt < SPECIAL_TOK_START, pt, -1)
    st = np.full(pt.shape, TC.STATE_BLANK, dtype=np.int64)
    st[pt < SPECIAL_TOK_START] = TC.STATE_TOKEN
    st[pt == TOK_SILENCE] = TC.STATE_SILENCE
    return tid, st


def compute_last_active_np(tid_np: np.ndarray, st_np: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Purely causal `last_active_tok` & `age` (resets on STATE_SILENCE, holds on STATE_BLANK)."""
    T = len(tid_np)
    last_id = np.full(T, -1, dtype=np.int64)
    age = np.zeros(T, dtype=np.int64)
    cur = -1
    cur_age = 0
    for t in range(T):
        s = int(st_np[t])
        v = int(tid_np[t])
        if s == TC.STATE_SILENCE:
            cur = -1
            cur_age = 0
        elif v >= 0:
            cur = v
            cur_age = 0
        elif cur >= 0:
            cur_age = min(MAX_TOK_AGE, cur_age + 1)
        last_id[t] = cur
        age[t] = cur_age
    return last_id, age


class CausalAttnDrop(nn.Module):
    def __init__(self, d: int, nhead: int, dropout: float = 0.0):
        super().__init__()
        self.nhead = nhead
        self.hd = d // nhead
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.drop = dropout

    def forward(self, x, cos, sin, kv_cache=None):
        B, T, D = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.nhead, self.hd).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        if kv_cache is not None:
            k = torch.cat([kv_cache[0], k], dim=2)
            v = torch.cat([kv_cache[1], v], dim=2)
        new_cache = (k, v)
        dp = self.drop if self.training else 0.0
        if kv_cache is not None and T == 1:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=False, dropout_p=dp)
        else:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=(kv_cache is None), dropout_p=dp)
        y = y.transpose(1, 2).contiguous().view(B, T, D)
        return self.proj(y), new_cache


class BlockDrop(nn.Module):
    def __init__(self, d: int = 512, nhead: int = 8, d_ff: int = 2048, dropout: float = 0.15):
        super().__init__()
        self.n1 = RMSNorm(d)
        self.attn = CausalAttnDrop(d, nhead, dropout=dropout)
        self.d1 = nn.Dropout(dropout)
        self.n2 = RMSNorm(d)
        self.mlp = nn.Sequential(
            nn.Linear(d, d_ff, bias=False),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d, bias=False),
            nn.Dropout(dropout),
        )

    def forward(self, x, cos, sin, kv_cache=None):
        a, nc = self.attn(self.n1(x), cos, sin, kv_cache)
        x = x + self.d1(a)
        x = x + self.mlp(self.n2(x))
        return x, nc


class PrimeCV2BridgeV2(nn.Module):
    """Compact causal macro+micro decoder with FROZEN pretrained Qwen tok embeddings."""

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
        dropout: float = 0.15,
        in_dropout: float = 0.10,
        tok_proj_table: torch.Tensor | None = None,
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
        self.bos_cv2_idx = cv2_vocab

        if C is not None:
            self.register_buffer('C', torch.from_numpy(C).float())
        else:
            self.register_buffer('C', torch.zeros(TC.BOOKS, TC.CODEBOOK_SIZE, TC.LATENT_DIM))

        # FROZEN pretrained Qwen3.5 token embedding table projected to 256-d!
        if tok_proj_table is not None:
            assert tok_proj_table.shape[1] == d_hid_in
            t = torch.zeros(text_vocab + 1, d_hid_in, dtype=torch.float16)
            v = min(text_vocab, int(tok_proj_table.shape[0]))
            t[:v] = tok_proj_table[:v].half()
            self.register_buffer('qwen_tok_table', t)
        else:
            self.register_buffer('qwen_tok_table', torch.zeros(text_vocab + 1, d_hid_in, dtype=torch.float16))

        # Trainable projections (~10x fewer overfitting params than random 248k x 64!)
        self.hid_proj = nn.Linear(d_hid_in, d)
        self.cur_tok_proj = nn.Linear(d_hid_in, d)       # current-tick token embedding
        self.last_tok_proj = nn.Linear(d_hid_in, d)      # persisted last active word embedding
        self.age_emb = nn.Embedding(MAX_TOK_AGE + 1, d)  # ticks elapsed since last active token
        self.state_emb = nn.Embedding(3, d)              # 0=TOK, 1=BLANK, 2=SILENCE
        self.user_proj = nn.Linear(TC.LATENT_DIM * 2, d)
        self.in_drop = nn.Dropout(in_dropout)

        # Shared semantic token embedding + output head
        self.cv2_emb = nn.Embedding(cv2_vocab + 1, d)
        self.prev_cv2_proj = nn.Linear(d * TOKS_PER_TICK, d, bias=False)

        # Macro causal Transformer (160 ms ticks)
        self.blocks = nn.ModuleList([BlockDrop(d, nhead, d_ff, dropout=dropout) for _ in range(n_layers)])
        self.norm = RMSNorm(d)

        # Micro causal Depth Transformer (4 tokens inside one 160 ms tick)
        self.slot_emb = nn.Embedding(TOKS_PER_TICK, d)
        self.depth_in_proj = nn.Linear(d * 2, d, bias=False)
        self.depth_blocks = nn.ModuleList([BlockDrop(d, nhead, d_ff // 2, dropout=dropout) for _ in range(depth_layers)])
        self.depth_norm = RMSNorm(d)
        self.cv2_head = nn.Linear(d, cv2_vocab, bias=False)

        # Auxiliary timing heads (2 subframes per tick)
        self.h_adv = nn.Linear(d, 4)
        self.h_act = nn.Linear(d, 4)
        self.h_eos = nn.Linear(d, 4)

        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, self.hd, 2).float() / self.hd))
        freqs = torch.outer(torch.arange(max_len).float(), inv_freq)
        self.register_buffer('rope_cos', freqs.cos()[None, None], persistent=False)
        self.register_buffer('rope_sin', freqs.sin()[None, None], persistent=False)
        fm = torch.outer(torch.arange(TOKS_PER_TICK).float(), inv_freq)
        self.register_buffer('micro_cos', fm.cos()[None, None], persistent=False)
        self.register_buffer('micro_sin', fm.sin()[None, None], persistent=False)

    def user_codes_to_lat(self, user_codes: torch.Tensor) -> torch.Tensor:
        B, T, S, _ = user_codes.shape
        out = self.C[0][user_codes[..., 0]]
        for k in range(1, self.C.shape[0]):
            out = out + self.C[k][user_codes[..., k]]
        return out.reshape(B, T, S * TC.LATENT_DIM)

    def lookup_tok(self, tok_id: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        idx = torch.where(tok_id >= 0, tok_id.clamp(max=self.text_vocab - 1),
                          torch.full_like(tok_id, self.blank_tok_idx))
        return F.embedding(idx, self.qwen_tok_table).to(dtype)

    def macro_forward(self, h_proj, tok_id, last_tok_id, tok_age, tok_state, user_lat,
                      prev_cv2, kv_caches=None, pos_offset: int = 0):
        B, T, _ = h_proj.shape
        pe = self.cv2_emb(prev_cv2).reshape(B, T, TOKS_PER_TICK * self.d)
        ce = self.lookup_tok(tok_id, h_proj.dtype)
        le = self.lookup_tok(last_tok_id, h_proj.dtype)
        x = (
            self.hid_proj(h_proj)
            + self.cur_tok_proj(ce)
            + self.last_tok_proj(le)
            + self.age_emb(tok_age.clamp(0, MAX_TOK_AGE))
            + self.state_emb(tok_state)
            + self.user_proj(user_lat)
            + self.prev_cv2_proj(pe)
        )
        x = self.in_drop(x)
        cos = self.rope_cos[:, :, pos_offset:pos_offset + T].to(x.dtype)
        sin = self.rope_sin[:, :, pos_offset:pos_offset + T].to(x.dtype)
        new_caches = []
        for i, blk in enumerate(self.blocks):
            c = None if kv_caches is None else kv_caches[i]
            x, nc = blk(x, cos, sin, c)
            new_caches.append(nc)
        return self.norm(x), new_caches

    def micro_logits(self, h_tick: torch.Tensor, in_toks: torch.Tensor) -> torch.Tensor:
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
        return self.cv2_head(self.depth_norm(x))

    @torch.no_grad()
    def sample_tick_tokens(self, h_tick: torch.Tensor, prev_last: torch.Tensor,
                           temperature: float = 0.5, top_p: float = 0.85, top_k: int = 20) -> torch.Tensor:
        B = h_tick.shape[0]
        dev = h_tick.device
        out = torch.zeros(B, TOKS_PER_TICK, dtype=torch.long, device=dev)
        cur_in = prev_last.unsqueeze(1)
        caches = [None] * self.depth_layers
        for s in range(TOKS_PER_TICK):
            slot = torch.full((B, 1), s, dtype=torch.long, device=dev)
            x = self.depth_in_proj(
                torch.cat([h_tick.unsqueeze(1) + self.slot_emb(slot), self.cv2_emb(cur_in)], dim=-1)
            )
            cos = self.micro_cos[:, :, s:s + 1].to(x.dtype)
            sin = self.micro_sin[:, :, s:s + 1].to(x.dtype)
            nc_list = []
            for i, blk in enumerate(self.depth_blocks):
                x, nc = blk(x, cos, sin, caches[i])
                nc_list.append(nc)
            caches = nc_list
            logits = self.cv2_head(self.depth_norm(x[:, -1]))
            if temperature <= 1e-4:
                nxt = logits.argmax(-1)
            else:
                lg = logits.float() / temperature
                if 0 < top_k < lg.shape[-1]:
                    v, _ = torch.topk(lg, top_k)
                    lg[lg < v[:, [-1]]] = -float('inf')
                probs = F.softmax(lg, dim=-1)
                if top_p < 1.0:
                    sp, si = torch.sort(probs, descending=True)
                    cs = torch.cumsum(sp, dim=-1)
                    sp[(cs - sp) > top_p] = 0.0
                    sp = sp / sp.sum(-1, keepdim=True).clamp(min=1e-9)
                    nxt = si.gather(-1, torch.multinomial(sp, 1)).squeeze(-1)
                else:
                    nxt = torch.multinomial(probs, 1).squeeze(-1)
            out[:, s] = nxt
            cur_in = nxt.unsqueeze(1)
        return out

    def forward(self, h_proj, tok_id, last_tok_id, tok_age, tok_state, user_lat, prev_cv2, micro_in):
        h, _ = self.macro_forward(h_proj, tok_id, last_tok_id, tok_age, tok_state, user_lat, prev_cv2)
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
    torch.manual_seed(0)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    m = PrimeCV2BridgeV2(d=256, n_layers=4, depth_layers=2, nhead=4, d_ff=1024,
                         text_vocab=512, cv2_vocab=128).to(dev).eval()
    B, T = 2, 10
    hp = torch.randn(B, T, TC.D_HID_PROJ, device=dev)
    tid = torch.randint(-1, 512, (B, T), device=dev)
    ltid = torch.randint(-1, 512, (B, T), device=dev)
    age = torch.randint(0, MAX_TOK_AGE + 1, (B, T), device=dev)
    st = torch.randint(0, 3, (B, T), device=dev)
    ul = torch.randn(B, T, TC.LATENT_DIM * 2, device=dev)
    prev_cv2 = torch.randint(0, 129, (B, T, TOKS_PER_TICK), device=dev)
    micro_in = torch.randint(0, 129, (B, T, TOKS_PER_TICK), device=dev)
    with torch.no_grad():
        par = m(hp, tid, ltid, age, st, ul, prev_cv2, micro_in)['cv2_logits']
        mc = None
        outs = []
        for t in range(T):
            ht, mc = m.macro_forward(
                hp[:, t:t + 1], tid[:, t:t + 1], ltid[:, t:t + 1], age[:, t:t + 1],
                st[:, t:t + 1], ul[:, t:t + 1], prev_cv2[:, t:t + 1], kv_caches=mc, pos_offset=t,
            )
            dc = [None] * m.depth_layers
            lg_s = []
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
                lg_s.append(m.cv2_head(m.depth_norm(x[:, -1])).unsqueeze(1))
            outs.append(torch.cat(lg_s, dim=1).unsqueeze(1))
        seq = torch.cat(outs, dim=1)
        diff = float((par - seq).abs().max().item())
    n_p = sum(p.numel() for p in PrimeCV2BridgeV2().parameters()) / 1e6
    print(f'CV2_V2_CACHE_SELFTEST max_abs_diff={diff:.2e} trainable_params={n_p:.1f}M', flush=True)
    assert diff < 1e-4, f'Cache mismatch: {diff}'
    print('CV2_V2_CACHE_SELFTEST PASS', flush=True)


def list_paired(traces_dir: Path, cv2_dir: Path, split: str) -> list[tuple[Path, Path]]:
    td, cd = traces_dir / split, cv2_dir / split
    if not td.exists() or not cd.exists():
        return []
    return [(p, cd / p.name) for p in sorted(td.glob('*.npz')) if (cd / p.name).exists()]


def load_batch(pairs, model: PrimeCV2BridgeV2, rng: np.random.Generator | None = None,
               mode: str = 'mix', p_pred: float = 0.35, p_hid_only: float = 0.25):
    """mode: 'mix' | 'gt_tok' | 'pred_tok' | 'hid_only'."""
    items = [(np.load(tp), np.load(cp)) for tp, cp in pairs]
    B = len(items)
    T_max = max(int(tz['ticks']) for tz, _ in items)
    hp = torch.zeros(B, T_max, TC.D_HID_PROJ, device='cuda')
    tid = torch.full((B, T_max), -1, dtype=torch.long, device='cuda')
    ltid = torch.full((B, T_max), -1, dtype=torch.long, device='cuda')
    age = torch.zeros(B, T_max, dtype=torch.long, device='cuda')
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
        if mode == 'mix':
            r = float(rng.random()) if rng is not None else 0.0
            cm = 'hid_only' if r < p_hid_only else ('pred_tok' if r < p_hid_only + p_pred else 'gt_tok')
        else:
            cm = mode

        if cm == 'gt_tok':
            ti_np = tz['tok_id_tick'].astype(np.int64)
            st_np = tz['tok_state_tick'].astype(np.int64)
        elif cm == 'pred_tok':
            ti_np, st_np = pred_tok_to_inputs(tz['pred_tok_tick'])
        else:  # hid_only: ZERO text tokens AND ZERO state labels!
            ti_np = np.full(T, -1, dtype=np.int64)
            st_np = np.full(T, TC.STATE_BLANK, dtype=np.int64)

        la_np, ag_np = compute_last_active_np(ti_np, st_np)
        tid[b, :T] = torch.from_numpy(ti_np).cuda()
        ltid[b, :T] = torch.from_numpy(la_np).cuda()
        age[b, :T] = torch.from_numpy(ag_np).cuda()
        ts[b, :T] = torch.from_numpy(st_np).cuda()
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

    u_lat = model.user_codes_to_lat(uc)
    return hp, tid, ltid, age, ts, u_lat, prev_cv2, micro_in, y_cv2, y_adv, y_act, y_eos, tmask, fmask


def eval_mode(model: PrimeCV2BridgeV2, va_pairs, batch_size: int, mode: str):
    ce_sum, tok_n, sp_ok, sp_n = 0.0, 0, 0, 0
    with torch.no_grad():
        for i in range(0, min(len(va_pairs), 128), batch_size):
            b = load_batch(va_pairs[i:i + batch_size], model, mode=mode)
            hp, tid, ltid, age, ts, u_lat, prev_cv2, micro_in, y_cv2, y_adv, y_act, y_eos, tmask, fmask = b
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                o = model(hp, tid, ltid, age, ts, u_lat, prev_cv2, micro_in)
            tm = tmask.view(-1)
            act_t = (y_act.view(-1, 2).max(-1).values > 0)[tm]
            lg = o['cv2_logits'].view(-1, TOKS_PER_TICK, model.cv2_vocab)[tm]
            yt = y_cv2.view(-1, TOKS_PER_TICK)[tm]
            ce_sum += float(F.cross_entropy(lg.reshape(-1, model.cv2_vocab).float(), yt.reshape(-1), reduction='sum'))
            tok_n += int(yt.numel())
            sp_ok += int((lg[act_t].argmax(-1) == yt[act_t]).sum())
            sp_n += int(yt[act_t].numel())
    return round(ce_sum / max(1, tok_n), 4), round(sp_ok / max(1, sp_n), 4)


def cmd_train(args):
    tok_pt = build_qwen_tok_proj()
    tok_table = torch.load(tok_pt, map_location='cpu')['emb_proj']
    tr_pairs = list_paired(Path(args.traces), Path(args.cv2_toks), 'train')
    va_pairs = list_paired(Path(args.traces), Path(args.cv2_toks), 'val')
    assert tr_pairs
    C_np = np.load(os.environ.get('AIDEN_BOOK_C', '/workspace/fd_work/duplex_thinker/book_C.npy')).astype(np.float32)
    model = PrimeCV2BridgeV2(
        d=args.d, n_layers=args.layers, depth_layers=args.depth_layers,
        nhead=args.nhead, d_ff=args.d * 4,
        dropout=args.dropout, in_dropout=args.in_dropout,
        tok_proj_table=tok_table, C=C_np,
    ).cuda()
    n_p = sum(p.numel() for p in model.parameters()) / 1e6
    print(f'PrimeCV2BridgeV2 params={n_p:.1f}M train={len(tr_pairs)} val={len(va_pairs)} '
          f'mix=(gt={1-args.p_pred-args.p_hid_only:.2f}, pred={args.p_pred:.2f}, hid={args.p_hid_only:.2f}) '
          f'p_own={args.p_own:.2f} drop={args.dropout:.2f}', flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.1)
    rng = np.random.default_rng(123)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    best_pred_ce = 1e9
    best_gt_ce = 1e9
    acc = {'cv2': 0.0, 'sp_acc': 0.0}

    for step in range(1, args.steps + 1):
        idx = rng.choice(len(tr_pairs), size=args.batch, replace=True)
        b = load_batch([tr_pairs[i] for i in idx], model, rng=rng, mode='mix',
                       p_pred=args.p_pred, p_hid_only=args.p_hid_only)
        hp, tid, ltid, age, ts, u_lat, prev_cv2, micro_in, y_cv2, y_adv, y_act, y_eos, tmask, fmask = b

        # REAL scheduled sampling on prev_cv2 using the model's OWN predicted tokens!
        p_own_cur = args.p_own * min(1.0, max(0.0, (step - 500) / 2500.0))
        if p_own_cur > 0.0:
            model.eval()
            with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.bfloat16):
                po = model(hp, tid, ltid, age, ts, u_lat, prev_cv2, micro_in)['cv2_logits'].argmax(-1)  # [B, T, 4]
            model.train()
            B, T, _ = po.shape
            use_own = (torch.rand(B, T, device='cuda') < p_own_cur) & tmask
            if T > 1:
                own_prev = torch.full_like(prev_cv2, model.bos_cv2_idx)
                own_prev[:, 1:] = po[:, :-1]
                prev_cv2 = torch.where(use_own.unsqueeze(-1), own_prev, prev_cv2)
                micro_in = micro_in.clone()
                micro_in[:, 1:, 0] = torch.where(use_own[:, 1:], po[:, :-1, -1], micro_in[:, 1:, 0])

        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            o = model(hp, tid, ltid, age, ts, u_lat, prev_cv2, micro_in)
            tm = tmask.view(-1)
            fm = fmask.view(-1)
            act_t = (y_act.view(-1, 2).max(-1).values > 0).float()
            w_t = torch.where(act_t > 0.5, torch.full_like(act_t, args.w_speech), torch.ones_like(act_t))
            lg = o['cv2_logits'].view(-1, TOKS_PER_TICK, model.cv2_vocab)[tm]
            yt = y_cv2.view(-1, TOKS_PER_TICK)[tm]
            wt = w_t[tm].unsqueeze(-1).expand_as(yt)
            l_tok = F.cross_entropy(lg.reshape(-1, model.cv2_vocab), yt.reshape(-1),
                                    reduction='none', label_smoothing=args.label_smooth)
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
        acc['sp_acc'] += sp_hit

        if step % args.log_every == 0:
            n = args.log_every
            print(json.dumps({
                'step': step, 'cv2_ce': round(acc['cv2'] / n, 3),
                'sp_acc': round(acc['sp_acc'] / n, 4), 'p_own': round(p_own_cur, 3),
                'lr': round(sched.get_last_lr()[0], 6),
                'min_per_step': round((time.time() - t0) / 60 / step, 4),
            }), flush=True)
            acc = {'cv2': 0.0, 'sp_acc': 0.0}

        if step % args.eval_every == 0 or step == args.steps:
            model.eval()
            gt_ce, gt_sp = eval_mode(model, va_pairs, args.batch, 'gt_tok')
            pr_ce, pr_sp = eval_mode(model, va_pairs, args.batch, 'pred_tok')
            hi_ce, hi_sp = eval_mode(model, va_pairs, args.batch, 'hid_only')
            model.train()
            ev = {
                'step': step,
                'gt': {'ce': gt_ce, 'sp': gt_sp},
                'pred': {'ce': pr_ce, 'sp': pr_sp},
                'hid': {'ce': hi_ce, 'sp': hi_sp},
            }
            print('VAL_V2', json.dumps(ev), flush=True)
            payload = {'model': model.state_dict(), 'args': vars(args), 'step': step, 'val': ev}
            torch.save(payload, out_dir / 'bridge.pt')
            if pr_ce < best_pred_ce:
                best_pred_ce = pr_ce
                torch.save(payload, out_dir / 'bridge_best_pred.pt')
                print(f'NEW_BEST_PRED step={step} pred_ce={pr_ce:.4f} pred_sp={pr_sp:.4f} hid_ce={hi_ce:.4f}', flush=True)
            if gt_ce < best_gt_ce:
                best_gt_ce = gt_ce
                torch.save(payload, out_dir / 'bridge_best_gt.pt')

    print('CV2_V2_DONE', out_dir / 'bridge_best_pred.pt', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', nargs='?', choices=('train',), default='train')
    ap.add_argument('--build-tok-proj', action='store_true')
    ap.add_argument('--selftest-cache', action='store_true')
    ap.add_argument('--traces', default='/workspace/fd_work/talker_v2/traces')
    ap.add_argument('--cv2-toks', default='/workspace/fd_work/talker_v2/cv2_toks')
    ap.add_argument('--out', default='/workspace/fd_work/talker_v2/cv2_bridge_v2')
    ap.add_argument('--d', type=int, default=512)
    ap.add_argument('--layers', type=int, default=6)
    ap.add_argument('--depth-layers', type=int, default=4)
    ap.add_argument('--nhead', type=int, default=8)
    ap.add_argument('--steps', type=int, default=10000)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--wd', type=float, default=0.05)
    ap.add_argument('--dropout', type=float, default=0.15)
    ap.add_argument('--in-dropout', type=float, default=0.10)
    ap.add_argument('--w-speech', type=float, default=2.0)
    ap.add_argument('--label-smooth', type=float, default=0.04)
    ap.add_argument('--p-pred', type=float, default=0.35)
    ap.add_argument('--p-hid-only', type=float, default=0.25)
    ap.add_argument('--p-own', type=float, default=0.25)
    ap.add_argument('--log-every', type=int, default=200)
    ap.add_argument('--eval-every', type=int, default=1000)
    args = ap.parse_args()
    if args.build_tok_proj:
        build_qwen_tok_proj()
        return
    if args.selftest_cache:
        selftest_cache()
        return
    cmd_train(args)


if __name__ == '__main__':
    main()
