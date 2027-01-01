"""PRIME-Speech + CosyVoice2 bridge v3 (FULL 2560-d hidden + FULL 2560-d Qwen embed + onset weight).

Targets the EXACT measured Talker flaws from `e2e_cv2_check_5090.py`:
  1. FULL 2560-d `h_self` (learned `Linear(2560, 512)`) instead of random `2560->256` QR
     that discarded 90% of Qwen's phonetic/consonant-cluster/proper-noun signal!
  2. FULL 2560-d frozen Qwen3.5 `embed_tokens` (ZERO extra VRAM on Orin Nano — shares
     Qwen's existing embedding table!) instead of the 256-d projected table.
  3. **3x onset-tick weighting** on the first 3 speech ticks after SILENCE (`--w-onset 3.0`)
     to directly eliminate first-word slurring ("Bread"->"Sondeprintens", "Caffeine"->"Sign in",
     "Makes sense"->"Geek Enzents").
  4. Longer cosine schedule (`20k` steps, `lr 3e-4 -> 2e-5`, `dropout 0.15`, `wd 0.05`,
     real scheduled sampling `--p-own 0.30`, honest mix `gt .40 / pred .35 / hid_only .25`)
     since `v2` was still monotonically improving at step 10k!

    python talker_cv2_bridge_v3_5090.py --build-tok-full
    python talker_cv2_bridge_v3_5090.py --selftest-cache
    python talker_cv2_bridge_v3_5090.py train --steps 20000 --batch 8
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
import stream_contract_5090 as SC  # noqa: E402
from talker_cv2_bridge_v2_5090 import (  # noqa: E402
    CV2_VOCAB,
    MAX_TOK_AGE,
    TOKS_PER_TICK,
    BlockDrop,
    compute_last_active_np,
    list_paired,
    pred_tok_to_inputs,
)
from talker_v2_trunk_5090 import RMSNorm  # noqa: E402

D_FULL = 2560
FULL_TOK_PATH = Path('/workspace/fd_work/talker_v2/qwen_tok_full_2560.pt')


def build_full_tok_table(
    out_path: Path = FULL_TOK_PATH,
    model_dir: Path = Path('/workspace/chroma_duplex_demo/models/qwen3.5-4b'),
) -> Path:
    if out_path.exists():
        print(f'EXISTS {out_path}', flush=True)
        return out_path
    from safetensors import safe_open
    key = 'model.language_model.embed_tokens.weight'
    emb = None
    for shard in sorted(Path(model_dir).glob('model.safetensors*')):
        if not shard.is_file():
            continue
        with safe_open(str(shard), framework='pt', device='cpu') as f:
            if key in f.keys():
                emb = f.get_tensor(key).to(torch.float16)
                break
    if emb is None:
        raise KeyError(f'{key} not found under {model_dir}')
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'emb': emb, 'vocab': int(emb.shape[0]), 'd': int(emb.shape[1])}, out_path)
    print(f'SAVED {out_path} shape={tuple(emb.shape)} mb={out_path.stat().st_size/1e6:.1f}', flush=True)
    return out_path


class PrimeCV2BridgeV3(nn.Module):
    """~42M trainable params (full 2560-d h_self + full 2560-d frozen Qwen tok table)."""

    def __init__(
        self,
        d: int = 512,
        n_layers: int = 6,
        depth_layers: int = 4,
        nhead: int = 8,
        d_ff: int = 2048,
        d_hid_in: int = D_FULL,
        text_vocab: int = 248320,
        cv2_vocab: int = CV2_VOCAB,
        max_len: int = 512,
        dropout: float = 0.15,
        in_dropout: float = 0.10,
        tok_table: torch.Tensor | None = None,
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
        self.d_hid_in = d_hid_in

        if C is not None:
            self.register_buffer('C', torch.from_numpy(C).float())
        else:
            self.register_buffer('C', torch.zeros(TC.BOOKS, TC.CODEBOOK_SIZE, TC.LATENT_DIM))

        # Keep FULL 2560-d frozen Qwen embed table on GPU only as non-persistent buffer
        # (so checkpoints stay tiny ~170 MB and Orin Nano shares Qwen's own table!)
        if tok_table is not None:
            assert tok_table.shape[1] == d_hid_in
            t = torch.zeros(text_vocab + 1, d_hid_in, dtype=torch.float16)
            v = min(text_vocab, int(tok_table.shape[0]))
            t[:v] = tok_table[:v].half()
            self.register_buffer('qwen_tok_table', t, persistent=False)
        else:
            self.register_buffer('qwen_tok_table', torch.zeros(text_vocab + 1, d_hid_in, dtype=torch.float16), persistent=False)

        # Learned FULL 2560 -> 512 projections (no 90% QR throwaway!)
        self.hid_norm = RMSNorm(d_hid_in)
        self.hid_proj = nn.Linear(d_hid_in, d)
        self.cur_tok_proj = nn.Linear(d_hid_in, d)
        self.last_tok_proj = nn.Linear(d_hid_in, d)
        self.age_emb = nn.Embedding(MAX_TOK_AGE + 1, d)
        self.state_emb = nn.Embedding(3, d)
        self.user_proj = nn.Linear(TC.LATENT_DIM * 2, d)
        self.in_drop = nn.Dropout(in_dropout)

        self.cv2_emb = nn.Embedding(cv2_vocab + 1, d)
        self.prev_cv2_proj = nn.Linear(d * TOKS_PER_TICK, d, bias=False)

        self.blocks = nn.ModuleList([BlockDrop(d, nhead, d_ff, dropout=dropout) for _ in range(n_layers)])
        self.norm = RMSNorm(d)

        self.slot_emb = nn.Embedding(TOKS_PER_TICK, d)
        self.depth_in_proj = nn.Linear(d * 2, d, bias=False)
        self.depth_blocks = nn.ModuleList([BlockDrop(d, nhead, d_ff // 2, dropout=dropout) for _ in range(depth_layers)])
        self.depth_norm = RMSNorm(d)
        self.cv2_head = nn.Linear(d, cv2_vocab, bias=False)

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

    def macro_forward(self, h_full, tok_id, last_tok_id, tok_age, tok_state, user_lat,
                      prev_cv2, kv_caches=None, pos_offset: int = 0):
        B, T, _ = h_full.shape
        pe = self.cv2_emb(prev_cv2).reshape(B, T, TOKS_PER_TICK * self.d)
        ce = self.lookup_tok(tok_id, h_full.dtype)
        le = self.lookup_tok(last_tok_id, h_full.dtype)
        x = (
            self.hid_proj(self.hid_norm(h_full))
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

    def forward(self, h_full, tok_id, last_tok_id, tok_age, tok_state, user_lat, prev_cv2, micro_in):
        h, _ = self.macro_forward(h_full, tok_id, last_tok_id, tok_age, tok_state, user_lat, prev_cv2)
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
    m = PrimeCV2BridgeV3(d=256, n_layers=4, depth_layers=2, nhead=4, d_ff=1024,
                         d_hid_in=256, text_vocab=512, cv2_vocab=128).to(dev).eval()
    B, T = 2, 10
    hp = torch.randn(B, T, 256, device=dev)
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
        diff = float((par - torch.cat(outs, dim=1)).abs().max().item())
    n_p = sum(p.numel() for p in PrimeCV2BridgeV3(d_hid_in=D_FULL).parameters()) / 1e6
    print(f'CV2_V3_CACHE_SELFTEST max_abs_diff={diff:.2e} trainable_params={n_p:.1f}M', flush=True)
    assert diff < 1e-4, f'Cache mismatch: {diff}'
    print('CV2_V3_CACHE_SELFTEST PASS', flush=True)


def compute_onset_mask(act_tick: torch.Tensor, width: int = 3) -> torch.Tensor:
    """True on the first `width` active ticks after >= 2 silent ticks (or clip start)."""
    B, T = act_tick.shape
    out = torch.zeros(B, T, dtype=torch.bool, device=act_tick.device)
    act_cpu = act_tick.cpu().numpy()
    for b in range(B):
        sil = 2  # treat start of clip as preceded by silence
        rem = 0
        for t in range(T):
            if act_cpu[b, t]:
                if sil >= 2:
                    rem = width
                if rem > 0:
                    out[b, t] = True
                    rem -= 1
                sil = 0
            else:
                sil += 1
                rem = 0
    return out


def _trace_contract(tz) -> str:
    if 'contract_version' in tz.files:
        v = tz['contract_version']
        return str(v.item() if getattr(v, 'ndim', 0) == 0 else v)
    return 'legacy'


def _check_stream_cv2_alignment(tz, cz, tp, cp) -> None:
    if _trace_contract(tz) != SC.STREAM_CONTRACT_VERSION:
        return
    aligned = bool(tz['cv2_aligned'].item()) if 'cv2_aligned' in tz.files else False
    if not aligned or 'aligned_cv2_contract' not in tz.files:
        raise RuntimeError(
            f'{tp}: {SC.STREAM_CONTRACT_VERSION} trace lacks aligned CV2 provenance; '
            'regenerate CV2 targets on the expanded timeline before bridge training')
    got = str(tz['aligned_cv2_contract'].item())
    if got != SC.STREAM_CONTRACT_VERSION:
        raise RuntimeError(f'{tp}: aligned CV2 contract={got!r}, expected {SC.STREAM_CONTRACT_VERSION!r}')
    if int(cz['ticks']) != int(tz['ticks']):
        raise RuntimeError(f'{tp}: CV2 ticks {int(cz["ticks"])} != trace ticks {int(tz["ticks"])}')
    if len(cz['cv2_tok']) < 4 * int(tz['ticks']):
        raise RuntimeError(f'{tp}: CV2 token array shorter than 4*trace ticks')


def list_segment_refs(pairs, min_ticks: int = 2,
                      expected_contract: str = SC.STREAM_CONTRACT_VERSION):
    """Expand paired traces into live talker-on segments with reset boundaries."""
    refs = []
    for i, pair in enumerate(pairs):
        tp, cp = pair[0], pair[1]
        tz = np.load(tp)
        try:
            got = _trace_contract(tz)
            if expected_contract and got != expected_contract:
                raise RuntimeError(
                    f'{tp} has contract={got!r}, expected {expected_contract!r}; '
                    'extract traces with a matching contract and aligned CV2 targets')
            cz = np.load(cp)
            try:
                _check_stream_cv2_alignment(tz, cz, tp, cp)
            finally:
                cz.close()
            segs = SC.talker_segments(tz['tok_id_tick'], min_ticks=int(min_ticks))
        finally:
            tz.close()
        for s, e in segs:
            refs.append((str(tp), str(cp), int(s), int(e)))
        if (i + 1) % 2000 == 0:
            print(f'[segments] scanned={i + 1} refs={len(refs)}', flush=True)
    return refs


def _cv2_inputs_from_tokens(tokens: torch.Tensor, bos_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Torch equivalent of SC.cv2_stream_inputs (exact live reset + AR layout)."""
    B, T, _ = tokens.shape
    prev = torch.full_like(tokens, int(bos_id))
    micro = torch.full_like(tokens, int(bos_id))
    if T > 1:
        prev[:, 1:] = tokens[:, :-1]
        micro[:, 1:, 0] = tokens[:, :-1, -1]
    micro[:, :, 1:] = tokens[:, :, :3]
    return prev, micro


def load_batch(pairs, model: PrimeCV2BridgeV3, rng: np.random.Generator | None = None,
               mode: str = 'mix', p_pred: float = 0.35, p_hid_only: float = 0.25,
               expected_contract: str | None = None):
    """Load whole windows (legacy) or (trace, cv2, start, end) segment views.

    Segment views reset the bridge's previous-tick history to BOS at the local
    first tick, matching live stream_worker.py on every talker onset. They also
    preserve all four within-tick AR inputs instead of replacing only one slot.
    """
    items = []
    try:
        for pair in pairs:
            tp, cp = pair[0], pair[1]
            tz = np.load(tp)
            cz = np.load(cp)
            got = _trace_contract(tz)
            if expected_contract and got != expected_contract:
                tz.close(); cz.close()
                raise RuntimeError(
                    f'{tp} has contract={got!r}, expected {expected_contract!r}; '
                    'extract traces with a matching contract and aligned CV2 targets')
            _check_stream_cv2_alignment(tz, cz, tp, cp)
            items.append((tz, cz, pair, None, None))
    except Exception:
        for tz, cz, *_ in items:
            tz.close(); cz.close()
        raise
    for i, (tz, cz, pair, _, _) in enumerate(items):
        T_all = int(tz['ticks'])
        if len(pair) >= 4:
            s, e = int(pair[2]), int(pair[3])
        else:
            s, e = 0, T_all
        if not (0 <= s < e <= T_all):
            for tz, cz, *_ in items:
                tz.close(); cz.close()
            raise ValueError(f'bad segment [{s},{e}) for T={T_all}: {pair}')
        items[i] = (tz, cz, s, e)
    B = len(items)
    T_max = max(e - s for _, _, s, e in items)
    hp = torch.zeros(B, T_max, model.d_hid_in, device='cuda', dtype=torch.bfloat16)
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

    try:
        for b, (tz, cz, s, e) in enumerate(items):
            T = e - s
            Fn = T * 2
            hp[b, :T] = torch.from_numpy(tz['h_full'][s:e]).to(device='cuda', dtype=torch.bfloat16)
            if mode == 'mix':
                r = float(rng.random()) if rng is not None else 0.0
                cm = 'hid_only' if r < p_hid_only else ('pred_tok' if r < p_hid_only + p_pred else 'gt_tok')
            else:
                cm = mode
            if cm == 'gt_tok':
                ti_np = tz['tok_id_tick'][s:e].astype(np.int64)
                st_np = tz['tok_state_tick'][s:e].astype(np.int64)
            elif cm == 'pred_tok':
                ti_np, st_np = pred_tok_to_inputs(tz['pred_tok_tick'][s:e])
            else:
                ti_np = np.full(T, -1, dtype=np.int64)
                st_np = np.full(T, TC.STATE_BLANK, dtype=np.int64)
            la_np, ag_np = compute_last_active_np(ti_np, st_np)
            tid[b, :T] = torch.from_numpy(ti_np).cuda()
            ltid[b, :T] = torch.from_numpy(la_np).cuda()
            age[b, :T] = torch.from_numpy(ag_np).cuda()
            ts[b, :T] = torch.from_numpy(st_np).cuda()
            uc[b, :T] = torch.from_numpy(
                tz['user_codes'].reshape(int(tz['ticks']), 2, TC.BOOKS)[s:e]).long().cuda()
            ct = torch.from_numpy(cz['cv2_tok'][s * TOKS_PER_TICK:e * TOKS_PER_TICK]).long().cuda().view(T, TOKS_PER_TICK)
            y_cv2[b, :T] = ct
            # Causal reset at the segment start: tick 0 sees BOS everywhere.
            if T > 1:
                prev_cv2[b, 1:T] = ct[:-1]
                micro_in[b, 1:T, 0] = ct[:-1, -1]
            micro_in[b, :T, 1:] = ct[:, :-1]
            y_adv[b, :Fn] = torch.from_numpy(tz['stay_advance'][2 * s:2 * e]).long().cuda()
            y_act[b, :Fn] = torch.from_numpy(tz['speech_silence'][2 * s:2 * e]).long().cuda()
            y_eos[b, :Fn] = torch.from_numpy(tz['eos'][2 * s:2 * e]).long().cuda()
            tmask[b, :T] = True
            fmask[b, :Fn] = True
    finally:
        for tz, cz, _, _ in items:
            tz.close(); cz.close()

    u_lat = model.user_codes_to_lat(uc).to(torch.bfloat16)
    return hp, tid, ltid, age, ts, u_lat, prev_cv2, micro_in, y_cv2, y_adv, y_act, y_eos, tmask, fmask


def eval_mode(model: PrimeCV2BridgeV3, va_pairs, batch_size: int, mode: str,
              expected_contract: str | None = None):
    ce_sum, tok_n, sp_ok, sp_n, on_ok, on_n = 0.0, 0, 0, 0, 0, 0
    with torch.no_grad():
        for i in range(0, min(len(va_pairs), 128), batch_size):
            b = load_batch(va_pairs[i:i + batch_size], model, mode=mode,
                           expected_contract=expected_contract)
            hp, tid, ltid, age, ts, u_lat, prev_cv2, micro_in, y_cv2, y_adv, y_act, y_eos, tmask, fmask = b
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                o = model(hp, tid, ltid, age, ts, u_lat, prev_cv2, micro_in)
            act_bt = y_act.view(hp.shape[0], hp.shape[1], 2).max(-1).values > 0
            on_bt = compute_onset_mask(act_bt, width=3)
            tm = tmask.view(-1)
            act_t = act_bt.view(-1)[tm]
            on_t = on_bt.view(-1)[tm]
            lg = o['cv2_logits'].view(-1, TOKS_PER_TICK, model.cv2_vocab)[tm]
            yt = y_cv2.view(-1, TOKS_PER_TICK)[tm]
            ce_sum += float(F.cross_entropy(lg.reshape(-1, model.cv2_vocab).float(), yt.reshape(-1), reduction='sum'))
            tok_n += int(yt.numel())
            pr = lg.argmax(-1)
            sp_ok += int((pr[act_t] == yt[act_t]).sum()); sp_n += int(yt[act_t].numel())
            on_ok += int((pr[on_t] == yt[on_t]).sum()); on_n += int(yt[on_t].numel())
    return (round(ce_sum / max(1, tok_n), 4),
            round(sp_ok / max(1, sp_n), 4),
            round(on_ok / max(1, on_n), 4))


def cmd_train(args):
    tr_pairs = list_paired(Path(args.traces), Path(args.cv2_toks), 'train')
    va_pairs = list_paired(Path(args.traces), Path(args.cv2_toks), 'val')
    assert tr_pairs, f'no paired data in {args.traces}'
    expected_contract = (SC.STREAM_CONTRACT_VERSION
                         if args.stream_contract == SC.STREAM_CONTRACT_VERSION else None)
    if expected_contract:
        tr_refs = list_segment_refs(tr_pairs, min_ticks=args.min_segment_ticks,
                                    expected_contract=expected_contract)
        va_refs = list_segment_refs(va_pairs, min_ticks=args.min_segment_ticks,
                                    expected_contract=expected_contract)
        assert tr_refs, 'no talker-on segments in stream trace set'
        print(f'STREAM_SEGMENTS train={len(tr_refs)} val={len(va_refs)} '
              f'min_ticks={args.min_segment_ticks} contract={expected_contract}', flush=True)
    else:
        tr_refs, va_refs = tr_pairs, va_pairs
    with np.load(tr_pairs[0][0]) as tz0:
        d_hid_in = int(tz0['h_full'].shape[1])
    tok_pt = (Path(args.tok_table) if getattr(args, 'tok_table', '')
              else build_full_tok_table(Path(args.tok_table) if getattr(args, 'tok_table', '') else FULL_TOK_PATH,
                                        Path(args.model_dir)))
    tok_table = torch.load(tok_pt, map_location='cpu')['emb']
    assert int(tok_table.shape[1]) == d_hid_in, (tok_table.shape, d_hid_in)
    print(f'TRACE_DIM h_full={d_hid_in} tok_table={tok_pt} shape={tuple(tok_table.shape)}', flush=True)
    C_np = np.load(os.environ.get('AIDEN_BOOK_C', '/workspace/fd_work/duplex_thinker/book_C.npy')).astype(np.float32)
    model = PrimeCV2BridgeV3(
        d=args.d, n_layers=args.layers, depth_layers=args.depth_layers,
        nhead=args.nhead, d_ff=args.d * 4, d_hid_in=d_hid_in,
        dropout=args.dropout, in_dropout=args.in_dropout,
        tok_table=tok_table, C=C_np,
    ).cuda()
    start_step = 0
    resume_ck = None
    load_ckpt = getattr(args, 'resume_ckpt', '') or getattr(args, 'init_ckpt', '')
    if load_ckpt:
        ck0 = torch.load(load_ckpt, map_location='cuda', weights_only=False)
        sd0 = ck0['model'] if 'model' in ck0 else ck0
        missing, unexpected = model.load_state_dict(sd0, strict=False)
        start_step = int(ck0.get('step') or 0) if getattr(args, 'resume_ckpt', '') else 0
        if getattr(args, 'resume_ckpt', ''):
            resume_ck = ck0
        print(f'INIT_CKPT {load_ckpt} step={ck0.get("step")} start_step={start_step} '
              f'missing={len(missing)} unexpected={len(unexpected)}', flush=True)
        ck0 = None
        sd0 = None
    n_p = sum(p.numel() for p in model.parameters()) / 1e6
    print(f'PrimeCV2BridgeV3 params={n_p:.1f}M train_views={len(tr_refs)} val_views={len(va_refs)} '
          f'w_speech={args.w_speech} w_onset={args.w_onset} p_own={args.p_own} '
          f'rollout_steps={args.rollout_steps} contract={args.stream_contract}', flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.067)
    rng = np.random.default_rng(777)
    if start_step:
        for _ in range(start_step):
            sched.step()
        if resume_ck is not None:
            if 'optimizer' in resume_ck:
                opt.load_state_dict(resume_ck['optimizer'])
            if 'scheduler' in resume_ck:
                sched.load_state_dict(resume_ck['scheduler'])
            if 'rng' in resume_ck:
                rng.bit_generator.state = resume_ck['rng']
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    best_pred_ce = 1e9
    if resume_ck is not None:
        try:
            best_pred_ce = float(resume_ck['val']['pred']['ce'])
        except (KeyError, TypeError, ValueError):
            pass
    resume_ck = None  # release checkpoint tensors after optimizer/state restoration
    acc = {'cv2': 0.0, 'sp_acc': 0.0, 'on_acc': 0.0}

    for step in range(start_step + 1, args.steps + 1):
        idx = rng.choice(len(tr_refs), size=args.batch, replace=True)
        b = load_batch([tr_refs[i] for i in idx], model, rng=rng, mode='mix',
                       p_pred=args.p_pred, p_hid_only=args.p_hid_only,
                       expected_contract=expected_contract)
        hp, tid, ltid, age, ts, u_lat, prev_cv2, micro_in, y_cv2, y_adv, y_act, y_eos, tmask, fmask = b

        if getattr(args, 'p_own_ramp', 4000) <= 0:
            p_own_cur = args.p_own
        else:
            p_own_cur = args.p_own * min(1.0, max(0.0, (step - getattr(args, 'p_own_warmup', 1000)) / args.p_own_ramp))
        if args.stream_contract == SC.STREAM_CONTRACT_VERSION and p_own_cur > 0.0:
            # Recursive token-level scheduled sampling: each pass conditions on
            # its own predictions from the previous pass for selected sequences.
            own = torch.rand(hp.shape[0], device=hp.device) < p_own_cur
            if own.any():
                model.eval()
                try:
                    cur_prev, cur_micro = prev_cv2, micro_in
                    sel = own[:, None, None]
                    for _ in range(max(1, int(args.rollout_steps))):
                        with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.bfloat16):
                            po = model(hp, tid, ltid, age, ts, u_lat, cur_prev, cur_micro)['cv2_logits'].argmax(-1).long()
                        new_prev, new_micro = _cv2_inputs_from_tokens(po, model.bos_cv2_idx)
                        cur_prev = torch.where(sel, new_prev, cur_prev)
                        cur_micro = torch.where(sel, new_micro, cur_micro)
                    prev_cv2, micro_in = cur_prev, cur_micro
                finally:
                    model.train()
        elif args.stream_contract == 'legacy' and p_own_cur > 0.0:
            model.eval()
            with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.bfloat16):
                po = model(hp, tid, ltid, age, ts, u_lat, prev_cv2, micro_in)['cv2_logits'].argmax(-1)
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
            act_bt = y_act.view(hp.shape[0], hp.shape[1], 2).max(-1).values > 0
            on_bt = compute_onset_mask(act_bt, width=3)
            tm = tmask.view(-1)
            fm = fmask.view(-1)
            act_t = act_bt.view(-1)[tm]
            on_t = on_bt.view(-1)[tm]
            w_t = torch.ones(int(tm.sum()), device='cuda', dtype=torch.float32)
            w_t[act_t] = args.w_speech
            w_t[on_t] = args.w_speech * args.w_onset   # e.g. 2.0 * 2.5 = 5.0x on turn-onset ticks!
            lg = o['cv2_logits'].view(-1, TOKS_PER_TICK, model.cv2_vocab)[tm]
            yt = y_cv2.view(-1, TOKS_PER_TICK)[tm]
            wt = w_t.unsqueeze(-1).expand_as(yt)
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
            pr = lg.argmax(-1)
            acc['cv2'] += float(l_cv2.detach())
            acc['sp_acc'] += float((pr[act_t] == yt[act_t]).float().mean().item()) if act_t.any() else 0.0
            acc['on_acc'] += float((pr[on_t] == yt[on_t]).float().mean().item()) if on_t.any() else 0.0

        if step % args.log_every == 0:
            n = args.log_every
            print(json.dumps({
                'step': step, 'cv2_ce': round(acc['cv2'] / n, 3),
                'sp': round(acc['sp_acc'] / n, 4), 'on': round(acc['on_acc'] / n, 4),
                'p_own': round(p_own_cur, 3), 'lr': round(sched.get_last_lr()[0], 6),
                'min_per_step': round((time.time() - t0) / 60 / step, 4),
            }), flush=True)
            acc = {'cv2': 0.0, 'sp_acc': 0.0, 'on_acc': 0.0}

        if step % args.eval_every == 0 or step == args.steps:
            model.eval()
            gt_ce, gt_sp, gt_on = eval_mode(model, va_refs, args.batch, 'gt_tok',
                                           expected_contract=expected_contract)
            pr_ce, pr_sp, pr_on = eval_mode(model, va_refs, args.batch, 'pred_tok',
                                           expected_contract=expected_contract)
            hi_ce, hi_sp, hi_on = eval_mode(model, va_refs, args.batch, 'hid_only',
                                           expected_contract=expected_contract)
            model.train()
            ev = {
                'step': step,
                'gt': {'ce': gt_ce, 'sp': gt_sp, 'on': gt_on},
                'pred': {'ce': pr_ce, 'sp': pr_sp, 'on': pr_on},
                'hid': {'ce': hi_ce, 'sp': hi_sp, 'on': hi_on},
            }
            print('VAL_V3', json.dumps(ev), flush=True)
            payload = {'model': model.state_dict(), 'args': vars(args), 'step': step, 'val': ev,
                       'contract_version': args.stream_contract,
                       'optimizer': opt.state_dict(), 'scheduler': sched.state_dict(),
                       'rng': rng.bit_generator.state}
            torch.save(payload, out_dir / 'bridge.pt')
            if pr_ce < best_pred_ce:
                best_pred_ce = pr_ce
                torch.save(payload, out_dir / 'bridge_best_pred.pt')
                print(f'NEW_BEST_V3 step={step} pred_ce={pr_ce:.4f} sp={pr_sp:.4f} on={pr_on:.4f}', flush=True)

    print('CV2_V3_DONE', out_dir / 'bridge_best_pred.pt', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', nargs='?', choices=('train',), default='train')
    ap.add_argument('--build-tok-full', action='store_true')
    ap.add_argument('--selftest-cache', action='store_true')
    ap.add_argument('--init-ckpt', default='')
    ap.add_argument('--resume-ckpt', default='',
                    help='own bridge checkpoint to continue training from (restores step/optimizer if saved)')
    ap.add_argument('--traces', default='/workspace/fd_work/talker_v2/traces_stream_v4')
    ap.add_argument('--cv2-toks', default='/workspace/fd_work/talker_v2/cv2_toks')
    ap.add_argument('--out', default='/workspace/fd_work/talker_v2/cv2_bridge_v3_stream_v4')
    ap.add_argument('--stream-contract', choices=(SC.STREAM_CONTRACT_VERSION, 'legacy'),
                    default=SC.STREAM_CONTRACT_VERSION,
                    help='current contract requires aligned retimed traces and regenerated CV2 tokens')
    ap.add_argument('--min-segment-ticks', type=int, default=2,
                    help='streaming contract: minimum talker-on segment length included in train/val views')
    ap.add_argument('--tok-table', default='',
                    help='prebuilt token-embedding table; if absent, build from --model-dir')
    ap.add_argument('--model-dir', default='/workspace/chroma_duplex_demo/models/qwen3.5-4b',
                    help='backbone directory for --build-tok-full / default table build')
    ap.add_argument('--d', type=int, default=512)
    ap.add_argument('--layers', type=int, default=6)
    ap.add_argument('--depth-layers', type=int, default=4)
    ap.add_argument('--nhead', type=int, default=8)
    ap.add_argument('--steps', type=int, default=20000)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--wd', type=float, default=0.05)
    ap.add_argument('--dropout', type=float, default=0.15)
    ap.add_argument('--in-dropout', type=float, default=0.10)
    ap.add_argument('--w-speech', type=float, default=2.0)
    ap.add_argument('--w-onset', type=float, default=2.5)
    ap.add_argument('--label-smooth', type=float, default=0.04)
    ap.add_argument('--p-pred', type=float, default=0.35)
    ap.add_argument('--p-hid-only', type=float, default=0.25)
    ap.add_argument('--p-own', type=float, default=0.30)
    ap.add_argument('--rollout-steps', type=int, default=2,
                    help='predicted-token passes before the training forward')
    ap.add_argument('--p-own-warmup', type=int, default=1000)
    ap.add_argument('--p-own-ramp', type=int, default=4000)
    ap.add_argument('--log-every', type=int, default=200)
    ap.add_argument('--eval-every', type=int, default=2000)
    args = ap.parse_args()
    if args.build_tok_full:
        build_full_tok_table(Path(args.tok_table) if args.tok_table else FULL_TOK_PATH,
                             Path(args.model_dir))
        return
    if args.selftest_cache:
        selftest_cache()
        return
    cmd_train(args)


if __name__ == '__main__':
    main()
