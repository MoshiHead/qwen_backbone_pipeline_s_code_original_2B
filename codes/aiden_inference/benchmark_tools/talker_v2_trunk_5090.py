"""Talker v2 Stage T1: compact cached causal trunk (~30M params) + 4 heads.

Thinker-agnostic: consumes `ThinkerFrame` traces (`h_proj`, `tok_id`, `tok_state`,
optional `user_codes`) plus the lagged emitted agent Mimi latent `[t-1]`.
NO `word_pos`, NO final word duration, NO future lookahead.

Four heads at every 80 ms frame:
  1. `stay_advance`   (2-way: hold vs advance token)
  2. `speech_silence` (2-way: audible vs silence; TEXT_BLANK != silence)
  3. `eos`            (2-way: end-of-speech)
  4. `c0`             (2048-way semantic code)

Streaming KV-cache equivalence is verified by `--selftest-cache` before training.

    python talker_v2_trunk_5090.py --selftest-cache
    python talker_v2_trunk_5090.py train --steps 8000 --batch 8
"""

from __future__ import annotations

import argparse
import json
import math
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


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps).to(x.dtype) * self.w


def apply_rope(x, cos, sin):
    # x: [B, H, T, D]
    d = x.shape[-1] // 2
    x1, x2 = x[..., :d], x[..., d:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


class CausalAttn(nn.Module):
    def __init__(self, d: int, nhead: int):
        super().__init__()
        assert d % nhead == 0
        self.nhead = nhead
        self.hd = d // nhead
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)

    def forward(self, x, cos, sin, kv_cache=None):
        B, T, D = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.nhead, self.hd).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        if kv_cache is not None:
            ck, cv = kv_cache
            k = torch.cat([ck, k], dim=2)
            v = torch.cat([cv, v], dim=2)
        new_cache = (k, v)
        if kv_cache is not None and T == 1:
            # Single-frame streaming decode attends to all cached past frames
            y = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        else:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=(kv_cache is None))
        y = y.transpose(1, 2).contiguous().view(B, T, D)
        return self.proj(y), new_cache


class Block(nn.Module):
    def __init__(self, d: int = 512, nhead: int = 8, d_ff: int = 2048):
        super().__init__()
        self.n1 = RMSNorm(d)
        self.attn = CausalAttn(d, nhead)
        self.n2 = RMSNorm(d)
        self.mlp = nn.Sequential(
            nn.Linear(d, d_ff, bias=False),
            nn.SiLU(),
            nn.Linear(d_ff, d, bias=False),
        )

    def forward(self, x, cos, sin, kv_cache=None):
        a, new_cache = self.attn(self.n1(x), cos, sin, kv_cache)
        x = x + a
        x = x + self.mlp(self.n2(x))
        return x, new_cache


class TalkerV2Trunk(nn.Module):
    """~30M-param cached causal transformer operating at 80 ms frames."""

    def __init__(self, d: int = 512, n_layers: int = 6, nhead: int = 8,
                 d_ff: int = 2048, d_hid_in: int = TC.D_HID_PROJ,
                 vocab_size: int = 248320, max_len: int = 1024,
                 C: np.ndarray | None = None):
        super().__init__()
        self.d = d
        self.n_layers = n_layers
        self.hd = d // nhead
        self.vocab_size = vocab_size

        # Frozen Mimi codebook table [8, 2048, 512] if provided
        if C is not None:
            self.register_buffer('C', torch.from_numpy(C).float())
        else:
            self.register_buffer('C', torch.zeros(TC.BOOKS, TC.CODEBOOK_SIZE, TC.LATENT_DIM))

        # Input projections (compact & thinker-agnostic)
        self.agent_proj = nn.Linear(TC.LATENT_DIM, d)
        self.user_proj = nn.Linear(TC.LATENT_DIM, d)
        self.hid_proj = nn.Linear(d_hid_in, d)
        self.tok_emb = nn.Embedding(vocab_size + 1, 64)      # factored: 15.9M vs 127M
        self.tok_proj = nn.Linear(64, d, bias=False)
        self.blank_tok_idx = vocab_size
        self.state_emb = nn.Embedding(3, d)                 # 0=tok, 1=BLANK, 2=SIL
        self.sub_emb = nn.Embedding(TC.FRAMES_PER_TICK, d)  # 0 or 1 inside 160 ms tick

        self.blocks = nn.ModuleList([Block(d, nhead, d_ff) for _ in range(n_layers)])
        self.norm = RMSNorm(d)

        # Four heads
        self.h_adv = nn.Linear(d, 2)        # stay / advance
        self.h_act = nn.Linear(d, 2)        # silence / speech
        self.h_eos = nn.Linear(d, 2)        # continue / end-of-speech
        self.h_c0 = nn.Linear(d, TC.CODEBOOK_SIZE)

        # Precompute RoPE table
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, self.hd, 2).float() / self.hd))
        t = torch.arange(max_len).float()
        freqs = torch.outer(t, inv_freq)
        self.register_buffer('rope_cos', freqs.cos()[None, None], persistent=False)
        self.register_buffer('rope_sin', freqs.sin()[None, None], persistent=False)

    def codes_to_latent(self, codes: torch.Tensor) -> torch.Tensor:
        """Exact linear sum of Mimi book contributions: codes [..., 8] -> [..., 512]."""
        out = self.C[0][codes[..., 0]]
        for k in range(1, self.C.shape[0]):
            out = out + self.C[k][codes[..., k]]
        return out

    def build_inputs(self, agent_lat_lag, user_lat, h_proj, tok_id, tok_state, sub_idx):
        tid = torch.where(tok_id >= 0, tok_id.clamp(max=self.vocab_size - 1),
                          torch.full_like(tok_id, self.blank_tok_idx))
        return (self.agent_proj(agent_lat_lag)
                + self.user_proj(user_lat)
                + self.hid_proj(h_proj)
                + self.tok_proj(self.tok_emb(tid))
                + self.state_emb(tok_state)
                + self.sub_emb(sub_idx))

    def forward(self, agent_lat_lag, user_lat, h_proj, tok_id, tok_state, sub_idx,
                kv_caches=None, pos_offset: int = 0):
        x = self.build_inputs(agent_lat_lag, user_lat, h_proj, tok_id, tok_state, sub_idx)
        T = x.shape[1]
        cos = self.rope_cos[:, :, pos_offset:pos_offset + T].to(x.dtype)
        sin = self.rope_sin[:, :, pos_offset:pos_offset + T].to(x.dtype)
        new_caches = []
        for i, blk in enumerate(self.blocks):
            c = None if kv_caches is None else kv_caches[i]
            x, nc = blk(x, cos, sin, c)
            new_caches.append(nc)
        h = self.norm(x)
        return {
            'h': h,
            'adv': self.h_adv(h),
            'act': self.h_act(h),
            'eos': self.h_eos(h),
            'c0': self.h_c0(h),
            'kv_caches': new_caches,
        }


def selftest_cache() -> None:
    """Prove frame-by-frame streaming KV cache == parallel teacher-forced pass."""
    torch.manual_seed(0)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    m = TalkerV2Trunk(d=256, n_layers=4, nhead=4, d_ff=1024, vocab_size=1024).to(dev).eval()
    B, T = 2, 16
    a_lat = torch.randn(B, T, TC.LATENT_DIM, device=dev)
    u_lat = torch.randn(B, T, TC.LATENT_DIM, device=dev)
    h_p = torch.randn(B, T, TC.D_HID_PROJ, device=dev)
    tid = torch.randint(-1, 1024, (B, T), device=dev)
    st = torch.randint(0, 3, (B, T), device=dev)
    sub = torch.arange(T, device=dev).unsqueeze(0).expand(B, T) % 2
    with torch.no_grad():
        par = m(a_lat, u_lat, h_p, tid, st, sub)
        caches = None
        outs = []
        for t in range(T):
            step = m(a_lat[:, t:t+1], u_lat[:, t:t+1], h_p[:, t:t+1],
                     tid[:, t:t+1], st[:, t:t+1], sub[:, t:t+1],
                     kv_caches=caches, pos_offset=t)
            caches = step['kv_caches']
            outs.append(step['c0'])
        seq_c0 = torch.cat(outs, dim=1)
        diff = float((par['c0'] - seq_c0).abs().max().item())
    n_p = sum(p.numel() for p in TalkerV2Trunk(C=None).parameters()) / 1e6
    print(f'CACHE_SELFTEST max_abs_diff={diff:.2e}  full_trunk_params={n_p:.1f}M', flush=True)
    assert diff < 1e-4, f'KV cache mismatch: {diff}'
    print('CACHE_SELFTEST PASS', flush=True)


def load_trace_batch(paths, C_torch):
    items = [np.load(p) for p in paths]
    B = len(items)
    F_max = max(int(it['ticks']) * TC.FRAMES_PER_TICK for it in items)
    agent_lat = torch.zeros(B, F_max, TC.LATENT_DIM, device='cuda')
    user_lat = torch.zeros(B, F_max, TC.LATENT_DIM, device='cuda')
    h_proj = torch.zeros(B, F_max, TC.D_HID_PROJ, device='cuda')
    tok_id = torch.full((B, F_max), -1, dtype=torch.long, device='cuda')
    tok_state = torch.full((B, F_max), TC.STATE_SILENCE, dtype=torch.long, device='cuda')
    sub_idx = torch.arange(F_max, device='cuda').unsqueeze(0).expand(B, F_max) % 2
    y_adv = torch.zeros(B, F_max, dtype=torch.long, device='cuda')
    y_act = torch.zeros(B, F_max, dtype=torch.long, device='cuda')
    y_eos = torch.zeros(B, F_max, dtype=torch.long, device='cuda')
    y_c0 = torch.zeros(B, F_max, dtype=torch.long, device='cuda')
    mask = torch.zeros(B, F_max, dtype=torch.bool, device='cuda')

    def codes_lat(cd):
        t = torch.from_numpy(cd).long().cuda()
        out = C_torch[0][t[..., 0]]
        for k in range(1, C_torch.shape[0]):
            out = out + C_torch[k][t[..., k]]
        return out

    for b, it in enumerate(items):
        T = int(it['ticks'])
        Fn = T * TC.FRAMES_PER_TICK
        ac = it['agent_codes'].reshape(Fn, TC.BOOKS)
        uc = it['user_codes'].reshape(Fn, TC.BOOKS)
        a_l = codes_lat(ac)
        if Fn > 1:
            agent_lat[b, 1:Fn] = a_l[:-1]
        user_lat[b, :Fn] = codes_lat(uc)
        hp = torch.from_numpy(it['h_proj']).float().cuda()
        h_proj[b, :Fn] = hp.repeat_interleave(TC.FRAMES_PER_TICK, dim=0)
        ti = torch.from_numpy(it['tok_id_tick']).long().cuda()
        tok_id[b, :Fn] = ti.repeat_interleave(TC.FRAMES_PER_TICK, dim=0)
        ts = torch.from_numpy(it['tok_state_tick']).long().cuda()
        tok_state[b, :Fn] = ts.repeat_interleave(TC.FRAMES_PER_TICK, dim=0)
        y_adv[b, :Fn] = torch.from_numpy(it['stay_advance']).long().cuda()
        y_act[b, :Fn] = torch.from_numpy(it['speech_silence']).long().cuda()
        y_eos[b, :Fn] = torch.from_numpy(it['eos']).long().cuda()
        y_c0[b, :Fn] = torch.from_numpy(ac[:, 0]).long().cuda()
        mask[b, :Fn] = True
    return agent_lat, user_lat, h_proj, tok_id, tok_state, sub_idx, y_adv, y_act, y_eos, y_c0, mask


def cmd_train(args):
    traces = Path(args.traces)
    tr_paths = sorted((traces / 'train').glob('*.npz'))
    va_paths = sorted((traces / 'val').glob('*.npz'))
    assert tr_paths, f'no train traces in {traces}/train'
    C_np = np.load(os.environ.get('AIDEN_BOOK_C', '/workspace/fd_work/duplex_thinker/book_C.npy')).astype(np.float32)
    model = TalkerV2Trunk(d=args.d, n_layers=args.layers, nhead=args.nhead,
                          d_ff=args.d * 4, C=C_np).cuda()
    C_t = model.C
    n_p = sum(p.numel() for p in model.parameters()) / 1e6
    print(f'TalkerV2Trunk params={n_p:.1f}M train={len(tr_paths)} val={len(va_paths)}', flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    rng = np.random.default_rng(0)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    best_c0_sp = -1.0
    acc = {'adv': 0.0, 'act': 0.0, 'eos': 0.0, 'c0': 0.0}
    for step in range(1, args.steps + 1):
        idx = rng.choice(len(tr_paths), size=args.batch, replace=True)
        batch = load_trace_batch([tr_paths[i] for i in idx], C_t)
        a_l, u_l, hp, tid, ts, sub, ya, yac, ye, yc0, mask = batch
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            o = model(a_l, u_l, hp, tid, ts, sub)
            m = mask.view(-1)
            la = F.cross_entropy(o['adv'].view(-1, 2)[m], ya.view(-1)[m])
            lac = F.cross_entropy(o['act'].view(-1, 2)[m], yac.view(-1)[m])
            le = F.cross_entropy(o['eos'].view(-1, 2)[m], ye.view(-1)[m])
            lc = F.cross_entropy(o['c0'].view(-1, TC.CODEBOOK_SIZE)[m], yc0.view(-1)[m])
            loss = lc + 0.5 * (la + lac + le)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        acc['adv'] += float(la.detach()); acc['act'] += float(lac.detach())
        acc['eos'] += float(le.detach()); acc['c0'] += float(lc.detach())
        if step % args.log_every == 0:
            print(json.dumps({
                'step': step,
                'c0': round(acc['c0'] / args.log_every, 3),
                'adv': round(acc['adv'] / args.log_every, 3),
                'act': round(acc['act'] / args.log_every, 3),
                'eos': round(acc['eos'] / args.log_every, 3),
                'min': round((time.time() - t0) / 60 / step, 4),
            }), flush=True)
            acc = {'adv': 0.0, 'act': 0.0, 'eos': 0.0, 'c0': 0.0}
        if step % args.eval_every == 0 or step == args.steps:
            model.eval()
            ok = {'adv': 0, 'act': 0, 'eos': 0, 'c0': 0, 'c0_sp': 0}
            tot = {'all': 0, 'sp': 0}
            with torch.no_grad():
                for i in range(0, min(len(va_paths), 64), args.batch):
                    b = load_trace_batch(va_paths[i:i + args.batch], C_t)
                    a_l, u_l, hp, tid, ts, sub, ya, yac, ye, yc0, mask = b
                    o = model(a_l, u_l, hp, tid, ts, sub)
                    m = mask.view(-1)
                    sp = m & (yac.view(-1) == 1)
                    ok['adv'] += int((o['adv'].view(-1, 2).argmax(-1)[m] == ya.view(-1)[m]).sum())
                    ok['act'] += int((o['act'].view(-1, 2).argmax(-1)[m] == yac.view(-1)[m]).sum())
                    ok['eos'] += int((o['eos'].view(-1, 2).argmax(-1)[m] == ye.view(-1)[m]).sum())
                    pc0 = o['c0'].view(-1, TC.CODEBOOK_SIZE).argmax(-1)
                    ok['c0'] += int((pc0[m] == yc0.view(-1)[m]).sum())
                    ok['c0_sp'] += int((pc0[sp] == yc0.view(-1)[sp]).sum())
                    tot['all'] += int(m.sum()); tot['sp'] += int(sp.sum())
            model.train()
            ev = {
                'step': step,
                'adv_acc': round(ok['adv'] / max(1, tot['all']), 4),
                'act_acc': round(ok['act'] / max(1, tot['all']), 4),
                'eos_acc': round(ok['eos'] / max(1, tot['all']), 4),
                'c0_all': round(ok['c0'] / max(1, tot['all']), 4),
                'c0_speech': round(ok['c0_sp'] / max(1, tot['sp']), 4),
            }
            print('VAL', json.dumps(ev), flush=True)
            torch.save({'model': model.state_dict(), 'args': vars(args), 'step': step, 'val': ev},
                       out_dir / 'trunk.pt')
            if ev['c0_speech'] > best_c0_sp:
                best_c0_sp = ev['c0_speech']
                torch.save({'model': model.state_dict(), 'args': vars(args), 'step': step, 'val': ev},
                           out_dir / 'trunk_best.pt')
                print(f'NEW_BEST step={step} c0_speech={best_c0_sp:.4f}', flush=True)
    print('TRUNK_DONE', out_dir / 'trunk.pt', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', nargs='?', choices=('train',), default='train')
    ap.add_argument('--selftest-cache', action='store_true')
    ap.add_argument('--traces', default='/workspace/fd_work/talker_v2/traces')
    ap.add_argument('--out', default='/workspace/fd_work/talker_v2/trunk_t1')
    ap.add_argument('--d', type=int, default=512)
    ap.add_argument('--layers', type=int, default=6)
    ap.add_argument('--nhead', type=int, default=8)
    ap.add_argument('--steps', type=int, default=6000)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--log-every', type=int, default=200)
    ap.add_argument('--eval-every', type=int, default=1000)
    args = ap.parse_args()
    if args.selftest_cache:
        selftest_cache()
        return
    cmd_train(args)


if __name__ == '__main__':
    main()
