"""End-to-end TRUE STREAMING eval of PrimeCV2BridgeV3 (full 2560-d h_self + full Qwen embed)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, '/workspace/fd_work/code')
sys.path.insert(0, '/workspace/cosyvoice_src')
sys.path.insert(0, '/workspace/cosyvoice_src/third_party/Matcha-TTS')

import talker_contract as TC  # noqa: E402
from talker_cv2_bridge_v2_5090 import (  # noqa: E402
    TOKS_PER_TICK,
    compute_last_active_np,
    pred_tok_to_inputs,
)
from talker_cv2_bridge_v3_5090 import D_FULL, FULL_TOK_PATH, PrimeCV2BridgeV3  # noqa: E402
from talker_cv2_stream_audit_5090 import load_cosy2, stream_synth  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--out', default='/workspace/fd_work/talker_v2/renders_cv2_v3')
    ap.add_argument('--traces-dir', default='/workspace/fd_work/talker_v2/traces_full')
    ap.add_argument('--n', type=int, default=12)
    ap.add_argument('--temp', type=float, default=0.5)
    ap.add_argument('--top-p', type=float, default=0.85)
    ap.add_argument('--top-k', type=int, default=20)
    ap.add_argument('--hop', type=int, default=12)
    ap.add_argument('--flow-steps', type=int, default=4)
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location='cuda')
    ca = ck['args']
    tok_table = torch.load(FULL_TOK_PATH, map_location='cpu')['emb']
    C_np = np.load('/workspace/fd_work/duplex_thinker/book_C.npy').astype(np.float32)
    model = PrimeCV2BridgeV3(
        d=ca.get('d', 512), n_layers=ca.get('layers', 6),
        depth_layers=ca.get('depth_layers', 4), nhead=ca.get('nhead', 8),
        d_ff=ca.get('d', 512) * 4, d_hid_in=D_FULL,
        tok_table=tok_table, C=C_np,
    ).cuda().eval()
    model.load_state_dict(ck['model'], strict=False)
    print(f'Loaded PrimeCV2BridgeV3 {args.ckpt} step={ck.get("step")} val={ck.get("val")}', flush=True)

    flow, hift, ptok, pmel, spk = load_cosy2()
    ids = [w['id'] for w in json.loads(Path('/workspace/fd_work/talker_v2/renders_cv2/manifest.json').read_text())['windows']][:args.n]
    tr_d = Path(args.traces_dir) / 'test'
    cv_d = Path('/workspace/fd_work/talker_v2/cv2_toks/test')
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = {'ckpt': args.ckpt, 'step': ck.get('step'), 'modes': {}, 'windows': [{'id': i} for i in ids]}
    for mode in ('gt_tok', 'pred_tok', 'hid_only'):
        md = out_dir / mode
        md.mkdir(parents=True, exist_ok=True)
        acc_sum, tok_tot = 0, 0
        lat_ms = []
        for wid in ids:
            tz = np.load(tr_d / f'{wid}.npz')
            cz = np.load(cv_d / f'{wid}.npz')
            T = int(tz['ticks'])
            hp = torch.from_numpy(tz['h_full']).to(device='cuda', dtype=torch.bfloat16).unsqueeze(0)
            uc = torch.from_numpy(tz['user_codes'].reshape(1, T, 2, TC.BOOKS)).long().cuda()
            u_lat = model.user_codes_to_lat(uc).to(torch.bfloat16)
            gt_cv2 = torch.from_numpy(cz['cv2_tok'][:T * TOKS_PER_TICK]).long().cuda().view(T, TOKS_PER_TICK)
            if mode == 'gt_tok':
                ti_np = tz['tok_id_tick'].astype(np.int64)
                st_np = tz['tok_state_tick'].astype(np.int64)
            elif mode == 'pred_tok':
                ti_np, st_np = pred_tok_to_inputs(tz['pred_tok_tick'])
            else:
                ti_np = np.full(T, -1, dtype=np.int64)
                st_np = np.full(T, TC.STATE_BLANK, dtype=np.int64)
            la_np, ag_np = compute_last_active_np(ti_np, st_np)
            tid = torch.from_numpy(ti_np).cuda().unsqueeze(0)
            ltid = torch.from_numpy(la_np).cuda().unsqueeze(0)
            age = torch.from_numpy(ag_np).cuda().unsqueeze(0)
            ts = torch.from_numpy(st_np).cuda().unsqueeze(0)

            mc = None
            prev_em = torch.full((1, 1, TOKS_PER_TICK), model.bos_cv2_idx, dtype=torch.long, device='cuda')
            prev_last = torch.full((1,), model.bos_cv2_idx, dtype=torch.long, device='cuda')
            free_toks = []
            with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.bfloat16):
                for t in range(T):
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    ht, mc = model.macro_forward(
                        hp[:, t:t + 1], tid[:, t:t + 1], ltid[:, t:t + 1], age[:, t:t + 1],
                        ts[:, t:t + 1], u_lat[:, t:t + 1], prev_em, kv_caches=mc, pos_offset=t,
                    )
                    tk = model.sample_tick_tokens(ht[:, 0], prev_last, temperature=args.temp, top_p=args.top_p, top_k=args.top_k)
                    torch.cuda.synchronize()
                    if t >= 3:
                        lat_ms.append((time.perf_counter() - t0) * 1000.0)
                    free_toks.append(tk[0])
                    prev_em = tk.unsqueeze(1)
                    prev_last = tk[:, -1]
            ft = torch.stack(free_toks, dim=0)
            acc_sum += int((ft == gt_cv2).sum())
            tok_tot += int(gt_cv2.numel())
            wav, _, _, _ = stream_synth(flow, hift, ptok, pmel, spk, ft.reshape(-1),
                                        hop_tok=args.hop, n_timesteps=args.flow_steps, ctx_toks=50)
            sf.write(md / f'{wid}.wav', wav, 24000)
        summary['modes'][mode] = {
            'free_tok_acc': round(acc_sum / max(1, tok_tot), 4),
            'bridge_ms_p50': round(float(np.median(lat_ms)), 2),
            'bridge_ms_p99': round(float(np.percentile(lat_ms, 99)), 2),
        }
        print(f'EVAL_V3 {mode:10s} | free_tok_acc={summary["modes"][mode]["free_tok_acc"]:.4f} | bridge_p50={summary["modes"][mode]["bridge_ms_p50"]}ms p99={summary["modes"][mode]["bridge_ms_p99"]}ms', flush=True)
    (out_dir / 'manifest.json').write_text(json.dumps(summary, indent=2))
    print('EVAL_V3_DONE', json.dumps(summary['modes']), flush=True)


if __name__ == '__main__':
    main()
