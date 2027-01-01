"""Probe talker fixes on known-good traces: clipping gain and greedy decoding."""
from __future__ import annotations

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

from talker_contract import BOOKS  # noqa: E402
from talker_cv2_bridge_v2_5090 import TOKS_PER_TICK, compute_last_active_np  # noqa: E402
from talker_cv2_stream_audit_5090 import load_cosy2, stream_synth  # noqa: E402
from validate_talker_known_good_5090 import (  # noqa: E402
    TRACE_ROOT, CV2_ROOT, load_bridge, live_state_from_gt,
)


@torch.no_grad()
def render(bridge, flow, hift, ptok, pmel, spk, h_full, ti, ts, u_codes,
           seed=2026, temperature=0.5, fix_clip=False, stats_out=None):
    T = int(h_full.shape[0])
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    hp = torch.from_numpy(h_full).to(device='cuda', dtype=torch.bfloat16).unsqueeze(0)
    uc = torch.from_numpy(u_codes.reshape(1, T, 2, BOOKS)).long().cuda()
    u_lat = bridge.user_codes_to_lat(uc).to(torch.bfloat16)
    la_np, ag_np = compute_last_active_np(np.asarray(ti, dtype=np.int64),
                                          np.asarray(ts, dtype=np.int64))
    tid = torch.from_numpy(np.asarray(ti, dtype=np.int64)).cuda().unsqueeze(0)
    ltid = torch.from_numpy(la_np).cuda().unsqueeze(0)
    age = torch.from_numpy(ag_np).cuda().unsqueeze(0)
    ts_t = torch.from_numpy(np.asarray(ts, dtype=np.int64)).cuda().unsqueeze(0)
    mc = None
    prev_em = torch.full((1, 1, TOKS_PER_TICK), bridge.bos_cv2_idx,
                         dtype=torch.long, device='cuda')
    prev_last = torch.full((1,), bridge.bos_cv2_idx, dtype=torch.long, device='cuda')
    free = []
    with torch.amp.autocast('cuda', dtype=torch.bfloat16):
        for t in range(T):
            ht, mc = bridge.macro_forward(
                hp[:, t:t + 1], tid[:, t:t + 1], ltid[:, t:t + 1],
                age[:, t:t + 1], ts_t[:, t:t + 1], u_lat[:, t:t + 1],
                prev_em, kv_caches=mc, pos_offset=t,
            )
            tk = bridge.sample_tick_tokens(ht[:, 0], prev_last,
                                           temperature=temperature,
                                           top_p=0.85, top_k=20)
            free.append(tk[0])
            prev_em = tk.unsqueeze(1)
            prev_last = tk[:, -1]
    ft = torch.stack(free, dim=0).reshape(-1)
    stats = {} if stats_out is None else stats_out
    wav, chunk_ms, boundaries, ttfa = stream_synth(
        flow, hift, ptok, pmel, spk, ft, hop_tok=12, n_timesteps=4, ctx_toks=50,
        fix_clip=fix_clip, stats_out=stats)
    return ft.to(torch.int32).cpu().numpy(), np.asarray(wav, np.float32), stats, chunk_ms, ttfa


def main():
    out = Path('/workspace/fd_work/validation/talker_fix_probe')
    out.mkdir(parents=True, exist_ok=True)
    bridge = load_bridge()
    flow, hift, ptok, pmel, spk = load_cosy2()
    report = {}
    for wid in ['min-14051ccc-cont_w0', 'sup-06ac78c0_w0']:
        tz = np.load(TRACE_ROOT / f'{wid}.npz')
        cz = np.load(CV2_ROOT / f'{wid}.npz')
        T = int(tz['ticks'])
        h = np.asarray(tz['h_full'], dtype=np.float16)
        ti = np.asarray(tz['tok_id_tick'], dtype=np.int64)
        ts = live_state_from_gt(ti, np.asarray(tz['tok_state_tick'], dtype=np.int64))
        uc = np.asarray(tz['user_codes'], dtype=np.int16)
        gt_cv2 = np.asarray(cz['cv2_tok'], dtype=np.int64)
        rec = {'T': T, 'gt_cv2_len': int(len(gt_cv2)), 'modes': {}}
        configs = [
            ('base_t05_clip', 0.5, False),
            ('fixed_t05', 0.5, True),
            ('fixed_greedy', 0.0, True),
        ]
        for name, temp, fix in configs:
            t0 = time.time()
            toks, wav, stats, chunk_ms, ttfa = render(
                bridge, flow, hift, ptok, pmel, spk, h, ti, ts, uc,
                seed=2026, temperature=temp, fix_clip=fix)
            wp = out / f'{wid}__{name}.wav'
            sf.write(str(wp), np.clip(wav, -1, 1), 24000)
            acc = float((toks == gt_cv2[:len(toks)]).mean()) if len(toks) == len(gt_cv2[:len(toks)]) else None
            rec['modes'][name] = {
                'wav': str(wp), 'wall_s': round(time.time() - t0, 2),
                'free_tok_acc': None if acc is None else round(acc, 4),
                'rms': round(float(np.sqrt(np.mean(wav ** 2))), 6),
                'peak': round(float(np.abs(wav).max()), 4),
                'stats': {k: (round(v, 6) if isinstance(v, float) else v) for k, v in stats.items()},
                'chunk_ms_p50': round(float(np.median(chunk_ms)), 2),
                'ttfa_ms_est': round(float(ttfa), 1),
            }
            print(wid, name, json.dumps(rec['modes'][name]), flush=True)
        report[wid] = rec
        (out / 'report.json').write_text(json.dumps(report, indent=1), encoding='utf-8')
    print('TALKER_FIX_PROBE_DONE', flush=True)


if __name__ == '__main__':
    main()
