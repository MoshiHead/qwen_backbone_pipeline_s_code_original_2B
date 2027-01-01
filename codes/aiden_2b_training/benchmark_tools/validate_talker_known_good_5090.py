"""Validate the frozen CV2 talker on known-good answer traces (four held-out windows).

Renders:
  gt_s34_broad : ground-truth text/state from traces_full_s34 (training semantics)
  gt_s34_live  : ground-truth text ids, live-like narrow token/blank/silence states
  gt_s37_live  : same text/state, hidden states recomputed teacher-forced from s37

No thinker free-running generation is used.  ASR scoring is done separately with
proper 24k -> 16k resampling.
"""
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
import duplex_thinker_s21_5090 as S21  # noqa: E402
import duplex_thinker_s22_5090 as S22  # noqa: E402
from talker_cv2_bridge_v2_5090 import (  # noqa: E402
    TOKS_PER_TICK, compute_last_active_np, pred_tok_to_inputs,
)
from talker_cv2_bridge_v3_5090 import (  # noqa: E402
    D_FULL, FULL_TOK_PATH, PrimeCV2BridgeV3,
)
from talker_cv2_stream_audit_5090 import (  # noqa: E402
    load_cosy2, seam_ratio, stream_synth,
)

TRACE_ROOT = Path('/workspace/fd_work/talker_v2/traces_full_s34/test')
CV2_ROOT = Path('/workspace/fd_work/talker_v2/cv2_toks/test')
WIN_ROOT = Path('/workspace/fd_work/duplex_windows_v2/constructed/test')
BRIDGE_CKPT = '/workspace/fd_work/talker_v2/cv2_bridge_v3_full/bridge_best_pred.pt'
S37_CKPT = '/workspace/fd_work/duplex_thinker/s37_bargefeat/ckpt_step300.pt'
WINDOWS = [
    'min-14051ccc-cont_w0',
    'sup-06ac78c0_w0',
    'warmup-07a63db5_w0',
    'bc-27e4c59c-silent_w0',
]
SAMPLES_PER_TICK_24K = 3840


def load_sess_tracks():
    mp = {}
    for p in (Path('/workspace/fd_work/duplex_rendered/extend/manifest.jsonl'),
              Path('/workspace/fd_work/duplex_rendered/full/manifest.jsonl')):
        if not p.exists():
            continue
        with p.open() as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    mp[str(r['id'])] = (Path(r['user']), Path(r['agent']))
    return mp


def live_state_from_gt(ti: np.ndarray, old_state: np.ndarray) -> np.ndarray:
    """Convert gt token ids + old broad state to narrow live state semantics."""
    ti = np.asarray(ti)
    old_state = np.asarray(old_state)
    st = np.where(ti >= 0, int(TC.STATE_TOKEN), int(TC.STATE_BLANK))
    st = np.where((ti < 0) & (old_state == int(TC.STATE_SILENCE)),
                  int(TC.STATE_SILENCE), st)
    return st.astype(np.int64)


def load_bridge():
    ck = torch.load(BRIDGE_CKPT, map_location='cuda')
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
    print(f'Loaded bridge {BRIDGE_CKPT} step={ck.get("step")}', flush=True)
    return model


def load_s37():
    C = S21.book_C()
    model, tok, fusion, heads, d_model = S21.make_model('both', C)
    fusion.no_type_shift = True
    S22.apply_lora(model, 24, 128, 128)
    ck = torch.load(S37_CKPT, map_location='cuda', weights_only=False)
    fusion.load_state_dict(ck['fusion'], strict=False)
    for k, v in ck['heads'].items():
        if k in heads:
            heads[k].load_state_dict(v)
    mods = {n: m for n, m in model.named_modules()
            if m.__class__.__name__ == 'LoRALinear'}
    for n, sd in (ck.get('lora') or {}).items():
        if n in mods and mods[n].A.shape == sd['A'].shape and mods[n].B.shape == sd['B'].shape:
            mods[n].A.data.copy_(sd['A'].cuda())
            mods[n].B.data.copy_(sd['B'].cuda())
    model.eval()
    print(f'Loaded s37 thinker {S37_CKPT} step={ck.get("step")}', flush=True)
    return model, tok, fusion, heads, d_model


def rms_stats(wav: np.ndarray, sr: int = 24000) -> dict:
    wav = np.asarray(wav, dtype=np.float32).reshape(-1)
    n100 = len(wav) // 2400
    prof = [float(np.sqrt(np.mean(wav[i * 2400:(i + 1) * 2400] ** 2)))
            for i in range(n100)]
    active = np.asarray([p > 0.01 for p in prof])
    nz = np.flatnonzero(np.abs(wav) > 1e-4)
    on = float(nz[0] / sr) if len(nz) else None
    off = float(nz[-1] / sr) if len(nz) else None
    tail_n = min(len(wav), int(0.25 * sr))
    tail = wav[-tail_n:] if tail_n else np.zeros(0)
    return {
        'duration_s': round(len(wav) / sr, 3),
        'rms': round(float(np.sqrt(np.mean(wav ** 2))), 6),
        'peak': round(float(np.max(np.abs(wav))) if len(wav) else 0.0, 4),
        'first_abs_gt_1e-4_s': on,
        'last_abs_gt_1e-4_s': off,
        'active_100ms_fraction': round(float(active.mean()), 3) if len(active) else 0.0,
        'tail_250ms_rms': round(float(np.sqrt(np.mean(tail ** 2))) if len(tail) else 0.0, 6),
        'tail_250ms_peak': round(float(np.max(np.abs(tail))) if len(tail) else 0.0, 4),
        'rms_100ms': [round(x, 5) for x in prof[:80]],
        'max_zero_gap_ms': max((
            int(round(gap * 2400 * 1000 / sr)) for gap in np.diff(
                np.flatnonzero(np.asarray(prof) > 0.005))) if active.any() else 0),
    }


@torch.no_grad()
def render_one(bridge, flow, hift, ptok, pmel, spk, h_full, ti, ts,
               u_codes, seed=2026):
    T = int(h_full.shape[0])
    assert len(ti) == T and len(ts) == T
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    hp = torch.from_numpy(h_full).to(device='cuda', dtype=torch.bfloat16).unsqueeze(0)
    uc = torch.from_numpy(u_codes.reshape(1, T, 2, TC.BOOKS)).long().cuda()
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
    lat = []
    with torch.amp.autocast('cuda', dtype=torch.bfloat16):
        for t in range(T):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            ht, mc = bridge.macro_forward(
                hp[:, t:t + 1], tid[:, t:t + 1], ltid[:, t:t + 1],
                age[:, t:t + 1], ts_t[:, t:t + 1], u_lat[:, t:t + 1],
                prev_em, kv_caches=mc, pos_offset=t,
            )
            tk = bridge.sample_tick_tokens(ht[:, 0], prev_last, temperature=0.5,
                                           top_p=0.85, top_k=20)
            torch.cuda.synchronize()
            if t >= 3:
                lat.append((time.perf_counter() - t0) * 1000.0)
            free.append(tk[0])
            prev_em = tk.unsqueeze(1)
            prev_last = tk[:, -1]
    ft = torch.stack(free, dim=0).reshape(-1)
    t0 = time.perf_counter()
    wav, chunk_ms, boundaries, ttfa_ms = stream_synth(
        flow, hift, ptok, pmel, spk, ft, hop_tok=12, n_timesteps=4, ctx_toks=50)
    synth_wall_ms = (time.perf_counter() - t0) * 1000.0
    return {
        'tokens': ft.to(torch.int32).cpu().numpy(),
        'wav': np.asarray(wav, dtype=np.float32),
        'chunk_ms': [round(float(x), 2) for x in chunk_ms],
        'chunk_wall_ms': round(synth_wall_ms, 2),
        'ttfa_ms_est': round(float(ttfa_ms), 1),
        'seam_ratio': round(float(seam_ratio(wav, boundaries)), 3),
        'bridge_ms_p50': round(float(np.median(lat)) if lat else 0.0, 2),
        'bridge_ms_p99': round(float(np.percentile(lat, 99)) if lat else 0.0, 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='/workspace/fd_work/validation/talker_known_good')
    ap.add_argument('--windows', default=','.join(WINDOWS))
    ap.add_argument('--seed-offset', type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    names = [x for x in args.windows.split(',') if x]

    bridge = load_bridge()
    flow, hift, ptok, pmel, spk = load_cosy2()
    print('Loaded CosyVoice2', flush=True)

    model37, tok, fusion, heads, d_model = load_s37()
    sess_tracks = load_sess_tracks()

    report = {'windows': {}, 'bridge': BRIDGE_CKPT, 's37': S37_CKPT}
    for wid in names:
        tz = np.load(TRACE_ROOT / f'{wid}.npz')
        cz = np.load(CV2_ROOT / f'{wid}.npz')
        T = int(tz['ticks'])
        h34 = np.asarray(tz['h_full'], dtype=np.float16)
        ti_gt = np.asarray(tz['tok_id_tick'], dtype=np.int64)
        st_broad = np.asarray(tz['tok_state_tick'], dtype=np.int64)
        st_live = live_state_from_gt(ti_gt, st_broad)
        u_codes = np.asarray(tz['user_codes'], dtype=np.int16)
        gt_cv2 = np.asarray(cz['cv2_tok'], dtype=np.int64)

        # Compute s37 teacher-forced h_full on the same legacy window.  Build the
        # batch without retiming; the trace text and token count match the window.
        p = WIN_ROOT / f'{wid}.npz'
        w = S21.build_batch([p], tok, True, True, stream_contract='legacy')[0]
        with torch.no_grad():
            out37 = S21.forward_batch([w], model37, tok, fusion, heads)
        h37 = out37[7].to(torch.float16).cpu().numpy()
        assert h37.shape == h34.shape, (h37.shape, h34.shape)
        # Verify the legacy window's text timeline matches the trace GT.
        w_text = np.asarray(w['text'], dtype=np.int64)
        if len(w_text) == len(ti_gt):
            mismatch = int((w_text != ti_gt).sum())
        else:
            mismatch = -1

        # Reference agent track slice.
        z_raw = np.load(p)
        sid = str(np.asarray(z_raw['id']).reshape(-1)[0])
        off = int(np.asarray(z_raw['offset_frame']).reshape(-1)[0])
        u_path, a_path = sess_tracks[sid]
        ax, sr = sf.read(str(a_path), dtype='float32')
        if ax.ndim > 1:
            ax = ax.mean(1)
        if sr != 24000:
            import torchaudio
            ax = torchaudio.functional.resample(
                torch.from_numpy(ax), sr, 24000).numpy()
        start = off * 1920
        need = T * 2 * 1920
        a_seg = np.pad(ax[start:start + need], (0, max(0, need - len(ax[start:start + need]))))[:need]
        sf.write(out / f'{wid}_ref.wav', np.clip(a_seg, -1, 1), 24000)

        # Ground-truth expected text from trace token ids (for ASR comparison).
        text_ids = [int(x) for x in ti_gt if int(x) >= 0]
        expected = tok.decode(text_ids, skip_special_tokens=True).strip()
        win_rec = {
            'T': T,
            's37_legacy_tick_mismatch': mismatch,
            'expected_text': expected,
            'ref_audio': str(out / f'{wid}_ref.wav'),
            'ref_rms': rms_stats(a_seg),
            'modes': {},
        }
        so = int(args.seed_offset)
        variants = [
            ('gt_s34_broad', h34, ti_gt, st_broad, 2026 + so),
            ('gt_s34_live', h34, ti_gt, st_live, 2026 + so),
            ('gt_s37_live', h37, ti_gt, st_live, 2027 + so),
        ]
        for mode, h, ti, st, seed in variants:
            t0 = time.perf_counter()
            r = render_one(bridge, flow, hift, ptok, pmel, spk,
                           h, ti, st, u_codes, seed=seed)
            wav = r.pop('wav')
            toks = r.pop('tokens')
            wav_path = out / f'{wid}__{mode}.wav'
            sf.write(wav_path, np.clip(wav, -1, 1), 24000)
            acc = float((toks == gt_cv2[:T * TOKS_PER_TICK]).mean()) if len(toks) == len(gt_cv2[:T * TOKS_PER_TICK]) else None
            rec = {
                'wav': str(wav_path),
                'wall_s': round(time.perf_counter() - t0, 2),
                'free_tok_acc_vs_cv2': None if acc is None else round(acc, 4),
                **r,
                **rms_stats(wav),
            }
            win_rec['modes'][mode] = rec
            print(f'{wid:24s} {mode:12s} acc={rec["free_tok_acc_vs_cv2"]} '
                  f'dur={rec["duration_s"]}s ttfa={rec["ttfa_ms_est"]}ms '
                  f'chunk_p50={np.median(r["chunk_ms"]):.0f}ms '
                  f'tail_rms={rec["tail_250ms_rms"]}', flush=True)
        report['windows'][wid] = win_rec
        (out / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print('TALKER_RENDER_DONE', out / 'report.json', flush=True)


if __name__ == '__main__':
    main()
