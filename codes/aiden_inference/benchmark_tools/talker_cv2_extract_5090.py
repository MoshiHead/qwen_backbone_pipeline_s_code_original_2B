"""Extract 25 Hz CosyVoice2 semantic token targets for Talker v2 traces.

Maps every existing trace `.npz` under `/workspace/fd_work/talker_v2/traces/<split>/`
to its exact 24 kHz `agent_track.wav` slice (`offset_frame * 1920` samples, 12.5 Hz ->
25 Hz = exact 4 tokens per 160 ms thinker tick, 2 tokens per 80 ms frame), extracts
`speech_tokenizer_v2.onnx` tokens (V=6561) on GPU, and writes compact
`cv2_tok` (`[4 * ticks] int16`) arrays to `/workspace/fd_work/talker_v2/cv2_toks/<split>/`.

No Qwen3.5-4B forward pass is needed — reuses the existing `s33_polish` traces as-is!

    python talker_cv2_extract_5090.py --splits train val test
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime
import soundfile as sf
import torch
import torchaudio
import whisper

CV_DIR = Path('/workspace/cosyvoice2')
SAMPLES_PER_FRAME_24K = 1920   # 80 ms @ 24 kHz
TOKS_PER_FRAME = 2             # 25 Hz / 12.5 Hz = 2 exact
TOKS_PER_TICK = 4              # 160 ms * 25 Hz = 4 exact


def build_session_wav_map() -> dict[str, Path]:
    """Map session_id -> agent_track.wav path across constructed + sampled corpora."""
    mp: dict[str, Path] = {}
    for man_path in (
        Path('/workspace/fd_work/duplex_rendered/extend/manifest.jsonl'),
        Path('/workspace/fd_work/duplex_rendered/full/manifest.jsonl'),
    ):
        if not man_path.exists():
            continue
        with man_path.open() as f:
            for line in f:
                r = json.loads(line)
                sid = str(r['id'])
                p = Path(r['agent'])
                if p.exists():
                    mp[sid] = p
    # Sampled corpora (old5k + new5k)
    sroot = Path('/workspace/chroma_duplex_demo/datasets/duplex_5k_extracted')
    for sub in ('old5k', 'new5k'):
        d = sroot / sub
        if not d.exists():
            continue
        for p in d.iterdir():
            if not p.is_dir():
                continue
            aw = p / 'agent_track.wav'
            if aw.exists():
                mp[p.name] = aw
    return mp


def build_window_meta_map(win_root: Path, split: str) -> dict[str, tuple[str, int, int]]:
    """Map window filename stem (e.g. `chains-004ce136_w0`) -> (session_id, offset_frame, ticks)."""
    out: dict[str, tuple[str, int, int]] = {}
    for coh in ('constructed', 'sampled'):
        mp = win_root / coh / split / 'manifest.json'
        if not mp.exists():
            continue
        rows = json.loads(mp.read_text())
        if isinstance(rows, dict):
            rows = rows.get('windows', [])
        for r in rows:
            sid = str(r['id'])
            wi = int(r['window'])
            key = f'{sid}_w{wi}'
            out[key] = (sid, int(r['offset_frame']), int(r['ticks']))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--traces', default='/workspace/fd_work/talker_v2/traces')
    ap.add_argument('--windows', default='/workspace/fd_work/duplex_windows_v2')
    ap.add_argument('--out', default='/workspace/fd_work/talker_v2/cv2_toks')
    ap.add_argument('--splits', nargs='+', default=['train', 'val', 'test'])
    ap.add_argument('--all-windows', action='store_true',
                    help='scan ALL windows in --windows (sampled+constructed), not just --traces')
    ap.add_argument('--max-per-split', type=int, default=0)
    args = ap.parse_args()

    t0 = time.time()
    sess_wav = build_session_wav_map()
    print(f'Indexed {len(sess_wav)} session agent_track.wav files ({time.time()-t0:.1f}s)', flush=True)

    opt = onnxruntime.SessionOptions()
    opt.intra_op_num_threads = 4
    tok_sess = onnxruntime.InferenceSession(
        str(CV_DIR / 'speech_tokenizer_v2.onnx'),
        sess_options=opt,
        providers=['CUDAExecutionProvider', 'CPUExecutionProvider'],
    )
    in0_name = tok_sess.get_inputs()[0].name
    in1_name = tok_sess.get_inputs()[1].name
    resamp = torchaudio.transforms.Resample(24000, 16000)

    tr_root = Path(args.traces)
    win_root = Path(args.windows)
    out_root = Path(args.out)

    # Small LRU cache of open SoundFile handles so multi-window sessions read once
    wav_cache: dict[str, tuple[np.ndarray, int]] = {}
    CACHE_MAX = 8

    def read_slice_24k(sid: str, off_f: int, ticks: int) -> np.ndarray | None:
        wp = sess_wav.get(sid)
        if wp is None:
            return None
        key = str(wp)
        if key not in wav_cache:
            if len(wav_cache) >= CACHE_MAX:
                wav_cache.pop(next(iter(wav_cache)))
            x, sr = sf.read(key, dtype='float32')
            if x.ndim > 1:
                x = x.mean(axis=1)
            wav_cache[key] = (x, sr)
        x, sr = wav_cache[key]
        if sr != 24000:
            x = torchaudio.functional.resample(torch.from_numpy(x), sr, 24000).numpy()
            sr = 24000
        start = off_f * SAMPLES_PER_FRAME_24K
        need = ticks * 2 * SAMPLES_PER_FRAME_24K
        seg = x[start:start + need]
        if len(seg) < need:
            seg = np.pad(seg, (0, need - len(seg)))
        return seg

    for split in args.splits:
        dst_dir = out_root / split
        dst_dir.mkdir(parents=True, exist_ok=True)
        wmeta = build_window_meta_map(win_root, split)
        if args.all_windows:
            paths = []
            for coh in ('constructed', 'sampled'):
                d = win_root / coh / split
                if d.exists():
                    paths.extend(p for p in sorted(d.glob('*.npz')) if p.name != 'residual_basis.npz')
        else:
            src_dir = tr_root / split
            if not src_dir.exists():
                continue
            paths = sorted(src_dir.glob('*.npz'))
        if args.max_per_split > 0:
            paths = paths[:args.max_per_split]

        # Group by session_id for cache locality
        items = []
        missing_meta = 0
        for p in paths:
            out_f = dst_dir / p.name
            if out_f.exists():
                continue
            wm = wmeta.get(p.stem)
            if wm is None:
                missing_meta += 1
                continue
            items.append((wm[0], wm[1], wm[2], p, out_f))
        items.sort(key=lambda z: (z[0], z[1]))
        print(f'[{split}] total={len(paths)} todo={len(items)} missing_meta={missing_meta}', flush=True)

        done = 0
        miss_wav = 0
        st0 = time.time()
        for sid, off_f, ticks, src_p, out_f in items:
            if ticks * 0.16 > 29.8:
                # Whisper mel max 30 s; our windows are <= 20 s
                miss_wav += 1
                continue
            seg24 = read_slice_24k(sid, off_f, ticks)
            if seg24 is None:
                miss_wav += 1
                continue
            w16 = resamp(torch.from_numpy(seg24).unsqueeze(0))
            feat = whisper.log_mel_spectrogram(w16, n_mels=128)
            raw_toks = tok_sess.run(
                None,
                {
                    in0_name: feat.detach().cpu().numpy(),
                    in1_name: np.array([feat.shape[2]], dtype=np.int32),
                },
            )[0].flatten().astype(np.int16)
            target_len = ticks * TOKS_PER_TICK
            if len(raw_toks) < target_len:
                pad_v = int(raw_toks[-1]) if len(raw_toks) > 0 else 0
                raw_toks = np.pad(raw_toks, (0, target_len - len(raw_toks)), constant_values=pad_v)
            else:
                raw_toks = raw_toks[:target_len]
            # Validate range [0, 6560]
            raw_toks = np.clip(raw_toks, 0, 6560)
            np.savez_compressed(out_f, cv2_tok=raw_toks, ticks=np.int32(ticks), id=str(sid))
            done += 1
            if done % 500 == 0:
                rate = done / max(1e-3, time.time() - st0)
                print(f'  [{split}] {done}/{len(items)} ({rate:.1f} win/s, miss_wav={miss_wav})', flush=True)
        print(f'CV2_EXTRACT_SPLIT {split} done={done} miss_wav={miss_wav} sec={time.time()-st0:.1f}', flush=True)

    print(f'CV2_EXTRACT_DONE total_sec={time.time()-t0:.1f}', flush=True)


if __name__ == '__main__':
    main()
