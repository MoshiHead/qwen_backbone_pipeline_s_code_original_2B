"""Derive an 80 ms-tick window corpus from the repaired 160 ms v3 windows.

Each 160 ms tick contains two exact 80 ms Mimi frames.  The derived corpus
keeps every frame and every per-frame label, but makes one Qwen position per
80 ms frame:

* codes are flattened to 80 ms ticks and duplicated across the two legacy
  subframe slots, so the existing `[T, 2, 8]` fusion/contract code and the
  v4 wait-tick insertion path keep working unchanged;
* `frames_per_tick=1`, `tok_id/tok_commit/tok_state/yield_drop/floor` become
  `[2T, 1]`, so tokens commit on their exact 80 ms frame;
* event ticks are mapped to 80 ms ticks conservatively: word/tool availability
  at the END of its source 160 ms tick (`2*tick + 1`), source utterance
  boundaries at `2*tick`.

The derived corpus is a training input, not a new annotation: no ASR, tool or
turn content is changed.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

FLAT_ONE = {'tok_id', 'tok_pos', 'tok_commit', 'tok_state', 'yield_drop'}
DUP_SLOTS = {'user_codes', 'agent_codes'}
DUP_ACTIVE = {'user_active', 'agent_active', 'floor'}


def _flat_frames(a: np.ndarray) -> np.ndarray:
    """[T, 2, ...] -> [2T, ...] in frame order."""
    a = np.asarray(a)
    if a.ndim < 2 or a.shape[1] != 2:
        raise ValueError(f'expected [T,2,...], got {a.shape}')
    return a.reshape((a.shape[0] * 2,) + a.shape[2:])


def _dup_slots(a: np.ndarray) -> np.ndarray:
    """[2T, ...] -> [2T, 2, ...] by repeating each 80 ms frame twice."""
    a = np.asarray(a)
    return np.repeat(a[:, None, ...], 2, axis=1)


def scale_events(ev: dict) -> dict:
    out = json.loads(json.dumps(ev))
    for a in out.get('asr') or []:
        if a.get('tick') is not None:
            a['tick'] = int(a['tick']) * 2 + 1
        for k in ('source_start_tick', 'source_end_tick'):
            if a.get(k) is not None:
                a[k] = int(a[k]) * 2
    for t in out.get('tools') or []:
        for k in ('dispatch_tick', 'ready_tick'):
            if t.get(k) is not None:
                t[k] = int(t[k]) * 2 + 1
    return out


def convert_one(src: Path, dst: Path) -> dict:
    z = np.load(src)
    if 'ticks' not in z.files or 'frames_per_tick' not in z.files:
        return {'file': src.name, 'skipped': 'not a window (no ticks/frames_per_tick)'}
    T = int(np.asarray(z['ticks']).reshape(-1)[0])
    fpt = int(np.asarray(z['frames_per_tick']).reshape(-1)[0]) if 'frames_per_tick' in z.files else 2
    if fpt != 2:
        return {'file': src.name, 'error': f'frames_per_tick={fpt}, expected 2'}
    out = {}
    for k in z.files:
        a = z[k]
        if k in FLAT_ONE:
            out[k] = _flat_frames(a).reshape(2 * T, 1)
        elif k in DUP_SLOTS:
            flat = _flat_frames(a)              # [2T, 8]
            out[k] = _dup_slots(flat)            # [2T, 2, 8]
        elif k in DUP_ACTIVE:
            flat = _flat_frames(a)              # [2T]
            out[k] = _dup_slots(flat)           # [2T, 2]
        elif a.ndim >= 2 and a.shape[0] == T and a.shape[1] == 2:
            # c0 / residual arrays: keep the legacy subframe shape
            out[k] = _dup_slots(_flat_frames(a))
        elif k == 'floor_tick':
            # Per-frame floor label; the loader only uses floor[:, 1], but keep
            # this sidecar meaningful for 80 ms ticks.
            fl = _flat_frames(z['floor']).reshape(-1)
            out[k] = fl.astype(np.int8)
        else:
            out[k] = a.copy()
    out['ticks'] = np.asarray(2 * T, dtype=z['ticks'].dtype)
    out['frames'] = np.asarray(2 * T, dtype=z['frames'].dtype)
    out['frames_per_tick'] = np.asarray([1], np.int32)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix('.tmp.npz')
    np.savez(tmp, **out)
    os.replace(tmp, dst)
    ev = json.loads(src.with_suffix('.events.json').read_text(encoding='utf-8'))
    dst.with_suffix('.events.json').write_text(json.dumps(scale_events(ev), ensure_ascii=False), encoding='utf-8')
    return {'file': src.name, 'ticks': 2 * T, 'frames': 2 * T}


def audit(src: Path, dst: Path, samples: int = 24) -> dict:
    rng = np.random.default_rng(80)
    files = sorted(p for p in src.glob('*/*/*.npz') if p.with_suffix('.events.json').exists())
    if not files:
        raise RuntimeError('no source windows')
    pick = rng.choice(len(files), size=min(samples, len(files)), replace=False)
    rows = []
    for i in pick:
        sp = files[int(i)]
        rel = sp.relative_to(src)
        dp = dst / rel
        a, b = np.load(sp), np.load(dp)
        Ta = int(np.asarray(a['ticks']).reshape(-1)[0])
        Tb = int(np.asarray(b['ticks']).reshape(-1)[0])
        # source frames vs derived first subslot
        uc = np.asarray(a['user_codes']).reshape(2 * Ta, 8)
        du = np.asarray(b['user_codes'])
        code_ok = bool(np.array_equal(du[:, 0, :], uc) and np.array_equal(du[:, 1, :], uc))
        ua = np.asarray(a['user_active']).reshape(2 * Ta)
        dua = np.asarray(b['user_active'])
        act_ok = bool(np.array_equal(dua[:, 0], ua) and np.array_equal(dua[:, 1], ua))
        fl = np.asarray(a['floor']).reshape(2 * Ta)
        dfl = np.asarray(b['floor'])
        dfl = dfl[:, 1] if dfl.ndim == 2 else dfl.reshape(-1)
        floor_ok = bool(np.array_equal(dfl, fl))
        # token commit order and ids
        def commits(z):
            T = int(np.asarray(z['ticks']).reshape(-1)[0])
            fpt = int(np.asarray(z['frames_per_tick']).reshape(-1)[0])
            tok = z['tok_id'].astype(np.int64).reshape(T, fpt)
            com = z['tok_commit'].astype(np.int64).reshape(T, fpt)
            out = []
            for t in range(T):
                for j in range(fpt):
                    v = int(tok[t, j])
                    if v >= 0 and int(com[t, j]) == t * fpt + j:
                        out.append(v)
            return out
        tok_ok = commits(a) == commits(b)
        rows.append({'file': str(rel), 'ticks': [Ta, Tb], 'codes': code_ok,
                     'activity': act_ok, 'floor': floor_ok, 'tokens': tok_ok})
    return {'samples': len(rows), 'all_ok': all(
        r['codes'] and r['activity'] and r['floor'] and r['tokens'] for r in rows),
        'rows': rows[:12]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default='/workspace/fd_work/duplex_windows_v3')
    ap.add_argument('--dst', default='/workspace/fd_work/duplex_windows_v3_80ms')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--audit-only', action='store_true',
                    help='skip conversion and only audit an existing derived corpus')
    args = ap.parse_args()
    src, dst = Path(args.src), Path(args.dst)
    if args.audit_only:
        aud = audit(src, dst)
        summary = {'src': str(src), 'dst': str(dst), 'audit': aud}
        (dst / 'DERIVED_80MS_AUDIT.json').write_text(json.dumps(summary, indent=1), encoding='utf-8')
        print(json.dumps(aud, indent=1)[:5000], flush=True)
        return
    dst.mkdir(parents=True, exist_ok=True)
    # metadata / manifests / mix
    for p in src.rglob('*'):
        if p.is_file() and p.suffix not in ('.npz', '.json') and 'events' not in p.name:
            rel = p.relative_to(src)
            (dst / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dst / rel)
    for p in src.rglob('manifest.json'):
        rel = p.relative_to(src)
        (dst / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dst / rel)
    mix = src / 'mix.json'
    if mix.exists():
        shutil.copy2(mix, dst / 'mix.json')
    files = sorted(p for p in src.glob('*/*/*.npz') if p.with_suffix('.events.json').exists())
    if args.limit:
        files = files[:args.limit]
    print(f'converting {len(files)} windows -> {dst}', flush=True)
    t0 = time.time()
    errors = []
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(convert_one, p, dst / p.relative_to(src)): p for p in files}
            for n, f in enumerate(as_completed(futs), 1):
                r = f.result()
                if 'error' in r:
                    errors.append(r)
                if n % 1000 == 0:
                    print(f'{n}/{len(files)} elapsed={time.time()-t0:.1f}s errors={len(errors)}', flush=True)
    else:
        for n, p in enumerate(files, 1):
            r = convert_one(p, dst / p.relative_to(src))
            if 'error' in r:
                errors.append(r)
            if n % 500 == 0:
                print(f'{n}/{len(files)} elapsed={time.time()-t0:.1f}s', flush=True)
    aud = audit(src, dst) if not args.limit else {'samples': 0, 'all_ok': None}
    summary = {'src': str(src), 'dst': str(dst), 'windows': len(files), 'errors': errors[:20],
               'error_count': len(errors), 'seconds': round(time.time() - t0, 1),
               'audit': aud}
    (dst / 'DERIVED_80MS_AUDIT.json').write_text(json.dumps(summary, indent=1), encoding='utf-8')
    print(json.dumps({k: v for k, v in summary.items() if k != 'audit'}, indent=1), flush=True)
    print('AUDIT', json.dumps(aud, indent=1)[:3000], flush=True)
    if errors:
        raise SystemExit(f'{len(errors)} conversion errors')


if __name__ == '__main__':
    main()
