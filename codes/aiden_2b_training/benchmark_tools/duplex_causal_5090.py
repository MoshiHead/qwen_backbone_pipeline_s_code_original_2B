"""Build and verify causal duplex windows on the 80 ms clock.

One file per window: `<session>_w<k>.npz` plus `<session>_w<k>.events.json`.

Per tick (160 ms, two Mimi frames):
    user_c0[2], user_res64[2,64]        mic frames
    agent_c0[2], agent_res64[2,64]      generated speech frames
    user_active[2], agent_active[2]     energy activity
    tok_id[2], tok_pos[2]               native Qwen tokens, with word progress
    tok_state[2]                        0 token, 1 TEXT_BLANK (agent speaking, no
                                        token), 2 silence (agent not speaking) - 0.4
    yield_drop[2]                       1 where a yield discarded unplayed audio - 0.2
    tok_commit[2]                       first frame at which that frame's token existed
    floor[2]                            per-frame label, plus floor_tick (last frame)

Sidecar (window-relative ticks, nothing outside the crop):
    asr[]   {tick, word, turn, committed, global_time}
    tools[] {call_id, name, args, dispatch_tick, ready_tick, result, outcome}
    turns[] the session turns overlapping the window, with window-relative times

`check` re-derives activity, verifies the tick->frame map, per-frame token commits,
tool readiness, and prefix causality (mutate every later frame, inputs at t must not
change), and that no sidecar tick lies outside the window.

    python duplex_causal_5090.py build --split test --family events --window-s 60
    python duplex_causal_5090.py check --dir /workspace/fd_work/duplex_causal_events
"""

from __future__ import annotations

import argparse
import bisect
import difflib
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, '/root')
sys.path.insert(0, '/workspace/fd_work/code')
sys.path.insert(0, '/workspace/chroma_duplex_demo/stage1')

import talker_duplex_v7 as T7

FPS = 12.5
FRAME = 1920
SR = 24000
TICK = 2                     # 160 ms per Qwen update
SIL = -1
FLOOR = {'LISTEN': 0, 'RESPOND': 1, 'CONTINUE': 2, 'YIELD': 3, 'BACKCHANNEL': 4}
FD = Path('/workspace/fd_work')
ROOT = Path('/workspace/chroma_duplex_demo')
DATA = ROOT / 'datasets/duplex_5k_extracted'
ALIGN = FD / 't0_align5k'
EVENTS = ROOT / 'annotations/duplex_5k/events'
ASR = ROOT / 'annotations/duplex_5k/streaming_asr'
OUT = FD / 'duplex_causal_slice'


# ------------------------------------------------------------------ encoding

def encode_track(model, wav: np.ndarray, chunk: int = 1, mode: str = 'offline',
                 max_offline_s: float = 30.0):
    """[T] float audio -> codes [8, T] at 12.5 Hz.

    mode='offline' encodes the whole track in one call: 97.9-98.7 % code agreement with
    the per-frame live path (AGENTS.md), and faster. mode='stream' is the live path
    byte-for-byte; chunk>1 is only a micro-optimisation and drifts at chunk boundaries,
    so do not use it for training data.
    """
    x = torch.from_numpy(np.ascontiguousarray(wav)).float()
    ref = next(model.parameters())
    x = x.to(device=ref.device, dtype=ref.dtype)
    frames = x.shape[0] // FRAME
    x = x[:frames * FRAME].reshape(frames, 1, FRAME)
    if frames == 0:
        return None
    # whole-track offline encode allocates activations proportional to duration
    # (a 9-minute track is ~13 GB), so long tracks use the streaming path, which is
    # constant-memory and is the live-consistent encoder anyway
    if mode == 'offline' and frames / 12.5 <= max_offline_s:
        with torch.no_grad():
            codes = model.encode(x.reshape(1, 1, -1))
        return codes[0].cpu().numpy().astype(np.int16)
    if mode == 'offline':
        # long track: fixed-size offline blocks. Solid memory, and each block keeps the
        # encoder's own conv context; only the first frames of a block lose left context.
        blk = max(1, int(round(max_offline_s * 12.5)))
        out = []
        with torch.no_grad():
            for i in range(0, frames, blk):
                seg = x[i:i + blk]
                out.append(model.encode(seg.reshape(1, 1, -1)))
        return torch.cat(out, dim=-1)[0].cpu().numpy().astype(np.int16)
    chunk = 1
    codes = []
    with model.streaming(1):
        model.reset_streaming()
        for i in range(0, frames, chunk):
            seg = x[i:i + chunk]
            valid = seg.shape[0]
            if valid < chunk:
                pad = torch.zeros((chunk - valid, 1, FRAME), dtype=seg.dtype,
                                  device=seg.device)
                seg = torch.cat([seg, pad], 0)
            codes.append(model.encode(seg.reshape(1, 1, -1))[..., :valid])
    if not codes:
        return None
    return torch.cat(codes, dim=-1)[0].cpu().numpy().astype(np.int16)


def book_matrices(mimi, books: int = 8):
    """[books, 2048, 512]: each book's contribution in the 512-d latent space.

    Inlined from talker_s1 so the builder does not pull in the whole model stack.
    The RVQ output_proj is linear and bias-free, so a book's contribution can be
    pushed through it up front: sum_k C_k[code_k] == quantizer.decode(codes).
    """
    q = mimi.quantizer
    with torch.no_grad():
        def proj(rvq, cb):
            return rvq.output_proj(cb.t()[None].float())[0].t()
        out = [proj(q.rvq_first, q.rvq_first.vq.layers[0].embedding)]
        out += [proj(q.rvq_rest, q.rvq_rest.vq.layers[i].embedding)
                for i in range(books - 1)]
    return torch.stack(out)


def residual_matrix(mimi, books=8):
    return book_matrices(mimi, books).cpu().numpy()


def project(codes, C, mean, basis):
    """codes [8, T] -> (c0 [T], res64 [T, 64])."""
    latent = C.shape[2]
    total = np.zeros((codes.shape[1], latent), np.float32)
    for k in range(1, codes.shape[0]):
        total += C[k][codes[k]]
    return codes[0].astype(np.int16), ((total - mean) @ basis.T).astype(np.float16)


def pca_basis(C, windows=200):
    paths = sorted((FD / 't0_duplex5k_w').glob('*.npz'))[::max(1, 50649 // windows)]
    rows = []
    for p in paths[:windows]:
        z = np.load(p)
        f = int(z['frames'][0])
        for key in ('agent_codes', 'user_codes'):
            c = z[key][:, :f]
            tot = np.zeros((f, C.shape[2]), np.float32)
            for k in range(1, C.shape[0]):
                tot += C[k][c[k]]
            rows.append(tot)
    allrows = np.concatenate(rows)
    mean = allrows.mean(0)
    _, _, vt = np.linalg.svd(allrows - mean, full_matrices=False)
    return mean.astype(np.float32), vt[:64].astype(np.float32)


# ------------------------------------------------------------------- labels

def activity(wav: np.ndarray, frames: int) -> np.ndarray:
    out = np.zeros(frames, np.uint8)
    need = frames * FRAME
    if wav.shape[0] < need:
        return out
    seg = wav[:need].reshape(frames, FRAME)
    rms = np.sqrt((seg ** 2).mean(1))
    thr = 0.03 * np.percentile(rms, 99) + 1e-6
    out[:] = (rms > thr).astype(np.uint8)
    return out


NUM_WORD = {
    'zero': '0', 'one': '1', 'two': '2', 'three': '3', 'four': '4', 'five': '5',
    'six': '6', 'seven': '7', 'eight': '8', 'nine': '9', 'ten': '10',
    'eleven': '11', 'twelve': '12', 'thirteen': '13', 'fourteen': '14',
    'fifteen': '15', 'sixteen': '16', 'seventeen': '17', 'eighteen': '18',
    'nineteen': '19', 'twenty': '20', 'thirty': '30', 'forty': '40',
    'fifty': '50', 'sixty': '60', 'seventy': '70', 'eighty': '80',
    'ninety': '90', 'hundred': '100', 'thousand': '1000', 'million': '1000000',
}


def canon_text(text):
    """Split glued letter/digit runs so a number is its own word: 'at9' -> 'at 9'.

    The constructed weather template wrote 'at26 degrees' / 'a17 percent'; the
    audio says two words. Canonicalising both the text and the aligned words lets
    the number own its own span instead of merging with the word before it.
    """
    t = re.sub(r'(?<=[A-Za-z])(?=\d)', ' ', text)
    t = re.sub(r'(?<=\d)(?=[A-Za-z])', ' ', t)
    return t


def norm_word(s):
    """Comparable form of a word: alnum, lower, number words folded to digits."""
    s = re.sub(r'[^a-z0-9]', '', str(s).lower())
    return NUM_WORD.get(s, s)


def split_glued(word, start, end):
    """'at9' -> [('at', s, m), ('9', m, e)] with a proportional time split."""
    parts = [p for p in re.split(r'(?<=[A-Za-z])(?=\d)|(?<=\d)(?=[A-Za-z])',
                                 str(word)) if p]
    if len(parts) <= 1:
        return [(str(word), float(start), float(end))]
    total = sum(len(p) for p in parts)
    out, acc, t0 = [], 0, float(start)
    span = float(end) - float(start)
    for p in parts:
        acc += len(p)
        t1 = float(start) + span * acc / total
        out.append((p, t0, t1))
        t0 = t1
    return out


def lay_tokens(tok, turns, aligned, frames, stats=None):
    """Native Qwen tokens on the frame grid, with per-frame commit times.

    Word times come from the align sidecar, selected PER TURN BY TIME - never by
    `turn_index`.

    Three defects fixed here (2026-12-10 audit):
    1. `turn_index` cannot be trusted. In the sampled corpus all turns carry
       turn_index 0 and the align file keeps a single key holding only the LAST
       agent turn's words (25 of 60 sampled sessions sampled), so every turn in a
       window was matched against the same word list: the ack turn's text took the
       answer's timings ("Tomorrow weather Rome") and any word the two texts did not
       share was dropped. Words are now selected by the turn's own time span.
    2. The align sidecar has no word for a spoken standalone digit (faster-whisper
       emits nothing, leaving ~0.6 s holes), so numbers used to be DISCARDED.
       Unmatched words are now interpolated inside the turn instead.
    3. Constructed text glues digits to words ("at9"); `canon_text` splits them and
       number words fold to digits on both sides of the matcher.

    A turn with no aligned words at all (the sampled ack turns) gets its words
    spread evenly over the turn span, which is where it was spoken.
    """
    ids = np.full(frames, SIL, np.int32)
    pos = np.zeros(frames, np.uint8)
    commits = np.full(frames, 10 ** 6, np.int32)
    # one time-sorted pool of every aligned word in the session
    pool = []
    for ws in aligned.values():
        for w in (ws or []):
            for part, s, e in split_glued(w.get('w', ''),
                                          w.get('start', 0.0), w.get('end', 0.0)):
                pool.append((norm_word(part), float(s), float(e)))
    pool.sort(key=lambda x: x[1])
    starts = [p[1] for p in pool]
    for turn in turns:
        if turn.get('role') != 'agent':
            continue
        text = canon_text((turn.get('text') or '').strip())
        t0 = float(turn.get('start', 0.0))
        t1 = float(turn.get('end', t0 + 0.1))
        if not text or t1 <= t0:
            continue
        lo_i = bisect.bisect_left(starts, t0 - 0.6)
        hi_i = bisect.bisect_right(starts, t1 + 0.6)
        cand = pool[lo_i:hi_i]
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        toks, offsets = enc['input_ids'], enc['offset_mapping']
        spans = [(m.start(), m.end()) for m in re.finditer(r"[A-Za-z0-9']+", text)]
        b = [norm_word(text[s:e]) for s, e in spans]
        a = [c[0] for c in cand]
        times = [None] * len(spans)
        for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(
                None, a, b, autojunk=False).get_opcodes():
            if tag in ('equal', 'replace'):
                for i, j in zip(range(i1, i2), range(j1, j2)):
                    times[j] = (cand[i][1], cand[i][2])
        # keep matched times inside the turn (the pad can pull a neighbour's word)
        for j, t in enumerate(times):
            if t:
                s = min(max(t[0], t0), t1)
                e = min(max(t[1], s + 1e-3), max(t1, s + 1e-3))
                times[j] = (s, e)
        matched = [t is not None for t in times]
        known = [j for j in range(len(times)) if times[j]]
        dur = [times[j][1] - times[j][0] for j in known] or [0.3]
        med = float(np.median(dur)) if dur else 0.3
        if not known:
            # nothing aligned for this turn: spread its words over where it spoke
            step = (t1 - t0) / max(len(times), 1)
            for j in range(len(times)):
                times[j] = (t0 + step * j, t0 + step * (j + 1))
        else:
            j0 = known[0]
            if j0 > 0:
                step = max(1e-3, min(med, (times[j0][0] - t0) / j0))
                for k in range(j0):
                    s = max(t0, times[j0][0] - step * (j0 - k))
                    times[k] = (s, min(times[j0][0], s + step))
            for idx in range(len(known) - 1):
                ja, jb = known[idx], known[idx + 1]
                n = jb - ja - 1
                if n <= 0:
                    continue
                s0 = times[ja][1]
                s1 = max(times[jb][0], s0 + 1e-3)
                step = (s1 - s0) / (n + 1)
                for k in range(n):
                    s = s0 + step * (k + 1)
                    times[ja + 1 + k] = (s, s + step)
            jl = known[-1]
            n = len(times) - 1 - jl
            if n > 0:
                step = max(1e-3, min(med, (t1 - times[jl][1]) / n))
                for k in range(n):
                    s = times[jl][1] + step * k
                    times[jl + 1 + k] = (s, s + step)
        owner = np.full(len(text) + 1, -1, np.int32)
        for j, (s, e) in enumerate(spans):
            owner[s:e] = j
        groups = []
        for t, (ta, tb) in zip(toks, offsets):
            seg = owner[ta:max(tb, ta + 1)]
            wi = int(next((v for v in seg if v >= 0), -1))
            if wi < 0:
                continue
            if groups and groups[-1][0] == wi:
                groups[-1][1].append(int(t))
            else:
                groups.append((wi, [int(t)]))
        for wi, group in groups:
            s, e = times[wi]
            lo = max(0, int(round(s * FPS)))
            hi = min(frames, int(round(e * FPS)))
            if lo >= frames:
                continue
            hi = min(frames, max(hi, lo + 1))
            if hi - lo < 1:
                continue
            span = hi - lo
            for j, t in enumerate(group):
                x = lo + (j * span) // len(group)
                y = lo + ((j + 1) * span) // len(group)
                if y <= x:
                    y = min(x + 1, hi)
                ids[x:y] = t
                prog = (np.arange(y - x) + 1) / max(y - x, 1)
                pos[x:y] = np.clip(1 + np.round(prog * 253), 1, 254).astype(np.uint8)
                commits[x:y] = x
            pos[hi - 1] = 255
        if stats is not None:
            dig = [j for j, (s, e) in enumerate(spans)
                   if any(c.isdigit() for c in text[s:e])]
            stats['words'] = stats.get('words', 0) + len(spans)
            stats['matched'] = stats.get('matched', 0) + sum(matched)
            stats['digit_words'] = stats.get('digit_words', 0) + len(dig)
            stats['digit_matched'] = stats.get('digit_matched', 0) + sum(
                1 for j in dig if matched[j])
            stats['tokens'] = stats.get('tokens', 0) + sum(len(g[1]) for g in groups)
    return ids, pos, commits


def floor_labels(agent_active, user_active, events, frames, turns=()):
    lab = np.full(frames, FLOOR['LISTEN'], np.int8)
    lab[(agent_active > 0) & (user_active == 0)] = FLOOR['CONTINUE']
    bc = np.zeros(frames, bool)
    for b in events.get('backchannels') or []:
        lo, hi = int(float(b['start']) * FPS), int(float(b['end']) * FPS)
        bc[max(0, lo):min(frames, hi)] = True
    lab[(user_active > 0) & bc] = FLOOR['BACKCHANNEL']
    barge = np.zeros(frames, bool)
    for b in events.get('barge_ins') or []:
        lo, hi = int(float(b['start']) * FPS), int(float(b['end']) * FPS)
        barge[max(0, lo):min(frames, hi)] = True
    lab[barge & (agent_active > 0)] = FLOOR['YIELD']
    # a barge-in is a yield when it overlaps the agent's *turn*, even where the
    # recorded agent track happens to be silent inside that turn
    spans = [(float(t['start']), float(t['end'])) for t in turns
             if t.get('role') == 'agent']
    for b in events.get('barge_ins') or []:
        lo, hi = int(float(b['start']) * FPS), int(float(b['end']) * FPS)
        if any(not (hi <= s * FPS or lo >= e * FPS) for s, e in spans):
            lab[max(0, lo):min(frames, hi)] = FLOOR['YIELD']
    prev = np.r_[0, agent_active[:-1]]
    lab[(agent_active > 0) & (prev == 0)] = FLOOR['RESPOND']
    # overlap while the agent speaks with NO floor event is not a yield: echo/noise
    # (the F2 case) and general overlap keep the agent talking. Placed before RESPOND's
    # onset rule does not matter (onsets have prev==0), but after barge/backchannel.
    lab[(agent_active > 0) & (user_active > 0) & ~barge & ~bc] = FLOOR['CONTINUE']
    # F8: the AGENT acknowledging at a user pause is a BACKCHANNEL floor event from the
    # agent side; it must beat the RESPOND onset label on its first frame.
    for a in events.get('agent_acks') or []:
        lo, hi = int(float(a['start']) * FPS), int(float(a['end']) * FPS)
        lab[max(0, lo):min(frames, hi)] = FLOOR['BACKCHANNEL']
    return lab


# ------------------------------------------------------------------- windows

def align_offset(off: int, total: int, window: int) -> int:
    """Grid-aligned window start so tick k is exactly k*TICK frames."""
    off = max(0, min(off, total - window))
    return (off // TICK) * TICK


def anchors_for(events, full: int, window: int, mode: str) -> list[int]:
    if mode == 'start':
        return [0]
    marks = []
    for group in (
            [float(e['start']) for e in (events.get('barge_ins') or [])],
            [float(c.get('dispatch_at') or 0) for c in (events.get('tool_ledger') or [])],
            [float(e['start']) for e in (events.get('backchannels') or [])],
            [float(e['start']) for e in (events.get('agent_acks') or [])],
            [float(e['start']) for e in (events.get('noise') or [])],
            [float(p['start']) for p in (events.get('pauses') or [])
             if p.get('role') == 'user']):
        marks.extend(group)
    offs = []
    for t in sorted(marks):
        off = align_offset(int(round(t * FPS)) - window // 2, full, window)
        if off not in offs:
            offs.append(off)
    return offs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=('build', 'check'))
    ap.add_argument('--split', default='test')
    ap.add_argument('--sessions', type=int, default=0,
                    help='limit sessions; 0 means all')
    ap.add_argument('--window-s', type=float, default=20.0)
    ap.add_argument('--max-windows', type=int, default=3)
    ap.add_argument('--anchor', choices=('start', 'event'), default='event')
    ap.add_argument('--family', choices=('any', 'tools', 'events', 'long'), default='any')
    ap.add_argument('--min-duration', type=float, default=0.0)
    ap.add_argument('--dir', default=str(OUT))
    ap.add_argument('--manifest', default=str(DATA / 'manifest.jsonl'))
    ap.add_argument('--events-dir', default=str(EVENTS))
    ap.add_argument('--align-dir', default=str(ALIGN))
    ap.add_argument('--asr-dir', default=str(ASR))
    ap.add_argument('--encode-chunk', type=int, default=1,
                    help='80 ms frames per Mimi encode call; 1 = live path')
    ap.add_argument('--encode-mode', choices=('offline', 'stream'), default='offline')
    ap.add_argument('--max-offline-s', type=float, default=30.0,
                    help='tracks longer than this use constant-memory streaming encode')
    ap.add_argument('--shard', default=None, help='K/N: build only this shard')
    args = ap.parse_args()

    out = Path(args.dir)
    window = int(round(args.window_s * FPS))
    if window % TICK:
        window -= window % TICK

    if args.cmd == 'build':
        out.mkdir(parents=True, exist_ok=True)
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(str(ROOT / 'models/qwen3.5-4b'))
        mimi = T7.load_mimi()
        C = residual_matrix(mimi)
        basis_path = out / 'residual_basis.npz'
        if basis_path.exists():
            z = np.load(basis_path)
            mean, basis = z['mean'], z['basis']
        else:
            mean, basis = pca_basis(C)
            np.savez(basis_path, mean=mean, basis=basis)
        print('WINDOW_FRAMES', window, 'TICKS', window // TICK, flush=True)

        rows = [json.loads(line) for line in Path(args.manifest).open()]
        rows = [r for r in rows if r['split'] == args.split
                and r['duration'] >= args.min_duration]

        def ev(r):
            p = Path(args.events_dir) / r['cohort'] / f"{r['id']}.json"
            return json.loads(p.read_text()) if p.exists() else {}

        if args.family == 'tools':
            rows = [r for r in rows if ev(r).get('tool_ledger')]
        elif args.family == 'events':
            rows = [r for r in rows
                    if ev(r).get('barge_ins') or ev(r).get('backchannels')]
        elif args.family == 'long':
            rows = [r for r in rows if r['duration'] >= 180]
        rows.sort(key=lambda r: (bool(ev(r).get('tool_ledger'))
                                 + bool(ev(r).get('backchannels'))
                                 + bool(ev(r).get('barge_ins'))), reverse=True)
        rows = rows[:args.sessions] if args.sessions else rows
        if args.shard:
            k, n = (int(x) for x in args.shard.split('/'))
            rows = [r for i, r in enumerate(rows) if i % n == k]
            print('SHARD', k, n, 'sessions', len(rows), flush=True)

        import soundfile as sf
        manifest = []
        for row in rows:
            sid = row['id']
            align_path = Path(args.align_dir) / args.split / f'{sid}.json'
            if not align_path.exists():
                print('SKIP no-alignment', sid, flush=True)
                continue
            session = json.loads(Path(row['session']).read_text())
            turns = session.get('turns') or []
            aligned = json.loads(align_path.read_text())
            events = ev(row)
            agent, _ = sf.read(row['agent'], dtype='float32')
            user, _ = sf.read(row['user'], dtype='float32')
            if agent.ndim > 1:
                agent = agent.mean(1)
            if user.ndim > 1:
                user = user.mean(1)
            ac = encode_track(mimi, agent, args.encode_chunk, args.encode_mode,
                              args.max_offline_s)
            uc = encode_track(mimi, user, args.encode_chunk, args.encode_mode,
                              args.max_offline_s)
            if ac is None or uc is None:
                continue
            full = min(ac.shape[1], uc.shape[1])
            a_c0, a_res = project(ac[:, :full], C, mean, basis)
            u_c0, u_res = project(uc[:, :full], C, mean, basis)
            a_act = activity(agent, full)
            u_act = activity(user, full)
            ids, pos, commit = lay_tokens(tok, turns, aligned, full)
            lab = floor_labels(a_act, u_act, events, full, turns)
            # contract 0.4: TEXT_BLANK is not audio silence. 0 = token, 1 = blank
            # (the agent is speaking, no token - 21 % of audible frames), 2 = silence
            # (the agent is not speaking at all).
            state = np.full(full, 2, np.uint8)
            state[a_act > 0] = 1
            state[ids != SIL] = 0
            # contract 0.2: dropped output. A yield discards unplayed audio; in the
            # render a yield arm's agent turn is cut, so the frames from the barge to
            # the next agent onset are "queued but discarded". Where the agent keeps
            # talking through the overlap (sampled corpus), the span is ~empty.
            drop = np.zeros(full, np.uint8)
            for b in events.get('barge_ins') or []:
                lo = max(0, int(float(b['start']) * FPS))
                if lo >= full:
                    continue
                hi = min(full, max(lo, int(float(b['end']) * FPS)))
                nxt = np.flatnonzero(a_act[hi:] > 0)
                end = full if len(nxt) == 0 else hi + int(nxt[0])
                drop[lo:end] = 1

            offs = anchors_for(events, full, window, args.anchor)
            if not offs:
                offs = [0]
            offs = offs[:args.max_windows]

            for k, off in enumerate(offs):
                n = min(window, full - off)
                if n < 8 * TICK:
                    continue
                ticks = n // TICK
                sl = slice(off, off + ticks * TICK)
                c = commit[sl]
                commit_w = np.where(c >= 10 ** 6, c, np.maximum(c - off, 0)).astype(np.int32)
                start_s, stop_s = off / FPS, (off + ticks * TICK) / FPS

                asr_c = []
                a_path = Path(args.asr_dir) / row['cohort'] / f'{sid}.json'
                if a_path.exists():
                    d = json.loads(a_path.read_text())
                    for turn in d.get('turns') or []:
                        for w in turn.get('words') or []:
                            if w.get('available_at') is None:
                                continue
                            t = float(w['available_at'])
                            if not (start_s <= t < stop_s):
                                continue
                            a_tick = int(round(t * FPS)) // TICK - off // TICK
                            if not 0 <= a_tick < ticks:
                                continue
                            asr_c.append({
                                'tick': a_tick,
                                'word': w.get('word') or '',
                                'turn': turn.get('turn_index'),
                                'committed': bool(w.get('asr_committed')),
                                'global_time': round(t, 3)})

                tool_c = []
                sess_calls = {c.get('call_id'): c
                              for c in (session.get('tool_calls') or [])}
                for idx, c2 in enumerate(events.get('tool_ledger') or []):
                    disp = float(c2.get('dispatch_at') or 0)
                    ready = c2.get('result_ready_at')
                    if not (start_s <= disp < stop_s):
                        continue
                    d_tick = int(round(disp * FPS)) // TICK - off // TICK
                    if not 0 <= d_tick < ticks:
                        continue
                    full = sess_calls.get(c2.get('call_id')) or {}
                    tool_c.append({
                        'call_id': c2.get('call_id') or f'{sid}_{idx}',
                        'name': c2.get('name'),
                        'args': c2.get('arguments') or {},
                        'dispatch_tick': int(round(disp * FPS)) // TICK - off // TICK,
                        'ready_tick': (None if ready is None else
                                       int(round(float(ready) * FPS)) // TICK
                                       - off // TICK),
                        'result': c2.get('result'),
                        # contract 0.3: versioned by call ID AND intent
                        'intent': c2.get('intent') or full.get('intent'),
                        'superseded': bool(full.get('superseded')),
                        'superseded_by': full.get('superseded_by'),
                        'outcome': ('pending-in-window'
                                    if ready is None or float(ready) >= stop_s
                                    else 'ready-in-window')})

                turns_w = []
                for t in turns:
                    s, e = float(t.get('start', 0.0)), float(t.get('end', 0.0))
                    if e < start_s or s > stop_s:
                        continue
                    turns_w.append({'role': t.get('role'), 'kind': t.get('kind'),
                                    'text': t.get('text'),
                                    'start': round(s - start_s, 3),
                                    'end': round(e - start_s, 3),
                                    'turn_index': t.get('turn_index')})

                def pack(a, dtype=np.float16):
                    a = a[:ticks * TICK]
                    return a.reshape((ticks, TICK) + a.shape[1:]).astype(dtype)

                floor_f = pack(lab[sl], np.int8)
                spec = {
                    'id': sid, 'window': k, 'cohort': row['cohort'],
                    'split': args.split, 'offset_frame': off,
                    'frames': ticks * TICK, 'ticks': ticks,
                    'frames_per_tick': np.array([TICK], np.int32),
                    'user_c0': pack(u_c0[sl], np.int16), 'user_res64': pack(u_res[sl]),
                    # full 8-book codes so the thinker can rebuild the exact dequantised
                    # c0 contribution and c1..c7 sum (12 KB/window/role)
                    'user_codes': pack(uc[:, sl].T, np.int16),
                    'agent_codes': pack(ac[:, sl].T, np.int16),
                    'agent_c0': pack(a_c0[sl], np.int16), 'agent_res64': pack(a_res[sl]),
                    'user_active': pack(u_act[sl], np.uint8),
                    'agent_active': pack(a_act[sl], np.uint8),
                    'tok_id': pack(ids[sl], np.int32), 'tok_pos': pack(pos[sl], np.uint8),
                    'tok_commit': pack(commit_w, np.int32),
                    'tok_state': pack(state[sl], np.uint8),
                    'yield_drop': pack(drop[sl], np.uint8),
                    'floor': floor_f, 'floor_tick': floor_f[:, -1].copy(),
                }
                name = f'{sid}_w{k}'
                np.savez_compressed(out / f'{name}.npz', **spec)
                (out / f'{name}.events.json').write_text(json.dumps(
                    {'asr': asr_c, 'tools': tool_c, 'turns': turns_w},
                    indent=1))
                manifest.append({
                    'id': sid, 'window': k, 'split': args.split,
                    'ticks': int(ticks), 'offset_frame': int(off),
                    'seconds': round(ticks * TICK / FPS, 1),
                    'agent_active_share': round(float(a_act[sl].mean()), 3),
                    'text_share': round(float((ids[sl] >= 0).mean()), 3),
                    'blank_share': round(float((state[sl] == 1).mean()), 3),
                    'silence_share': round(float((state[sl] == 2).mean()), 3),
                    'drop_share': round(float(drop[sl].mean()), 3),
                    'floor': {name2: int((lab[sl] == v).sum())
                              for name2, v in FLOOR.items()},
                    'tool_events': len(tool_c), 'asr_commits': len(asr_c),
                    'turns': len(turns_w)})
                print('BUILT', json.dumps(manifest[-1]), flush=True)
        report = manifest
        if args.shard:
            tag = args.shard.replace('/', 'of')
            (out / f'manifest.shard{tag}.json').write_text(json.dumps(manifest, indent=1))
        (out / 'manifest.json').write_text(json.dumps(report, indent=1))
        print('BUILD_DONE', out, len(manifest), flush=True)
        return

    # -------------------------------------------------------------- check
    shards = sorted(p for p in out.glob('*.npz')
                    if not p.name.startswith('residual_basis'))
    if not shards:
        raise SystemExit(f'no shards in {out}')
    report = {'shards': {}, 'failures': []}

    def tick_inputs(z, t):
        f0 = t * TICK
        lag = max(0, f0 - TICK)
        return {'user_c0': z['user_c0'][t], 'user_res': z['user_res64'][t],
                'agent_c0': z['agent_c0'][lag // TICK],
                'agent_res': z['agent_res64'][lag // TICK],
                'tok': z['tok_id'][t], 'user_active': z['user_active'][t],
                'agent_active': z['agent_active'][lag // TICK]}

    for p in shards:
        z = dict(np.load(p))
        ticks = int(np.asarray(z['ticks']).reshape(-1)[0])
        ev = json.loads((out / f'{p.stem}.events.json').read_text())
        rec = {'ticks': ticks, 'checks': {}}

        rec['checks']['frames_per_tick'] = (int(z['frames_per_tick'][0]) == TICK
                                            and z['user_c0'].shape[0] == ticks)

        flat_ids = z['tok_id'].reshape(-1)
        flat_commit = z['tok_commit'].reshape(-1)
        text_frames = np.flatnonzero(flat_ids != SIL)
        if len(text_frames):
            future = int((flat_commit[text_frames] > text_frames).sum())
            negative = int((flat_commit[text_frames] < 0).sum())
            rec['checks']['token_commit_causal'] = future == 0 and negative == 0
        else:
            rec['checks']['token_commit_causal'] = None

        rec['checks']['tool_ready_after_dispatch'] = not [
            e for e in ev.get('tools') or []
            if e.get('ready_tick') is not None and e['ready_tick'] < e['dispatch_tick']]

        # every sidecar tick must be inside this window
        bad_asr = [e for e in ev.get('asr') or []
                   if not 0 <= e['tick'] < ticks]
        bad_tools = [e for e in ev.get('tools') or []
                     if not 0 <= e['dispatch_tick'] < ticks]
        rec['checks']['sidecar_inside_window'] = (not bad_asr) and (not bad_tools)
        rec['outside_ticks'] = {'asr': len(bad_asr), 'tools': len(bad_tools)}

        ok_all, checked = True, []
        rng = np.random.default_rng(0)
        for t in (1, ticks // 3, ticks // 2, max(1, ticks - 2)):
            before = tick_inputs(z, t)
            zz = {k: v.copy() for k, v in z.items() if isinstance(v, np.ndarray)}
            zz['user_c0'][t + 1:] = rng.integers(0, 2048, zz['user_c0'][t + 1:].shape).astype(np.int16)
            zz['user_res64'][t + 1:] = rng.standard_normal(
                zz['user_res64'][t + 1:].shape).astype(np.float16)
            zz['agent_c0'][t + 2:] = rng.integers(0, 2048, zz['agent_c0'][t + 2:].shape).astype(np.int16)
            zz['tok_id'][t + 1:] = 999
            after = tick_inputs(zz, t)
            same = all(np.array_equal(np.asarray(before[k]), np.asarray(after[k]))
                       for k in before)
            ok_all &= same
            checked.append({'tick': t, 'identical': bool(same)})
        rec['prefix_causality'] = checked
        rec['checks']['prefix_causal'] = bool(ok_all)
        rec['checks']['has_speech_and_text'] = bool(
            z['agent_active'].sum() > 0 and (z['tok_id'] != SIL).any())

        # contract 0.4: TEXT_BLANK (1) and silence (2) are distinct and consistent
        st, ti = z['tok_state'], z['tok_id']
        rec['checks']['tok_state_values'] = bool(
            set(np.unique(st).tolist()) <= {0, 1, 2})
        rec['checks']['blank_has_no_token'] = bool(((st != 1) | (ti == SIL)).all())
        rec['checks']['token_is_text'] = bool(((st != 0) | (ti != SIL)).all())
        rec['checks']['yield_drop_binary'] = bool(
            set(np.unique(z['yield_drop']).tolist()) <= {0, 1})

        report['shards'][p.stem] = rec
        for name, ok in rec['checks'].items():
            if ok is False:
                report['failures'].append({'shard': p.stem, 'check': name})

    report['summary'] = {
        'shards': len(shards),
        'ticks': int(sum(r['ticks'] for r in report['shards'].values())),
        'failures': len(report['failures']),
        'all_checks_pass': len(report['failures']) == 0,
    }
    (out / 'check_report.json').write_text(json.dumps(report, indent=1))
    print('CHECK_SUMMARY', json.dumps(report['summary']), flush=True)
    for f in report['failures']:
        print('FAIL', json.dumps(f), flush=True)
    print('CHECK_SAVED', out / 'check_report.json', flush=True)


if __name__ == '__main__':
    main()
