"""Native streaming training contract v4 (thinker + bridge labels).

`stream_v4` uses the repaired source-sidecar overlay and scheduling:

* window ``turns`` and ``asr[].tick`` are window-relative;
* utterances are grouped by causal user-energy runs; when the source offset is
  known, words are owned by their spoken (global) time and matching user turn,
  not by their later commit/availability tick;
* the complete ASR word string is kept in its original order and enqueued once
  at endpoint + delivery delay; finals share the same FIFO, drain rate, and
  actual ``<|user_end|>`` token accounting as ``ASRTokenQueue`` (no synthetic
  queue slot);
* silent ticks can be inserted before an early transcript-dependent response so
  a causal model has time to consume the final; audio, targets, activity, tool
  events and response labels are moved together, and the window is expanded
  rather than truncating the response tail;
* inserted audio uses the measured Mimi silence codes produced by the live
  encoder, not all-zero code indices;
* one speech slot per tick, with colliding commits deferred to the next tick
  without a content token.  Deferrals that require audio that was not
  regenerated are reported in contract stats rather than silently called
  aligned.

The legacy S21 packing remains available for reproducing old checkpoints.
"""

from __future__ import annotations

from collections import OrderedDict, deque
import math

import numpy as np

STREAM_CONTRACT_VERSION = 'stream_v4'
STREAM_ALIGNED_CONTRACT_VERSION = 'stream_v5'
RESP_IDLE = 0
RESP_START = 1
RESP_SPEAK = 2
RESP_END = 3
TICK_SEC = 0.16
ASR_TOKENS_PER_TICK = 4
FINAL_DELIVERY_DELAY_TICKS = 4
TALKER_BLANK_TIMEOUT_TICKS = 8
BARGE_GAP_TICKS = 3                   # 3 x 160 ms = 480 ms word-pause tolerance
BARGE_LOOKBACK_TICKS = 1
SPECIAL_TOK_START = 248044
USER_RUN_GAP_TICKS = 3              # >3 silent ticks = a new endpointed utterance
OWNER_MATCH_TOLERANCE_SEC = 2.0     # max distance from a spoken word to its source user turn
# PersonaPlex Mimi encode(zeros[1,1,1920]) on the pinned live checkpoint.
MIMI_SILENCE_CODES = np.asarray([1049, 1700, 1626, 546, 306, 1443, 1871, 2008],
                               dtype=np.int16)


def _token_ids(tok, text: str) -> list[int]:
    body = str(text or '').strip()
    if not body:
        return []
    return [int(x) for x in tok(body, add_special_tokens=False)['input_ids']]


def _special_id(tok, name: str) -> int:
    return int(tok.convert_tokens_to_ids(name))


def user_speech_runs(user_active: np.ndarray, gap: int = USER_RUN_GAP_TICKS) -> list[tuple[int, int]]:
    """Return causal [start, end) active-speech segments (gap-tolerant).

    A segment closes after ``gap + 1`` consecutive silent ticks.  Its endpoint
    boundary is one tick after the last active tick, matching a live energy
    endpointer based only on frames already seen.
    """
    ua = np.asarray(user_active).reshape(-1) > 0
    runs: list[tuple[int, int]] = []
    start = None
    last_active = None
    silent = 0
    for t, active in enumerate(ua):
        if active:
            if start is None:
                start = t
            last_active = t
            silent = 0
        elif start is not None:
            silent += 1
            if silent > int(gap):
                runs.append((int(start), int(last_active) + 1))
                start = None
                silent = 0
    if start is not None:
        runs.append((int(start), int(last_active) + 1))
    return runs


def _user_turn_rows(turns) -> list[dict]:
    """Source user turns with window-relative [start, end] seconds."""
    rows = []
    for row_i, t in enumerate(turns or []):
        if str(t.get('role') or '') != 'user':
            continue
        try:
            start = float(t.get('start'))
            end = float(t.get('end'))
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(start) and math.isfinite(end)) or end < start:
            continue
        rows.append({'row': row_i, 'turn': t, 'start': start, 'end': end})
    rows.sort(key=lambda r: (r['start'], r['end'], r['row']))
    return rows


def _owner_for_word(entry: dict, user_rows: list[dict],
                    window_offset_sec: float | None):
    """Own a word by its spoken source time, not by its delayed commit tick.

    ``global_time`` is session-global while turn ``start``/``end`` are
    window-relative.  With the window offset known they can be compared
    safely; an otherwise ambiguous word falls back to availability grouping.
    Returns (row_index, distance_sec) or (None, None).
    """
    if window_offset_sec is None or not user_rows:
        return None, None
    try:
        gt = float(entry.get('global_time'))
    except (TypeError, ValueError):
        return None, None
    if not math.isfinite(gt):
        return None, None
    sec = gt - float(window_offset_sec)
    best_i = None
    best_d = float('inf')
    for i, row in enumerate(user_rows):
        if row['start'] <= sec <= row['end']:
            d = 0.0
        else:
            d = min(abs(sec - row['start']), abs(sec - row['end']))
        if d < best_d - 1e-9:
            best_i, best_d = i, d
    if best_i is None or best_d > OWNER_MATCH_TOLERANCE_SEC:
        return None, best_d
    return best_i, best_d


def _run_for_user_turn(row: dict, runs: list[tuple[int, int]]) -> int:
    """Pick the energy run matching a source user turn (max overlap, then midpoint)."""
    if not runs:
        return 0
    mid = 0.5 * (row['start'] + row['end'])
    best_i, best_score = 0, (-1.0, -float('inf'))
    for i, (s, e) in enumerate(runs):
        rs, re = s * TICK_SEC, e * TICK_SEC
        overlap = max(0.0, min(row['end'], re) - max(row['start'], rs))
        score = (overlap, -abs(mid - 0.5 * (rs + re)))
        if score > best_score:
            best_i, best_score = i, score
    return int(best_i)


def final_transcript_groups(ev_asr, turns, ticks: int,
                            user_active=None,
                            delay_ticks: int = FINAL_DELIVERY_DELAY_TICKS,
                            window_offset_sec: float | None = None) -> list[dict]:
    """Build final-only transcript groups in original window tick coordinates.

    ``ev_asr[].tick`` may be non-monotonic within an utterance.  Words are
    assigned to speech runs by tick but NEVER sorted by tick; original sidecar
    order is the transcript word order.  When ``window_offset_sec`` is provided
    and ``global_time`` + source user turn rows are available, ownership uses
    the spoken source time so a delayed word cannot be stolen by the next run.
    """
    ticks = int(ticks)
    words = []
    for order, e in enumerate(ev_asr or []):
        w = str(e.get('word') or '').strip()
        if not w:
            continue
        try:
            wtick = int(e.get('tick'))
        except (TypeError, ValueError):
            continue
        words.append((order, wtick, w, e))
    if not words or ticks <= 0:
        return []

    # Authoritative source-sidecar groups: the window overlay records the
    # stable source utterance id and its endpoint ticks for every word.  This
    # avoids inferring ownership from either availability ticks or the
    # misnamed legacy ``global_time`` field (which is really ``available_at``).
    if all(e.get('utterance_id') is not None and e.get('source_end_tick') is not None
           for _, _, _, e in words):
        buckets: dict[str, list[tuple[int, str]]] = OrderedDict()
        meta: dict[str, dict] = {}
        for order, _wtick, w, e in words:
            key = str(e['utterance_id'])
            buckets.setdefault(key, []).append((order, w))
            if key not in meta:
                st = max(0, int(e.get('source_start_tick', 0)))
                en = int(e.get('source_end_tick'))
                en = min(ticks, max(st + 1, en))
                st = min(st, max(0, en - 1))
                meta[key] = {
                    'id': key, 'start_tick': int(st), 'end_tick': int(en),
                    'turns': [], 'owner_source': 'source_sidecar',
                    'source_turn_index': e.get('source_turn_index'),
                    'source_turn_row': e.get('source_turn_row'),
                }
        groups = []
        for key, entries in buckets.items():
            entries.sort(key=lambda x: x[0])
            g = dict(meta[key])
            g['words'] = [w for _, w in entries]
            g['text'] = ' '.join(g['words'])
            g['endpoint_tick'] = int(g['end_tick'])
            g['arrival_delay'] = int(delay_ticks)
            groups.append(g)
        groups.sort(key=lambda g: (g['endpoint_tick'], g['start_tick'], g['id']))
        return groups

    ua = None if user_active is None else np.asarray(user_active).reshape(-1)[:ticks]
    runs = user_speech_runs(ua, gap=USER_RUN_GAP_TICKS) if ua is not None and len(ua) else []
    user_rows = _user_turn_rows(turns)
    if runs:
        # Build buckets keyed by (run index, source turn row or None).  Keeping
        # two distinct source turns separate even when they map to one run
        # avoids merging words from different utterances.
        buckets: dict[tuple[int, int | None], list[tuple[int, str]]] = {}
        sources: dict[tuple[int, int | None], dict] = {}
        run_starts = [r[0] for r in runs]
        for order, wtick, w, e in words:
            owner_i, _dist = _owner_for_word(e, user_rows, window_offset_sec)
            if owner_i is not None:
                run_i = _run_for_user_turn(user_rows[owner_i], runs)
                key = (run_i, owner_i)
                sources[key] = {'owner_source': 'global_time'}
                buckets.setdefault(key, []).append((order, w))
                continue
            # Backward-compatible availability fallback: latest run started by
            # the commit tick (or the first run for words before it).  A word
            # with no stable source match stays in the utterance whose energy
            # run was already active when it became available.
            idx = 0
            for i, st in enumerate(run_starts):
                if wtick >= st:
                    idx = i
                else:
                    break
            key = (idx, None)
            sources[key] = {'owner_source': 'availability'}
            buckets.setdefault(key, []).append((order, w))
        meta_by_key = {}
        for key in buckets:
            i, owner_i = key
            s, e = runs[i]
            info = {
                'id': f'utterance-{i}' if owner_i is None else f'utterance-{i}-t{owner_i}',
                'start_tick': int(s), 'end_tick': int(e), 'turns': [],
            }
            if owner_i is not None:
                row = user_rows[owner_i]
                info['turns'] = [row['turn']]
                info['source_turn_row'] = int(row['row'])
                info['source_turn_index'] = row['turn'].get('turn_index')
            info.update(sources[key])
            meta_by_key[key] = info
    else:
        # Fallback for old fixtures without activity arrays: use window-relative
        # turn metadata directly.  Rows are kept distinct even if turn_index is
        # duplicated.  Merge words by the first metadata span containing their
        # availability tick, otherwise by sidecar order.
        if not user_rows:
            return []
        buckets = [[] for _ in user_rows]
        spans = [(max(0.0, r['start']), max(0.0, r['end'])) for r in user_rows]
        for order, wtick, w, _e in words:
            sec = wtick * TICK_SEC
            idx = 0
            for i, (a, b) in enumerate(spans):
                if a - TICK_SEC <= sec <= b + 2.0 * TICK_SEC:
                    idx = i
                    break
                if sec >= a:
                    idx = i
            buckets[idx].append((order, w))
        meta = []
        for i, (s, e) in enumerate(spans):
            st = int(math.floor(s / TICK_SEC + 1e-9))
            et = max(st + 1, int(math.ceil(e / TICK_SEC - 1e-9)))
            row = user_rows[i]['turn']
            meta.append({'id': f'turn-row-{i}', 'start_tick': min(st, ticks),
                         'end_tick': min(max(et, st + 1), ticks),
                         'turns': [row], 'owner_source': 'turn_span',
                         'source_turn_row': int(user_rows[i]['row']),
                         'source_turn_index': row.get('turn_index')})

    groups = []
    if runs:
        for key, entries in buckets.items():
            entries.sort(key=lambda x: x[0])       # preserve sidecar word order
            g = dict(meta_by_key[key])
            g['words'] = [w for _, w in entries]
            g['text'] = ' '.join(g['words'])
            g['endpoint_tick'] = int(g['end_tick'])
            g['arrival_delay'] = int(delay_ticks)
            groups.append(g)
    else:
        for i, (info, entries) in enumerate(zip(meta, buckets)):
            if not entries:
                continue
            entries.sort(key=lambda x: x[0])
            g = dict(info)
            g['words'] = [w for _, w in entries]
            g['text'] = ' '.join(g['words'])
            g['endpoint_tick'] = int(g['end_tick'])
            g['arrival_delay'] = int(delay_ticks)
            groups.append(g)
    groups.sort(key=lambda g: (g['endpoint_tick'], g['start_tick'],
                               g.get('source_turn_row', -1)))
    return groups


def _dp_assign_segment(orig_ticks: list[int], a: int, b: int) -> list[int] | None:
    """Assign ordered commits to one slot per tick inside speaking segment [a,b)."""
    L = int(b - a)
    n = len(orig_ticks)
    if n == 0:
        return []
    if n > L:
        return None
    big = 10 ** 9
    dp = [[big] * (n + 1) for _ in range(L + 1)]
    take = [[False] * (n + 1) for _ in range(L + 1)]
    dp[0][0] = 0
    for i in range(1, L + 1):
        dp[i][0] = 0
        tick = a + i - 1
        for j in range(1, min(i, n) + 1):
            if tick < int(orig_ticks[j - 1]):
                cost = big
            else:
                cost = dp[i - 1][j - 1] + abs(tick - int(orig_ticks[j - 1]))
            if cost < dp[i - 1][j]:
                dp[i][j] = cost
                take[i][j] = True
            else:
                dp[i][j] = dp[i - 1][j]
    if dp[L][n] >= big:
        return None
    out = [0] * n
    i, j = L, n
    while j > 0:
        if take[i][j]:
            out[j - 1] = a + i - 1
            j -= 1
        i -= 1
    return out


def canonical_speech_targets(text, text2, state_target, blank_id: int,
                             silence_id: int) -> dict:
    """Collapse two-commit training labels to live's one speech slot per tick.

    When the original commits fit inside their original speaking segments, a
    per-segment dynamic programme assigns them one-per-tick while minimizing
    displacement and keeping every token on an originally speaking tick.  If a
    segment is over capacity, the old greedy deferral is used and the resulting
    silence-tick placements are reported as speech/audio mismatches.
    """
    text = np.asarray(text, dtype=np.int64).reshape(-1)
    text2 = (np.asarray(text2, dtype=np.int64).reshape(-1)
             if text2 is not None else np.full_like(text, -1))
    st = np.asarray(state_target, dtype=np.int64).reshape(-1)
    T = int(len(text))
    blank_id, silence_id = int(blank_id), int(silence_id)

    commits = []
    for t in range(T):
        if int(text[t]) >= 0:
            commits.append((t, int(text[t])))
        if int(text2[t]) >= 0:
            commits.append((t, int(text2[t])))
    commits.sort(key=lambda x: x[0])
    commit_ticks = [t for t, _ in commits]
    collisions = sum(1 for t in commit_ticks if commit_ticks.count(t) > 1)
    speaking = st < 2

    # Split commits into contiguous originally-speaking segments.  Inserted
    # silence gaps remain hard boundaries; tokens never cross them in DP mode.
    seg_commits: dict[tuple[int, int], list[tuple[int, int]]] = {}
    fallback = False
    for t, tok_id in commits:
        if not (0 <= t < T) or not speaking[t]:
            fallback = True
            continue
        a = t
        while a > 0 and speaking[a - 1]:
            a -= 1
        b = t + 1
        while b < T and speaking[b]:
            b += 1
        seg_commits.setdefault((a, b), []).append((t, tok_id))
    for (a, b), cs in seg_commits.items():
        if len(cs) > (b - a):
            fallback = True
    # A commit already sitting on a silence tick is not DP-fixable.
    if any(int(text[t]) >= 0 or int(text2[t]) >= 0 for t in range(T) if not speaking[t]):
        fallback = True

    deferred = dropped = 0
    deferred_into_silence = speech_audio_mismatches = 0
    max_shift = 0
    dp_failed_windows = 0
    if not fallback:
        state_single = np.where(st >= 2, 2, 1).astype(np.int64)
        out = np.where(st >= 2, silence_id, blank_id).astype(np.int64)
        for (a, b), cs in seg_commits.items():
            orig = [t for t, _ in cs]
            assigned = _dp_assign_segment(orig, a, b)
            if assigned is None:
                fallback = True
                break
            for (t, tok_id), sched in zip(cs, assigned):
                out[sched] = tok_id
                state_single[sched] = 0
                if sched != t:
                    deferred += 1
                    max_shift = max(max_shift, abs(int(sched) - int(t)))
        if not fallback:
            state_single = state_single.astype(np.int64)

    if fallback:
        # Legacy greedy fallback (used only for over-capacity or malformed
        # segments): defer to the next tick with no content token.
        dp_failed_windows = 1
        out = np.where(st >= 2, silence_id, blank_id).astype(np.int64)
        prev_sched = -1
        deferred = dropped = max_shift = 0
        for t, tok_id in commits:
            sched = max(int(t), prev_sched + 1)
            while sched < T and int(out[sched]) < SPECIAL_TOK_START:
                sched += 1
            if sched >= T:
                dropped += 1
                continue
            if sched != t:
                deferred += 1
                max_shift = max(max_shift, abs(int(sched) - int(t)))
                if int(st[sched]) >= 2:
                    deferred_into_silence += 1
                    speech_audio_mismatches += 1
                elif int(st[sched]) < 2:
                    # Moved inside an originally speaking tick: still aligned
                    # to agent speech, though it is a text-schedule change.
                    pass
            out[sched] = tok_id
            prev_sched = sched
        state_single = np.where(out == silence_id, 2,
                                np.where(out == blank_id, 1, 0)).astype(np.int64)
        # If an original token tick was emptied by a move, it is still agent
        # speech; keep it as TEXT_BLANK rather than pretending silence.
        state_single = np.where((st < 2) & (state_single == 2), 1, state_single)
        for t in range(T):
            if int(out[t]) < SPECIAL_TOK_START:
                state_single[t] = 0

    text_single = np.full(T, -1, dtype=np.int64)
    m = state_single == 0
    text_single[m] = out[m]
    prev_u = np.empty(T, dtype=np.int64)
    if T:
        prev_u[0] = blank_id
        if T > 1:
            prev_u[1:] = out[:-1]
    state_in = np.full(T, 2, dtype=np.int64)
    if T > 1:
        state_in[1:] = state_single[:-1]
    return {
        'text': text_single, 'text2': np.full(T, -1, dtype=np.int64),
        'text_u': out, 'prev_u': prev_u, 'state_target': state_single,
        'state': state_in, 'act_u': np.full(T, blank_id, dtype=np.int64),
        'stats': {'ticks': T, 'commits': len(commits),
                  'collisions': int(collisions), 'deferred': int(deferred),
                  'dropped': int(dropped), 'max_shift_ticks': int(max_shift),
                  'dp_failed_windows': int(dp_failed_windows),
                  'deferred_into_silence': int(deferred_into_silence),
                  'speech_audio_mismatches': int(speech_audio_mismatches)},
    }


def takeover_latch(ua, aspeak, gap: int = 3, lookback: int = 1) -> np.ndarray:
    """Causal takeover latch, matching S21.takeover_latch."""
    u = np.asarray(ua).reshape(-1) > 0
    a = np.asarray(aspeak).reshape(-1) > 0
    n = len(u)
    out = np.zeros(n, np.int64)
    in_seg = False
    gapn = 0
    take = False
    for t in range(n):
        if u[t]:
            if not in_seg:
                lo = max(0, t - lookback)
                take = bool(a[lo:t + 1].any())
            in_seg = True
            gapn = 0
            out[t] = int(take)
        else:
            if in_seg:
                gapn += 1
                if gapn > gap:
                    in_seg = False
                    take = False
    return out


def _queue_simulation(groups, tok, rate: int, insertions: dict[int, int],
                      limit_ticks: int = 100000):
    """Simulate the live FIFO on the inserted-tick timeline.

    Token accounting matches ``transcript_stream.ASRTokenQueue``: a non-empty
    final queues ``<|user_start|> body <|user_end|>`` and completion is recorded
    when the real ``<|user_end|>`` token is drained.  There is no extra
    synthetic slot beyond the tokens the runtime queue actually consumes.

    Returns (per-group completion ticks, arrivals, per-tick lane schedule).
    A group's endpoint boundary stays before insertions at its own boundary;
    insertions strictly before the boundary shift it.  Final arrival is that
    mapped boundary + delay in real/wall-clock ticks.
    """
    rate = max(1, int(rate))
    start_id = _special_id(tok, '<|user_start|>')
    end_id = _special_id(tok, '<|user_end|>')
    ins_sorted = sorted(insertions.items())
    def prefix_before(p):
        return sum(int(n) for q, n in ins_sorted if q < p)
    arrivals = []
    for i, g in enumerate(groups):
        p = int(g['endpoint_tick'])
        a = p + prefix_before(p) + max(0, int(g.get('arrival_delay', 0)))
        body = _token_ids(tok, g.get('text') or '')
        if body:
            body = [start_id] + body + [end_id]
        arrivals.append((a, i, body))
    arrivals.sort(key=lambda x: (x[0], x[1]))
    if not arrivals:
        return {}, [], []
    # Enqueue the whole final at arrival; drain `rate` real tokens per tick.
    qi = 0
    pending: deque[tuple[int, int]] = deque()
    schedules = []
    completions = {}
    max_t = max(a for a, _, _ in arrivals)
    t = 0
    while qi < len(arrivals) or pending:
        if t > limit_ticks:
            raise RuntimeError('ASR queue simulation did not converge')
        while qi < len(arrivals) and arrivals[qi][0] <= t:
            _a, gi, body = arrivals[qi]
            for tid in body:
                pending.append((gi, int(tid)))
            qi += 1
        used = 0
        while used < rate and pending:
            gi, tid = pending.popleft()
            used += 1
            schedules.append((t, gi, tid))
            if tid == end_id:
                completions[gi] = t
        if not pending and qi < len(arrivals) and t < arrivals[qi][0]:
            t = arrivals[qi][0]
        else:
            t += 1
    return completions, arrivals, schedules


def _insert_axis(arr: np.ndarray, inserts: dict[int, int], fill, axis: int = 0) -> np.ndarray:
    arr = np.asarray(arr)
    total = len(arr) + sum(int(n) for n in inserts.values())
    shape = list(arr.shape)
    shape[axis] = total
    out = np.empty(shape, dtype=arr.dtype)
    dst = 0
    for t in range(len(arr)):
        n = int(inserts.get(t, 0))
        if n:
            f = np.asarray(fill, dtype=arr.dtype)
            # fill may be scalar or per-insert shape without axis.
            sl = [slice(None)] * arr.ndim
            sl[axis] = slice(dst, dst + n)
            if f.ndim == arr.ndim:
                out[tuple(sl)] = f[:n]
            else:
                out[tuple(sl)] = f
            dst += n
        sl = [slice(None)] * arr.ndim
        sl[axis] = dst
        out[tuple(sl)] = arr[t]
        dst += 1
    if dst != total:
        raise RuntimeError(f'insert axis wrote {dst} != expected {total}')
    return out


def _map_tick(t: int, inserts: dict[int, int]) -> int:
    """Map an original timeline position to a tick after boundary insertions."""
    return int(t) + sum(int(n) for p, n in inserts.items() if int(p) <= int(t))


def _map_boundary(p: int, inserts: dict[int, int]) -> int:
    """Map endpoint boundary p (before insertions at p)."""
    return int(p) + sum(int(n) for q, n in inserts.items() if int(q) < int(p))


def response_control_targets(state_target, max_gap: int = 1) -> np.ndarray:
    """Explicit learned response boundaries: 0 IDLE, 1 START, 2 SPEAK, 3 END.

    ``state_target`` is the existing per-tick speaking state (0 token, 1 blank,
    2 silence).  Speaking runs separated by at most ``max_gap`` silent ticks
    remain one response; START is not invented for a window that begins
    mid-response.  END is labelled on the first silent tick after the run.
    """
    st = np.asarray(state_target, dtype=np.int64).reshape(-1)
    T = int(len(st))
    speak = st < 2
    out = np.zeros(T, dtype=np.int64)
    i = 0
    while i < T:
        if not speak[i]:
            i += 1
            continue
        start = i
        last = i
        j = i
        while j < T:
            if speak[j]:
                last = j
                j += 1
                continue
            k = j
            while k < T and not speak[k]:
                k += 1
            if k < T and (k - j) <= int(max_gap):
                j = k
                continue
            break
        end = last + 1
        if start > 0:
            out[start] = RESP_START
        else:
            out[start] = RESP_SPEAK
        if end > start + 1:
            out[start + 1:end] = RESP_SPEAK
        if end < T:
            out[end] = RESP_END
        i = end if end > i else i + 1
    return out


def apply_aligned_audio(w: dict, sidecar_path, expected_ticks: int | None = None) -> dict:
    """Replace pre-expansion codes/activity with a v5 PCM-aligned sidecar."""
    from pathlib import Path
    p = Path(sidecar_path)
    if not p.exists():
        raise FileNotFoundError(f'v5 aligned audio sidecar missing: {p}')
    a = np.load(p)
    try:
        T = int(w['ticks'])
        if expected_ticks is not None and int(expected_ticks) != T:
            raise ValueError(f'aligned audio expected {expected_ticks} ticks, window has {T}')
        if int(np.asarray(a['ticks']).reshape(-1)[0]) != T:
            raise ValueError(f'aligned audio tick mismatch at {p}: {a["ticks"]} vs {T}')
        u = np.asarray(a['user_codes'], dtype=np.int16)
        g = np.asarray(a['agent_codes'], dtype=np.int16)
        ua = np.asarray(a['user_active'], dtype=np.uint8)
        ga = np.asarray(a['agent_active'], dtype=np.uint8)
        if u.shape != (T, 2, 8) or g.shape != (T, 2, 8):
            raise ValueError(f'aligned audio code shape mismatch at {p}: {u.shape}, {g.shape}')
        if ua.shape != (T, 2) or ga.shape != (T, 2):
            raise ValueError(f'aligned audio activity shape mismatch at {p}: {ua.shape}, {ga.shape}')
        w['u_codes'] = u.copy()
        w['a_codes'] = g.copy()
        w['user_active'] = ua.copy()
        w['agent_active'] = ga.copy()
        w['uact'] = ua.max(axis=1).astype(np.int64)
        w['aact_raw'] = ga.max(axis=1).astype(np.int64)
        w['audio_alignment'] = str(np.asarray(a['alignment']).reshape(-1)[0])
        w['audio_encoding'] = str(np.asarray(a['encoding']).reshape(-1)[0])
        w['audio_sidecar'] = str(p)
        w.pop('feedback_base_codes', None)
        w.pop('feedback_base_aact', None)
        apply_feedback_policy(w, 'reference')
    finally:
        if hasattr(a, 'close'):
            a.close()
    return w


def apply_feedback_policy(w: dict, policy: str = 'reference', delay: int = 0,
                          drop_prob: float = 0.0, rng=None) -> dict:
    """Causal feedback-availability intervention for training/evaluation.

    The policy changes only what acoustic feedback the thinker *sees*; all
    targets remain those of the recorded response.  ``delay`` holds feedback
    back by whole ticks, ``drop_prob`` independently removes emitted ticks, and
    ``silence``/``missing`` withhold all feedback.  Invalid ticks are passed
    with the fusion missing flag (not mislabelled as real coded silence).

    For v5, codes and activity are made available one tick after the source
    feedback tick, matching the existing lagged training input while keeping
    acoustic activity on the same tick as the codes it describes.
    """
    if 'feedback_base_codes' not in w:
        w['feedback_base_codes'] = np.asarray(w['a_codes'], dtype=np.int16).copy()
    if 'feedback_base_aact' not in w:
        base_ticks = np.asarray(w.get('aact_raw', w.get('aact')), dtype=np.int64).reshape(-1)
        w['feedback_base_aact'] = np.asarray(base_ticks > 0, dtype=np.uint8)
    base_codes = w['feedback_base_codes']
    base_aact = w['feedback_base_aact']
    T = int(w['ticks'])
    if base_codes.shape[0] != T or len(base_aact) != T:
        raise ValueError(f'feedback base length mismatch: codes={base_codes.shape}, aact={len(base_aact)}, T={T}')
    codes = np.asarray(base_codes, dtype=np.int16).copy()
    active = np.asarray(base_aact, dtype=np.uint8).copy()
    valid = np.ones(T, dtype=bool)
    pol = str(policy or 'reference').lower()
    if pol == 'silence' or pol == 'missing':
        valid[:] = False
        codes[:] = 0
        active[:] = 0
    elif pol == 'delay':
        d = max(0, int(delay))
        if d > 0:
            shifted = np.zeros_like(codes)
            shifted_active = np.zeros_like(active)
            shifted_valid = np.zeros(T, dtype=bool)
            if d < T:
                shifted[d:] = codes[:T - d]
                shifted_active[d:] = active[:T - d]
                shifted_valid[d:] = True
            codes, active, valid = shifted, shifted_active, shifted_valid
    elif pol == 'drop':
        p = float(drop_prob)
        if p > 0:
            r = rng.random(T) if rng is not None else np.random.default_rng(0).random(T)
            drop = r < p
            valid[drop] = False
            codes[drop] = 0
            active[drop] = 0
    elif pol not in ('reference', 'none'):
        raise ValueError(f'unknown feedback policy {policy!r}')
    # Input at tick t sees feedback from tick t-1; aact must describe that same
    # feedback tick rather than the concurrent target tick.
    aact_in = np.zeros(T, dtype=np.int64)
    if T > 1:
        aact_in[1:] = np.where(valid[:-1], active[:-1], 0).astype(np.int64)
    w['a_codes'] = codes
    w['agent_valid_seq'] = valid
    w['aact'] = aact_in
    w['barge'] = takeover_latch(w['uact'], aact_in,
                                gap=BARGE_GAP_TICKS,
                                lookback=BARGE_LOOKBACK_TICKS)
    w['feedback_policy'] = pol if pol not in ('reference', 'none') else 'reference'
    w['feedback_delay'] = int(delay) if pol == 'delay' else 0
    w['feedback_drop_prob'] = float(drop_prob) if pol == 'drop' else 0.0
    return w


def apply_feedback_policy_v4(w: dict, policy: str = 'reference', delay: int = 0,
                             drop_prob: float = 0.0, rng=None) -> dict:
    """Feedback-availability intervention for legacy/v4 (concurrent-aact) windows.

    ``forward_batch`` feeds agent codes from tick ``t-1`` while ``aact``/``barge``
    at tick ``t`` describe the concurrent tick.  This differs from v5's aligned
    contract (where ``aact`` describes the lagged feedback tick), so the
    intervention masks ``a_codes`` through ``agent_valid_seq`` and masks/shifts
    ``aact`` on the same tick, then recomputes the causal takeover latch.
    Targets are never modified.
    """
    T = int(w['ticks'])
    if 'feedback_base_codes' not in w:
        w['feedback_base_codes'] = np.asarray(w['a_codes'], dtype=np.int16).copy()
    if 'feedback_base_aact' not in w:
        w['feedback_base_aact'] = np.asarray(w['aact'], dtype=np.int64).reshape(-1).copy()
    base_codes = w['feedback_base_codes']
    base_aact = w['feedback_base_aact']
    if base_codes.shape[0] != T or len(base_aact) != T:
        raise ValueError(f'v4 feedback base length mismatch: codes={base_codes.shape}, aact={len(base_aact)}, T={T}')
    codes = np.asarray(base_codes, dtype=np.int16).copy()
    act = np.asarray(base_aact, dtype=np.int64).copy()
    valid = np.ones(T, dtype=bool)
    pol = str(policy or 'reference').lower()
    if pol in ('silence', 'missing'):
        valid[:] = False
        codes[:] = 0
        act[:] = 0
    elif pol == 'delay':
        d = max(0, int(delay))
        if d > 0:
            sh_c = np.zeros_like(codes)
            sh_a = np.zeros_like(act)
            sv = np.zeros(T, dtype=bool)
            if d < T:
                sh_c[d:] = codes[:T - d]
                sh_a[d:] = act[:T - d]
                sv[d:] = True
            codes, act, valid = sh_c, sh_a, sv
    elif pol == 'drop':
        p = float(drop_prob)
        if p > 0:
            r = rng.random(T) if rng is not None else np.random.default_rng(0).random(T)
            drop = r < p
            valid[drop] = False
            codes[drop] = 0
            act[drop] = 0
    elif pol not in ('reference', 'none'):
        raise ValueError(f'unknown feedback policy {policy!r}')
    w['a_codes'] = codes
    w['agent_valid_seq'] = valid
    w['aact'] = act
    w['barge'] = takeover_latch(w['uact'], act,
                                gap=BARGE_GAP_TICKS,
                                lookback=BARGE_LOOKBACK_TICKS)
    w['feedback_policy'] = pol if pol not in ('reference', 'none') else 'reference'
    return w


def apply_generated_feedback(w: dict, sidecar_path) -> dict:
    """Install a precomputed real-talker feedback trajectory as the reference.

    The cache is produced offline by running the frozen talker/synthesizer with
    captured arrival ticks.  It must carry ``a_codes [T,2,8]``,
    ``agent_active [T,2]`` (or tick-level ``aact [T]``), ``valid [T]`` and a
    ``generated_by`` provenance value; missing/unproduced audio must not be
    replaced with recorded target codes.
    """
    from pathlib import Path
    p = Path(sidecar_path)
    if not p.exists():
        raise FileNotFoundError(f'generated feedback cache missing: {p}')
    a = np.load(p)
    try:
        T = int(w['ticks'])
        if int(np.asarray(a['ticks']).reshape(-1)[0]) != T:
            raise ValueError(f'generated feedback tick mismatch at {p}')
        codes = np.asarray(a['a_codes'], dtype=np.int16)
        if codes.shape != (T, 2, 8):
            raise ValueError(f'generated feedback code shape {codes.shape} != {(T, 2, 8)}')
        valid = np.asarray(a['valid'], dtype=bool).reshape(-1)
        if len(valid) != T:
            raise ValueError(f'generated feedback valid mask length {len(valid)} != {T}')
        if 'agent_active' in a.files:
            act2 = np.asarray(a['agent_active'], dtype=np.uint8)
            if act2.shape != (T, 2):
                raise ValueError(f'generated feedback activity shape {act2.shape}')
            act = (act2.max(axis=1) > 0).astype(np.uint8)
        else:
            act = (np.asarray(a['aact'], dtype=np.int64).reshape(-1) > 0).astype(np.uint8)
        prov = str(np.asarray(a.get('generated_by') if 'generated_by' in a.files else ['']).reshape(-1)[0])
        if not prov:
            raise ValueError(f'generated feedback cache lacks generated_by provenance: {p}')
    finally:
        if hasattr(a, 'close'):
            a.close()
    w['feedback_base_codes'] = codes.copy()
    w['feedback_base_aact'] = act.copy()
    w['feedback_generated_by'] = prov
    w['feedback_generated_source'] = str(p)
    # Arrival validity is part of the generated trajectory: absent chunks are
    # missing inputs, not real silence.  Keep mask separate from initial policy.
    apply_feedback_policy(w, 'reference')
    w['agent_valid_seq'] = valid.copy()
    # Recompute aligned input activity and barge after restoring the mask.
    T = int(w['ticks'])
    aact_in = np.zeros(T, dtype=np.int64)
    if T > 1:
        aact_in[1:] = np.where(valid[:-1], act[:-1], 0).astype(np.int64)
    w['aact'] = aact_in
    w['barge'] = takeover_latch(w['uact'], aact_in,
                                gap=BARGE_GAP_TICKS,
                                lookback=BARGE_LOOKBACK_TICKS)
    return w


def _assistant_ongoing(w: dict, p: int) -> bool:
    """True when an assistant utterance already spans boundary p.

    Backchannels like "Mhm" arrive during an existing answer; inserting wait
    ticks at p would cut that answer and invent a false new response onset.
    """
    T = int(w['ticks'])
    st = w.get('state_target', w.get('state'))
    if st is None:
        st = np.full(T, 2)
    st = np.asarray(st).reshape(-1)
    if not (0 < int(p) < T):
        return False
    return int(st[p - 1]) != 2 and int(st[p]) != 2


def _response_candidates(w: dict, p: int) -> list[int]:
    T = int(w['ticks'])
    text = np.asarray(w.get('text'), dtype=np.int64)
    act_raw = w.get('action')
    action = (np.asarray(act_raw, dtype=np.int64) if act_raw is not None
              else np.zeros(T, dtype=np.int64))
    out = []
    for t in range(max(0, int(p)), min(T, len(text))):
        if int(text[t]) >= 0 and (t == 0 or int(text[t - 1]) < 0):
            out.append(t)
        if t < len(action) and int(action[t]) > 0:
            out.append(t)
    return sorted(set(out))


def _solve_insertions(w: dict, groups: list[dict], tok, rate: int,
                      delay_ticks: int) -> tuple[dict[int, int], dict]:
    """Find minimum integer waits so every response follows transcript arrival."""
    T = int(w['ticks'])
    inserts: dict[int, int] = {}
    # Assign each group its first transcript-dependent response start after its
    # endpoint.  A response is allowed to span old continuation audio; only a
    # fresh run/action is transcript-dependent.
    targets = {}
    for i, g in enumerate(groups):
        p = int(g['endpoint_tick'])
        if _assistant_ongoing(w, p):
            continue
        cands = _response_candidates(w, p)
        if cands:
            targets[i] = cands[0]
    # Iteratively grow a wait at the violated group's endpoint.  Each growth is
    # at most ten ticks in practice; cap protects malformed data.
    for _ in range(4096):
        completions, _arr, _sched = _queue_simulation(groups, tok, rate, inserts)
        changed = False
        for i, g in enumerate(groups):
            if i not in completions or i not in targets:
                continue
            target_new = _map_tick(targets[i], inserts)
            if completions[i] > target_new:
                p = int(g['endpoint_tick'])
                inserts[p] = inserts.get(p, 0) + 1   # minimal wait, one tick
                changed = True
                break
        if not changed:
            return inserts, {'targets': targets, 'completions': completions}
    raise RuntimeError('could not solve transcript wait insertions')


def _retime_window(w: dict, groups: list[dict], inserts: dict[int, int],
                   tok) -> dict:
    """Apply insertions to all causal inputs/targets and update provenance."""
    T0 = int(w['ticks'])
    total = sum(int(n) for n in inserts.values())
    T = T0 + total
    blank_id = _special_id(tok, '<|text_blank|>')
    silence_id = _special_id(tok, '<|silence|>')
    sil = np.asarray(MIMI_SILENCE_CODES, dtype=np.int16)
    # Insert silence frames, pads, and conservative non-speaking defaults.
    scalar_fills = {
        'text': -1, 'text2': -1, 'state_target': 2, 'state': 2,
        'drop': 0, 'uact': 0, 'aact': 0, 'barge': 0, 'echo': 0,
        'floor': 0, 'action': 0, 'name': 0, 'prev_text': -1,
        'pause': False,
    }
    orig = {}
    for k, fill in scalar_fills.items():
        a = w.get(k)
        if a is not None and len(np.asarray(a)) == T0:
            orig[k] = np.asarray(a).copy()
            w[k] = _insert_axis(orig[k], inserts, fill)
    for k, fill in (('u_codes', sil), ('a_codes', sil)):
        a = w.get(k)
        if a is not None and len(a) == T0:
            f = np.broadcast_to(fill, (max(1, total), 2, 8))
            w[k] = _insert_axis(a, inserts, f)
    if 'uact' in orig and 'aact' in orig:
        w['barge'] = takeover_latch(w['uact'], w['aact'],
                                    gap=BARGE_GAP_TICKS,
                                    lookback=BARGE_LOOKBACK_TICKS)
    # Shift tools.
    for tool in w.get('tools') or []:
        for k in ('tick', 'ready'):
            v = tool.get(k)
            if v is not None:
                tool[k] = _map_tick(int(v), inserts)
    # Group timing in new coordinates.
    new_groups = []
    for gi, g in enumerate(groups):
        ng = dict(g)
        p = int(g['endpoint_tick'])
        # Endpoint maps before insertions at its own boundary; later insertions
        # do not move the utterance's own final.
        ng['start_tick'] = _map_tick(int(g['start_tick']), inserts)
        ng['end_tick'] = _map_boundary(p, inserts)
        ng['endpoint_tick'] = ng['end_tick']  # timeline is now the transformed frame
        ng['tick'] = ng['end_tick'] + int(g.get('arrival_delay', 0))
        new_groups.append(ng)
    w['ticks'] = int(T)
    w['timeline_insertions'] = {str(k): int(v) for k, v in sorted(inserts.items())}
    w['timeline_original_ticks'] = int(T0)
    w['asr_groups'] = new_groups
    # Recompute speech targets after the timeline expansion.
    targets = canonical_speech_targets(w.get('text'), w.get('text2'),
                                       w.get('state_target', w.get('state')),
                                       blank_id, silence_id)
    w.update(targets)
    for k in ('prev_text',):
        if k in w:
            w[k] = targets['prev_u'].copy()
    return w


def apply_window_contract(w: dict, tok, delay_ticks: int = FINAL_DELIVERY_DELAY_TICKS,
                          asr_tokens_per_tick: int = ASR_TOKENS_PER_TICK,
                          retime_final: bool = True,
                          tool_tokens_per_tick: int = 4) -> dict:
    """Apply stream_v3 to a window loaded by S21.load_train_window."""
    T0 = int(w['ticks'])
    ev_asr = w.get('asr_all')
    if ev_asr is None:
        ev_asr = [{'tick': t, 'word': word, 'turn': turn}
                  for t, word, turn in (w.get('asr_turns') or [])]
    ua = None
    if w.get('uact') is not None:
        ua = np.asarray(w['uact']).reshape(-1)
    offset_sec = w.get('offset_sec')
    if offset_sec is not None:
        offset_sec = float(offset_sec)
    groups = final_transcript_groups(ev_asr, w.get('turns') or [], T0,
                                     user_active=ua, delay_ticks=int(delay_ticks),
                                     window_offset_sec=offset_sec)
    # Initial group ticks are in original coordinates; actual arrival mapping
    # is solved on the original timeline.
    orig_groups = [dict(g) for g in groups]
    if retime_final and orig_groups:
        inserts, solved = _solve_insertions(w, orig_groups, tok,
                                             int(asr_tokens_per_tick),
                                             int(delay_ticks))
    else:
        inserts, solved = {}, {'targets': {}, 'completions': {}}
    w = _retime_window(w, orig_groups, inserts, tok)
    # A second queue pass on the final timeline is the launch-style gate.
    completions, arrivals, _sched = _queue_simulation(
        w['asr_groups'], tok, int(asr_tokens_per_tick), {})
    violations = []
    for i, g in enumerate(w['asr_groups']):
        if _assistant_ongoing(w, int(g['end_tick'])):
            continue
        cands = _response_candidates(w, int(g['end_tick']))
        if not cands:
            continue
        if int(completions.get(i, -1)) > int(cands[0]):
            violations.append({'group': i, 'complete': int(completions.get(i, -1)),
                               'target': int(cands[0])})
    w['stream_contract'] = STREAM_CONTRACT_VERSION
    w['asr_tokens_per_tick'] = max(1, int(asr_tokens_per_tick))
    w['tool_tokens_per_tick'] = max(1, int(tool_tokens_per_tick))
    w['final_delay_ticks'] = int(delay_ticks)
    w['asr'] = [(int(g['tick']), word) for g in w['asr_groups'] for word in g['words']]
    w['asr_turns'] = [(int(g['tick']), word, g['id']) for g in w['asr_groups'] for word in g['words']]
    stats_src = w.get('stats', {})
    owned_source = sum(1 for g in w['asr_groups'] if g.get('owner_source') == 'source_sidecar')
    owned_global = sum(1 for g in w['asr_groups'] if g.get('owner_source') == 'global_time')
    owned_turn = sum(1 for g in w['asr_groups'] if g.get('owner_source') == 'turn_span')
    owned_fallback = len(w['asr_groups']) - owned_source - owned_global - owned_turn
    w['contract_stats'] = {
        **stats_src,
        'original_ticks': int(T0), 'ticks': int(w['ticks']),
        'inserted_ticks': int(sum(inserts.values())),
        'retimed_groups': int(sum(1 for p, n in inserts.items() if n > 0)),
        'final_transcript_groups': len(w['asr_groups']),
        'contract_version': STREAM_CONTRACT_VERSION,
        'delay_ticks': int(delay_ticks),
        'retime_final': bool(retime_final),
        'window_offset_sec': offset_sec,
        'owner_source_sidecar_groups': int(owned_source),
        'owner_global_time_groups': int(owned_global),
        'owner_turn_span_groups': int(owned_turn),
        'owner_fallback_groups': int(owned_fallback),
        'speech_audio_aligned': int(stats_src.get('speech_audio_mismatches', 0)) == 0,
        'violations': violations,
        'aligned': not violations,
    }
    if violations:
        raise RuntimeError(f'stream_v3 alignment gate failed: {violations[:3]}')
    return w


def _asr_schedule(w: dict, tok) -> list[tuple[int, int]]:
    """Simulate the live turn-owned FIFO for final-only groups."""
    groups = w.get('asr_groups') or []
    rate = max(1, int(w.get('asr_tokens_per_tick', ASR_TOKENS_PER_TICK)))
    completions, arrivals, sched = _queue_simulation(groups, tok, rate, {})
    return [(int(t), int(tid)) for t, _gi, tid in sched]


def discrete_items_stream(w: dict, tok, tool_envelope_fn=None) -> list[tuple[int, int, int]]:
    """Build discrete positions for stream_v3 (no second speech slot)."""
    T = int(w['ticks'])
    items = []
    seq = 0
    for t, tid in _asr_schedule(w, tok):
        if 0 <= t < T:
            items.append((int(t), 1, 0, seq, int(tid)))
            seq += 1
    # Tool envelopes share one live FIFO at 4 tokens/tick across all calls.
    tool_pending: deque[int] = deque()
    tool_events = []
    for tool in w.get('tools') or []:
        rt = tool.get('ready')
        if rt is None:
            continue
        env = tool_envelope_fn(tool) if tool_envelope_fn is not None else ''
        ids = _token_ids(tok, env) if env else []
        if ids:
            tool_events.append((int(rt), seq, ids))
            seq += 1
    tool_events.sort(key=lambda x: (x[0], x[1]))
    ei = 0
    t = 0
    tool_rate = max(1, int(w.get('tool_tokens_per_tick', 4)))
    while ei < len(tool_events) or tool_pending:
        while ei < len(tool_events) and tool_events[ei][0] <= t:
            tool_pending.extend(tool_events[ei][2])
            ei += 1
        for _ in range(tool_rate):
            if tool_pending:
                items.append((int(t), 2, 0, seq, int(tool_pending.popleft())))
                seq += 1
        t += 1
        if not tool_pending and ei < len(tool_events) and t < tool_events[ei][0]:
            t = tool_events[ei][0]
    prev_u = w.get('prev_u')
    if prev_u is None:
        prev_u = np.full(T, _special_id(tok, '<|text_blank|>'), dtype=np.int64)
    for t in range(T):
        items.append((t, 4, 0, seq, int(prev_u[t])))
        seq += 1
    items.sort(key=lambda x: (x[0], x[1], x[2], x[3]))
    out = [(int(t), int(kind), int(tid)) for t, kind, _sub, _seq, tid in items
           if 0 <= int(t) < T]
    prefix = w.get('prefix')
    pre = [(0, 3, int(i)) for i in prefix] if prefix is not None and len(prefix) else []
    return pre + out


def make_runtime_state(pred_u, floors, blank_id: int, silence_id: int,
                       special_start: int = SPECIAL_TOK_START,
                       blank_timeout: int = TALKER_BLANK_TIMEOUT_TICKS) -> np.ndarray:
    """Causal state-input approximation derived only from previous predictions."""
    del blank_id, silence_id
    pred = np.asarray(pred_u, dtype=np.int64).reshape(-1)
    fl = np.asarray(floors, dtype=np.int64).reshape(-1)
    T = int(len(pred))
    out = np.full(T, 2, dtype=np.int64)
    prev_tu_is_base = False
    prev_floor = 0
    running = False
    blank_run = 0
    for t in range(T):
        if prev_tu_is_base and prev_floor in (1, 2):
            out[t] = 0
        elif running and prev_floor in (1, 2):
            out[t] = 1
        else:
            out[t] = 2
        tu = int(pred[t])
        floor = int(fl[t]) if t < len(fl) else 0
        if tu < special_start:
            running = True
            blank_run = 0
        else:
            blank_run += 1
            if running and blank_run >= int(blank_timeout):
                running = False
        prev_tu_is_base = tu < special_start
        prev_floor = floor
    return out


def make_runtime_state_from_resp(pred_u, resp_ctrl, floors,
                                 special_start: int = SPECIAL_TOK_START) -> np.ndarray:
    """Runtime state input derived causally from learned START/SPEAK/END labels."""
    pred = np.asarray(pred_u, dtype=np.int64).reshape(-1)
    resp = np.asarray(resp_ctrl, dtype=np.int64).reshape(-1)
    fl = np.asarray(floors, dtype=np.int64).reshape(-1)
    T = int(len(pred))
    out = np.full(T, 2, dtype=np.int64)
    running = False
    prev_base = False
    prev_floor = 0
    for t in range(T):
        if t > 0:
            prev_resp = int(resp[t - 1])
            if prev_resp in (RESP_START, RESP_SPEAK):
                running = True
            elif prev_resp == RESP_END:
                running = False
            if prev_base and prev_floor in (1, 2):
                out[t] = 0
            elif running and prev_floor in (1, 2):
                out[t] = 1
            else:
                out[t] = 2
        prev_base = int(pred[t]) < int(special_start)
        prev_floor = int(fl[t]) if t < len(fl) else 0
    return out


def update_runtime_inputs(w: dict, pred_u, blank_id: int, silence_id: int,
                          resp_ctrl=None, floors=None) -> None:
    pred = np.asarray(pred_u, dtype=np.int64).reshape(-1)
    T = int(w['ticks'])
    if len(pred) != T:
        raise ValueError(f'pred_u length {len(pred)} != ticks {T}')
    prev_u = np.empty(T, dtype=np.int64)
    if T:
        prev_u[0] = int(blank_id)
        if T > 1:
            prev_u[1:] = pred[:-1]
    w['prev_u'] = prev_u
    fl = w.get('floor') if floors is None else floors
    if resp_ctrl is not None:
        w['state'] = make_runtime_state_from_resp(pred, resp_ctrl, fl)
    else:
        w['state'] = make_runtime_state(pred, fl, blank_id, silence_id,
                                        blank_timeout=TALKER_BLANK_TIMEOUT_TICKS)
    w['stream_pred_u'] = pred.copy()


def talker_segments(tok_id_tick, special_start: int = SPECIAL_TOK_START,
                    blank_timeout: int = TALKER_BLANK_TIMEOUT_TICKS,
                    min_ticks: int = 2) -> list[tuple[int, int]]:
    text = np.asarray(tok_id_tick, dtype=np.int64).reshape(-1)
    T = int(len(text))
    out = []
    in_seg = False
    start = 0
    blank = 0
    for t in range(T):
        if 0 <= int(text[t]) < special_start:
            if not in_seg:
                start = t
                in_seg = True
            blank = 0
        elif int(text[t]) == -1 and in_seg:
            blank += 1
            if blank >= int(blank_timeout):
                if t - start >= int(min_ticks):
                    out.append((int(start), int(t)))
                in_seg = False
                blank = 0
        elif in_seg:
            # special tokens do not open the bridge (live starts only on real text)
            blank += 1
            if blank >= int(blank_timeout):
                if t - start >= int(min_ticks):
                    out.append((int(start), int(t)))
                in_seg = False
                blank = 0
    if in_seg and T - start >= int(min_ticks):
        out.append((int(start), int(T)))
    return out


def cv2_stream_inputs(cv2_tokens: np.ndarray, bos_id: int) -> tuple[np.ndarray, np.ndarray]:
    arr = np.asarray(cv2_tokens, dtype=np.int64)
    single = arr.ndim == 2
    if single:
        arr = arr[None, ...]
    B, T, _ = arr.shape
    prev = np.full_like(arr, int(bos_id))
    micro = np.full_like(arr, int(bos_id))
    if T > 1:
        prev[:, 1:] = arr[:, :-1]
        micro[:, 1:, 0] = arr[:, :-1, -1]
    micro[:, :, 1:] = arr[:, :, :3]
    if single:
        return prev[0], micro[0]
    return prev, micro
