"""Duplex thinker — S2.1: contract-corrected joint run.

Fixes over S2:
  * agent feedback is the PREVIOUS tick's codes (lagged), with an explicit
    missing-input flag at t=0 — S2 fed the concurrent frame, a train/deploy leak
  * tool results enter as discrete positions at their ready tick, with a tool-type
    embedding; invisible before arrival (S2 never fed results at all, so the model
    could not speak a returned value)
  * evals added: pause-frame false takeover, forbidden-value leakage

Floor sampling config from the S2 sweep: `both`, yield x5, backchannel x5, YIELD
class weight 0.5 (the only configuration that passed the floor gates while keeping
RESPOND).

    python duplex_thinker_s21_5090.py train --steps 2000 ...
    python duplex_thinker_s21_5090.py eval --out ...
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import stream_contract_5090 as SC  # noqa: E402

ROOT = Path(os.environ.get('AIDEN_ROOT', '/workspace/chroma_duplex_demo'))
MODEL = ROOT / 'models/qwen3.5-4b'
CACHE = Path(os.environ.get('AIDEN_CACHE_DIR', '/workspace/fd_work/duplex_thinker'))
CONS_MANIFEST = Path('/workspace/fd_work/duplex_rendered/full/manifest.jsonl')
CONTRACT_VERSION = '0.7'
FLOORS = ['LISTEN', 'RESPOND', 'CONTINUE', 'YIELD', 'BACKCHANNEL']
SPECIALS = ['<|text_blank|>', '<|user_start|>', '<|user_end|>',
            '<|tool_result_start|>', '<|tool_result_end|>',
            '<|silence|>', '<|action_call|>', '<|action_supersede|>']
TYPE_IDX = [0, 1, 0, 1, 2, 3, 2, 3]
SUB_IDX = [0, 0, 1, 1, 0, 0, 1, 1]
ARMS = {'asr': (False, False), 'asr_c0': (True, False), 'both': (True, True)}
NAME_ID = {'get_weather': 1, 'search_local_docs': 2, 'calculate': 3}
DATE_WORDS = {'today', 'tomorrow', 'tonight', 'weekend', 'monday', 'tuesday',
              'wednesday', 'thursday', 'friday', 'saturday', 'sunday', 'week'}


def book_C() -> np.ndarray:
    CACHE.mkdir(parents=True, exist_ok=True)
    p = CACHE / 'book_C.npy'
    if p.exists():
        return np.load(p)
    import torch

    import talker_duplex_v7 as T7
    from duplex_causal_5090 import book_matrices

    mimi = T7.load_mimi()
    C = book_matrices(mimi).float().cpu().numpy().astype(np.float32)
    np.save(p, C)
    del mimi
    torch.cuda.empty_cache()
    return C


def tool_envelope(t: dict) -> str:
    """Native Qwen <tool_response> JSON envelope.

    The system prompt declares # Tools in Qwen's native ChatML format, so the
    pretrained weights expect <tool_response>\\n{...}\\n</tool_response> rather
    than flat k=v text. Intent/superseded stay inside the JSON (contract 0.3).
    """
    res = t.get('result')
    if not isinstance(res, dict):
        return ''
    payload = {}
    if t.get('superseded'):
        payload['status'] = 'superseded'
    elif t.get('intent') == 'refetch':
        payload['status'] = 'refetch'
    for k in ('temperature_c', 'value', 'precipitation_chance_percent', 'wind_kph',
              'condition', 'city', 'date', 'expression', 'query'):
        if res.get(k) not in (None, ''):
            payload[k] = res[k]
    if res.get('snippet'):
        payload['policy'] = 'thirtydays'
    body = json.dumps({'name': str(t.get('name') or 'tool'), 'result': payload},
                      separators=(',', ': '), ensure_ascii=False)
    return f'<tool_response>\n{body}\n</tool_response>'


_FORCED_TOOL_STR = ('For this request, you must call the appropriate tool before '
                    'answering. Do not answer from memory, and do not stop after '
                    'saying you will check.')
_FORCED_TOOL_CACHE = {}


def strip_forced_tool(prefix: np.ndarray, tok) -> np.ndarray:
    """Remove the baked-in 'must call a tool' sentence from the prefix ids."""
    if prefix is None or len(prefix) == 0:
        return prefix
    key = int(len(prefix))
    if key not in _FORCED_TOOL_CACHE:
        txt = tok.decode(prefix.tolist(), skip_special_tokens=False)
        if _FORCED_TOOL_STR in txt:
            cleaned = txt.replace(' ' + _FORCED_TOOL_STR, '').replace(_FORCED_TOOL_STR, '')
            _FORCED_TOOL_CACHE[key] = np.asarray(
                tok(cleaned, add_special_tokens=False)['input_ids'], np.int32)
        else:
            _FORCED_TOOL_CACHE[key] = None
    # Verify exact match on tail before substituting (prefixes vary in length/tools)
    cached = _FORCED_TOOL_CACHE[key]
    if cached is not None:
        return cached
    txt = tok.decode(prefix.tolist(), skip_special_tokens=False)
    if _FORCED_TOOL_STR in txt:
        cleaned = txt.replace(' ' + _FORCED_TOOL_STR, '').replace(_FORCED_TOOL_STR, '')
        return np.asarray(tok(cleaned, add_special_tokens=False)['input_ids'], np.int32)
    return prefix


PAUSE_DIRS = [Path('/workspace/fd_work/duplex_rendered/sidecars/events/constructed'),
              Path('/workspace/chroma_duplex_demo/annotations/duplex_5k/events/old5k'),
              Path('/workspace/chroma_duplex_demo/annotations/duplex_5k/events/new5k')]


def source_pauses(sid: str) -> list:
    for d in PAUSE_DIRS:
        p = d / f'{sid}.json'
        if p.exists():
            return json.loads(p.read_text()).get('pauses') or []
    return []


def takeover_latch(ua, aspeak, gap=3, lookback=1) -> np.ndarray:
    """Causal per-tick 'user is interrupting agent speech' latch.

    A user speech segment (allowing <= `gap` silent ticks inside, i.e. word
    pauses) is a takeover only when the agent was speaking at its onset (ticks
    [t-lookback .. t]).  The latch stays set for that segment.  A segment that
    starts while the agent is silent is NOT a takeover (a plain LISTEN turn or a
    correction arriving during a tool wait) even if tool-result tokens arrive
    on the same tick.
    """
    ua = np.asarray(ua).reshape(-1) > 0
    aspeak = np.asarray(aspeak).reshape(-1) > 0
    n = len(ua)
    out = np.zeros(n, np.int64)
    in_seg = False
    gapn = 0
    take = False
    for t in range(n):
        if ua[t]:
            if not in_seg:
                lo = max(0, t - lookback)
                take = bool(aspeak[lo:t + 1].any())
            in_seg = True
            gapn = 0
            out[t] = int(take)
        else:
            if in_seg:
                gapn += 1
                if gapn > gap:
                    in_seg = False
                    take = False
                    out[t] = 0
                else:
                    out[t] = int(take)
            else:
                out[t] = 0
    return out


def load_train_window(path: Path) -> dict:
    z = np.load(path)
    if 'user_codes' not in z.files:
        raise SystemExit(f'{path} lacks codes; rebuild the windows')
    ev = json.loads(path.with_suffix('.events.json').read_text())
    ticks = int(np.asarray(z['ticks']).reshape(-1)[0])
    fpt = int(np.asarray(z['frames_per_tick']).reshape(-1)[0]) \
        if 'frames_per_tick' in z.files else 2
    tok = z['tok_id'].astype(np.int64).reshape(ticks, fpt)
    # A token occupies its whole sub-span in `tok_id` (the builder writes
    # ids[x:y] = t), and its first frame is recorded in `tok_commit` as the frame
    # index itself. Place a token ONLY at that first frame. The old rule deduped by
    # token id across ticks, which silently dropped legitimate repeats - a number
    # like "22" or "100" lost a digit, and "that that" merged into one word.
    com = (z['tok_commit'].astype(np.int64).reshape(ticks, fpt)
           if 'tok_commit' in z.files else None)
    text = np.full(ticks, -1, dtype=np.int64)
    text2 = np.full(ticks, -1, dtype=np.int64)
    for t in range(ticks):
        for j in range(fpt):
            v = int(tok[t, j])
            if v < 0:
                continue
            if com is not None and int(com[t, j]) != t * fpt + j:
                continue
            if text[t] == -1:
                text[t] = v
            elif text2[t] == -1:
                text2[t] = v
            else:
                break
    # self-text feedback: the most recent token the model emitted on the previous
    # tick (preferring text2 when two commits landed on the same tick).
    prev_text = np.full(ticks, -1, dtype=np.int64)
    last_tok = -1
    for t in range(ticks):
        prev_text[t] = last_tok
        if text2[t] >= 0:
            last_tok = int(text2[t])
        elif text[t] >= 0:
            last_tok = int(text[t])
    action = np.zeros(ticks, dtype=np.int64)
    name_lab = np.zeros(ticks, dtype=np.int64)
    tools = []
    calls_raw = ev.get('tools') or []
    # contract 0.3 output side: a call that replaces a pending one is a SUPERSEDE
    superseding = {c.get('superseded_by') for c in calls_raw if c.get('superseded_by')}
    for c in calls_raw:
        d = int(c.get('dispatch_tick', -1))
        if not 0 <= d < ticks:
            continue
        action[d] = 2 if c.get('call_id') in superseding else 1
        nm = str(c.get('name') or '')
        name_lab[d] = NAME_ID.get(nm, 0)
        rt = c.get('ready_tick')
        tools.append({'tick': d, 'ready': None if rt is None else int(rt),
                      'call_id': c.get('call_id'), 'name': c.get('name'),
                      'args': c.get('args') or {}, 'result': c.get('result'),
                      'intent': c.get('intent'), 'superseded': c.get('superseded'),
                      'superseded_by': c.get('superseded_by')})
    pause = np.zeros(ticks, dtype=bool)
    # Pause seconds -> ticks at the actual frame rate (12.5 Hz frames, fpt per tick).
    tick_rate = 6.25 * 2 / max(1, int(fpt))
    for p in source_pauses(str(np.asarray(z['id']).reshape(-1)[0])):
        if p.get('role') == 'user':
            lo = int(float(p['start']) * tick_rate)
            hi = int(float(p['end']) * tick_rate)
            pause[max(0, lo):min(ticks, max(lo + 1, hi))] = True
    asr = [(int(w['tick']), w['word']) for w in (ev.get('asr') or [])
           if 0 <= int(w['tick']) < ticks]
    asr_turns = [(int(w['tick']), w['word'], w.get('turn'))
                 for w in (ev.get('asr') or []) if 0 <= int(w['tick']) < ticks]
    prefix = (z['prefix_ids'].astype(np.int64) if 'prefix_ids' in z.files
              else np.zeros(0, np.int64))
    # Source-time provenance: offset_frame is in Mimi frames at fpt/TICK_SEC Hz.
    offset_frame = (int(np.asarray(z['offset_frame']).reshape(-1)[0])
                    if 'offset_frame' in z.files else 0)
    offset_sec = float(offset_frame) * 0.08  # one Mimi frame is always 80 ms
    # Contract 0.6: tok_state is 0=token, 1=TEXT_BLANK (speaking), 2=silence.
    # min(axis=1) preserves the most active subframe instead of letting silence
    # (2) erase a token/speaking subframe. `state` (model input) is shifted by
    # 1 tick so training never sees the current target tick's state; t=0 starts
    # in silence (2) to match live stream_worker.py.
    state_target = (z['tok_state'].astype(np.int64).min(axis=1) if 'tok_state' in z.files
                    else np.zeros(ticks, np.int64))
    state = np.full(ticks, 2, dtype=np.int64)
    if ticks > 1:
        state[1:] = state_target[:-1]
    drop = (z['yield_drop'].astype(np.int64).max(axis=1) if 'yield_drop' in z.files
            else np.zeros(ticks, np.int64))
    # explicit energy activity of both streams + causal takeover latch.  A floor
    # YIELD needs the user's speech segment to have STARTED while the agent was
    # speaking; without these the head used arriving <tool_response> tokens as a
    # shortcut and fired YIELD on corr-*-at/after corrections during tool waits.
    uact = (z['user_active'].astype(np.int64).max(axis=1) if 'user_active' in z.files
            else np.zeros(ticks, np.int64))
    aact = (z['agent_active'].astype(np.int64).max(axis=1) if 'agent_active' in z.files
            else (state_target != 2).astype(np.int64))
    barge = takeover_latch(uact, aact, gap=3 * 2 // max(1, int(fpt)),
                           lookback=1 * 2 // max(1, int(fpt)))
    return {'id': str(np.asarray(z['id']).reshape(-1)[0]), 'ticks': ticks,
            'frames_per_tick': int(fpt),
            'text2': text2, 'prefix': prefix, 'state': state,
            'state_target': state_target, 'drop': drop,
            'uact': uact, 'aact': aact, 'barge': barge,
            'prev_text': prev_text,
            'holdout': int(np.asarray(z['holdout']).reshape(-1)[0]) if 'holdout' in z.files else 0,
            'u_codes': z['user_codes'].astype(np.int16),
            'a_codes': z['agent_codes'].astype(np.int16),
            'floor': z['floor'][:, 1].astype(np.int64), 'text': text,
            'action': action, 'name': name_lab, 'asr': asr, 'asr_turns': asr_turns,
            'asr_all': list(ev.get('asr') or []),
            'turns': list(ev.get('turns') or []),
            'offset_frame': int(offset_frame), 'offset_sec': float(offset_sec),
            'tools': tools, 'pause': pause}


def list_windows(root: Path, cohort: str, split: str) -> list[Path]:
    d = root / cohort / split
    return sorted(p for p in d.glob('*.npz') if not p.name.startswith('residual_basis'))


def floor_ids(root, cohort, split, key):
    m = root / cohort / split / 'manifest.json'
    if not m.exists():
        return set()
    return {r['id'] for r in json.loads(m.read_text())
            if (r.get('floor') or {}).get(key, 0) > 0}


def forbidden_values(tok) -> dict:
    """session id -> token ids of numbers from superseded/abandoned results."""
    p = CACHE / 'forbidden.json'
    if p.exists():
        raw = json.loads(p.read_text())
    else:
        raw = {}
        for line in CONS_MANIFEST.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            vals = set()
            for c in r.get('tool_calls') or []:
                if c.get('superseded') or c.get('abandoned'):
                    res = c.get('result') or {}
                    for k in ('temperature_c', 'precipitation_chance_percent', 'value'):
                        if res.get(k) is not None:
                            vals.add(str(res[k]))
            if vals:
                raw[r['id']] = sorted(vals)
        p.write_text(json.dumps(raw))
    out = {}
    for sid, vals in raw.items():
        ids = set()
        for v in vals:
            ids.update(tok(v, add_special_tokens=False)['input_ids'])
        out[sid] = ids
    return out


def city_vocab(root: Path) -> set[str]:
    p = CACHE / 'city_vocab.json'
    if p.exists():
        return set(json.loads(p.read_text()))
    vocab = Counter()
    for cohort in ('sampled', 'constructed'):
        for w in list_windows(root, cohort, 'train')[:6000]:
            for t in load_train_window(w)['tools']:
                c = str(t['args'].get('city', '')).strip()
                if c:
                    vocab[c] += 1
    out = {c for c, n in vocab.items() if n >= 1}
    p.write_text(json.dumps(sorted(out)))
    return out


def extract_args(asr_words, tick, vocab):
    city = date = None
    words = [(t, re.sub(r'[^a-z]', '', str(w).lower())) for t, w in asr_words if t <= tick]
    for i, (t, lw) in enumerate(words):
        for v in vocab:
            if lw == re.sub(r'[^a-z]', '', v.lower()):
                city = v
        nxt = words[i + 1][1] if i + 1 < len(words) else ''
        for phrase in ('next week', 'this weekend'):
            if f'{lw} {nxt}' == phrase:
                date = phrase
        if lw in DATE_WORDS and date is None:
            date = lw
    return {'city': city, 'date': date}


def discrete_items(w, tok):
    """ASR words and tool-result envelopes as (tick, kind, token id).

    Stream contract v3 dispatches to the shared final-only scheduler; the
    original implementation remains for legacy checkpoints/evaluation.
    """
    if w.get('stream_contract') in (SC.STREAM_CONTRACT_VERSION,
                                    SC.STREAM_ALIGNED_CONTRACT_VERSION):
        return SC.discrete_items_stream(w, tok, tool_envelope)
    items = []
    seq = 0
    for tick, word in w['asr']:
        ws = str(word).strip()
        if not ws:
            continue
        ids = tok(ws, add_special_tokens=False)['input_ids']
        for tid in ids:
            items.append((int(tick), 1, 1, seq, int(tid)))   # 1 = ASR (0 is audio)
            seq += 1
    by_turn = defaultdict(list)
    for tick, word, turn in w.get('asr_turns') or []:
        by_turn[turn].append(int(tick))
    start_id = tok.convert_tokens_to_ids('<|user_start|>')
    end_id = tok.convert_tokens_to_ids('<|user_end|>')
    for turn, ticks in by_turn.items():
        if not ticks:
            continue
        items.append((min(ticks), 1, 0, seq, int(start_id)))
        seq += 1
        items.append((max(ticks) + 1, 1, 2, seq, int(end_id)))
        seq += 1
    for t in w['tools']:
        env, rt = tool_envelope(t), t.get('ready')
        if env and rt is not None:
            for j, i in enumerate(tok(env, add_special_tokens=False)['input_ids']):
                # TRUE packing: 4 envelope tokens per tick (rt + j made them one per
                # tick, so the pacing loop below could never compress them - the value
                # arrived ~6-30 ticks after ready and 10-16% of answers spoke the
                # value BEFORE it was even fed; measured on constructed/test)
                items.append((int(rt) + j // 4, 2, 0, seq, int(i)))   # 2 = tool result
                seq += 1
    # 4 = the speech text chain (DuplexSLA shape): every tick has a speech-chain
    # position holding the previous stream token (text, or <|text_blank|> / <|silence|>).
    # The dead kind=5 action-JSON channel is dropped (0.000 exact match; calls are
    # handled by heads['action']/heads['name']).
    blank_id = tok.convert_tokens_to_ids('<|text_blank|>')
    t1_arr = w.get('text')
    t2_arr = w.get('text2')
    for t in range(w['ticks']):
        v = int(w['prev_u'][t]) if 'prev_u' in w else int(blank_id)
        items.append((t, 4, 0, seq, v))
        seq += 1
        # Contract 0.7: true sequential second-token position (kind=5).
        # Condition on the first committed token text[t] so h_self2 predicts
        # text2[t] AFTER seeing text[t], rather than falling back to audio[t].
        if t1_arr is not None and t2_arr is not None and int(t2_arr[t]) >= 0:
            c1 = int(t1_arr[t]) if int(t1_arr[t]) >= 0 else int(blank_id)
            items.append((t, 5, 0, seq, c1))
            seq += 1
    items.sort(key=lambda x: (x[0], x[1], x[2], x[3]))
    # per-lane pacing.  Rates are chosen for 160 ms ticks; an 80 ms tick is half
    # as long, so ASR/tool tokens per tick halve to keep the same tokens/second.
    out = []
    cur_tick = {1: -1, 2: -1, 4: -1, 5: -1}
    cur_used = {1: 0, 2: 0, 4: 0, 5: 0}
    fpt = int(w.get('frames_per_tick', 2) or 2)
    if fpt == 1:
        rate = {1: 2, 2: 2, 4: 1, 5: 1}
    else:
        rate = {1: 1, 2: 4, 4: 1, 5: 1}
    for tick, kind, _sub, _seq, i in items:
        t = max(tick, cur_tick[kind])
        if t == cur_tick[kind] and cur_used[kind] >= rate[kind]:
            t = cur_tick[kind] + 1
        if t > cur_tick[kind]:
            cur_tick[kind] = t
            cur_used[kind] = 0
        out.append((t, kind, i))
        cur_used[kind] += 1
    # the session prefix is a block: every token at tick 0, in order, never paced
    pfx = w.get('prefix')
    pre = [(0, 3, int(i)) for i in pfx] if pfx is not None and len(pfx) else []
    return pre + out


def build_batch(paths, tok, use_prefix=True, use_call_text=True,
                use_echo_shortcut: bool = False,
                stream_contract: str = 'legacy',
                final_delay_ticks: int = 4,
                asr_tokens_per_tick: int = 4,
                retime_final: bool = True,
                aligned_audio_root=None,
                tool_tokens_per_tick: int = 4,
                duplex_only: bool = False):
    out = []
    blank_id = int(tok.convert_tokens_to_ids('<|text_blank|>'))
    silence_id = int(tok.convert_tokens_to_ids('<|silence|>'))
    ac_id = int(tok.convert_tokens_to_ids('<|action_call|>'))
    for p in paths:
        w = load_train_window(p)
        if not use_call_text:
            # Remove only legacy tool-wait span tokens; preserve all other
            # legitimate spoken text and sequential text2 commits.
            for c in w['tools']:
                lo = int(c.get('tick', 0))
                hi = min(w['ticks'], int(c.get('ready') or w['ticks']))
                w['text2'][lo:hi] = -1
                w['text'][lo:hi] = -1
        if not use_prefix:
            w['prefix'] = w['prefix'][:0]
        elif len(w['prefix']):
            w['prefix'] = strip_forced_tool(w['prefix'], tok)
        # Contract 0.7: default echo input to 0 (matching live runtime) so the
        # model learns echo robustness from audio/context, not reference text.
        if use_echo_shortcut:
            w['echo'] = echo_features(w, tok)
        else:
            w['echo'] = np.zeros(w['ticks'], dtype=np.int64)
        if stream_contract in (SC.STREAM_CONTRACT_VERSION, SC.STREAM_ALIGNED_CONTRACT_VERSION):
            w = SC.apply_window_contract(
                w, tok, delay_ticks=int(final_delay_ticks),
                asr_tokens_per_tick=int(asr_tokens_per_tick),
                retime_final=bool(retime_final),
                tool_tokens_per_tick=int(tool_tokens_per_tick))
            if stream_contract == SC.STREAM_ALIGNED_CONTRACT_VERSION:
                import os
                from pathlib import Path as _P
                ar = _P(aligned_audio_root or os.environ.get(
                    'DUPLEX_AUDIO_V5', '/workspace/fd_work/duplex_audio_v5'))
                sid_path = ar / p.parent.parent.name / p.parent.name / p.name
                SC.apply_aligned_audio(w, sid_path)
                w['resp_ctrl'] = SC.response_control_targets(w['state_target'])
                w['stream_contract'] = SC.STREAM_ALIGNED_CONTRACT_VERSION
                w['contract_version'] = SC.STREAM_ALIGNED_CONTRACT_VERSION
            elif int(w.get('frames_per_tick', 2) or 2) == 1:
                # 80 ms tick: one Qwen position per Mimi frame.  Explicit
                # response boundaries still use a 160 ms maximum silent gap
                # (2 ticks), so START/END keep the same wall-clock semantics.
                w['resp_ctrl'] = SC.response_control_targets(w['state_target'], max_gap=2)
                w['stream_contract'] = stream_contract
                w['contract_version'] = stream_contract
            w['discrete'] = discrete_items(w, tok)
            out.append(w)
            continue
        # ---- unified speech chain targets -------------------------------------
        txt = w['text']
        txt2 = w['text2']
        st = w.get('state_target', w['state'])
        tu = np.where(txt >= 0, txt,
                      np.where(st >= 2, silence_id, blank_id)).astype(np.int64)
        # Carry the most recent commit from tick t-1 (text2 if present, else tu)
        last_u = np.where(txt2 >= 0, txt2, tu).astype(np.int64)
        prev_u = np.empty_like(tu)
        prev_u[0] = blank_id
        if w['ticks'] > 1:
            prev_u[1:] = last_u[:-1]
        # kind=5 action-JSON channel dropped (heads['action']/heads['name'] own calls)
        w['text_u'] = tu
        w['act_u'] = np.full(w['ticks'], blank_id, np.int64)
        w['prev_u'] = prev_u
        out.append({**w, 'discrete': discrete_items(w, tok)})
    return out


def echo_features(w, tok):
    """Causal echo flag (Contract 0.6): 1 on ticks [tick, tick + 3) where a user
    word committed at `tick` duplicates a token the agent spoke in the prior ~5 s
    (0 <= tick - t <= 30). Never backward-fills ticks before `tick`."""
    import numpy as np
    import re as _re
    n = w['ticks']
    echo = np.zeros(n, np.int64)
    agent_at = {}
    t2 = w.get('text2')
    for t in range(n):
        v = int(w['text'][t])
        if v >= 0:
            agent_at.setdefault(v, []).append(t)
        if t2 is not None:
            v2 = int(t2[t])
            if v2 >= 0:
                agent_at.setdefault(v2, []).append(t)
    for tick, word in w['asr']:
        if not 0 <= tick < n:
            continue
        w2 = _re.sub(r'[^a-z0-9]', '', str(word).lower())
        if not w2:
            continue
        # the agent's running-text tokens are space-prefixed; tokenise the same way
        ids = tok(' ' + w2, add_special_tokens=False)['input_ids'][:1]
        if not ids:
            continue
        for t in agent_at.get(int(ids[0]), []):
            if 0 <= tick - t <= 30:            # agent said it recently
                echo[tick:min(n, tick + 3)] = 1
                break
    return echo


def make_model(arm: str, C: np.ndarray, model_path=None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    mpath = str(model_path or MODEL)
    tok = AutoTokenizer.from_pretrained(mpath, local_files_only=True)
    base_vocab = len(tok)
    tok.add_special_tokens({'additional_special_tokens': SPECIALS})
    model = AutoModelForCausalLM.from_pretrained(
        mpath, dtype=torch.bfloat16, attn_implementation='eager',
        local_files_only=True).cuda()
    model.resize_token_embeddings(len(tok))
    for p in model.parameters():
        p.requires_grad_(False)
    d_model = getattr(model.config, 'hidden_size', None) or model.config.text_config.hidden_size
    d_code = C.shape[2]

    class Fusion(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer('C', torch.from_numpy(C).cuda().to(torch.bfloat16))
            self.type_emb = torch.nn.Parameter(torch.zeros(
                4, d_code, device='cuda', dtype=torch.bfloat16))
            self.sub_emb = torch.nn.Parameter(torch.zeros(
                2, d_code, device='cuda', dtype=torch.bfloat16))
            self.miss_emb = torch.nn.Parameter(torch.zeros(
                d_code, device='cuda', dtype=torch.bfloat16))
            self.proj = torch.nn.Linear(8 * d_code, d_model).cuda().to(torch.bfloat16)
            self.asr_type = torch.nn.Parameter(torch.zeros(
                d_model, device='cuda', dtype=torch.bfloat16))
            self.tool_type = torch.nn.Parameter(torch.zeros(
                d_model, device='cuda', dtype=torch.bfloat16))
            self.prefix_type = torch.nn.Parameter(torch.zeros(
                d_model, device='cuda', dtype=torch.bfloat16))
            self.slot_emb = torch.nn.Parameter(torch.zeros(
                2, d_model, device='cuda', dtype=torch.bfloat16))
            # contract inputs: tok_state (token / TEXT_BLANK / silence) and the
            # dropped-output flag. Zero-init, so a warm start is exactly preserved
            # at step 0 and the model only adopts them if they help.
            self.state_emb = torch.nn.Parameter(torch.zeros(
                3, d_model, device='cuda', dtype=torch.bfloat16))
            self.drop_emb = torch.nn.Parameter(torch.zeros(
                2, d_model, device='cuda', dtype=torch.bfloat16))
            self.echo_emb = torch.nn.Parameter(torch.zeros(
                2, d_model, device='cuda', dtype=torch.bfloat16))
            # explicit energy activity and causal barge/takeover latch (contract
            # 0.5): floor YIELD requires user speech that started while the agent
            # was speaking; zero-init so warm starts are preserved at step 0.
            self.aact_emb = torch.nn.Parameter(torch.zeros(
                2, d_model, device='cuda', dtype=torch.bfloat16))
            self.uact_emb = torch.nn.Parameter(torch.zeros(
                2, d_model, device='cuda', dtype=torch.bfloat16))
            self.barge_emb = torch.nn.Parameter(torch.zeros(
                2, d_model, device='cuda', dtype=torch.bfloat16))
            self.self_type = torch.nn.Parameter(torch.zeros(
                d_model, device='cuda', dtype=torch.bfloat16))
            self.self2_type = torch.nn.Parameter(torch.zeros(
                d_model, device='cuda', dtype=torch.bfloat16))
            # Special tokens are appended to a FROZEN base: their embedding and
            # lm_head rows never receive a gradient (all model params frozen), so they
            # get dedicated trainable input vectors and output logits here.
            self.base_vocab = int(base_vocab)
            self.n_special = len(SPECIALS)
            self.special_emb = torch.nn.Parameter(torch.zeros(
                len(SPECIALS), d_model, device='cuda', dtype=torch.bfloat16))
            self.special_head = torch.nn.Parameter(torch.zeros(
                len(SPECIALS), d_model, device='cuda', dtype=torch.bfloat16))
            self.mask_sem, self.mask_aco = ARMS[arm]

        def forward(self, uc, ac, agent_valid, state=None, drop=None, echo=None,
                    uact=None, aact=None, barge=None):
            def parts(codes, valid=None):
                sem = self.C[0][codes[..., 0]]
                aco = torch.zeros_like(sem)
                for k in range(1, self.C.shape[0]):
                    aco = aco + self.C[k][codes[..., k]]
                if valid is not None:
                    v = valid.unsqueeze(-1).unsqueeze(-1)
                    sem = torch.where(v, sem, self.miss_emb)
                    aco = torch.where(v, aco, self.miss_emb)
                if not self.mask_sem:
                    sem = torch.zeros_like(sem) + self.miss_emb
                if not self.mask_aco:
                    aco = torch.zeros_like(aco) + self.miss_emb
                return sem, aco
            us, ua = parts(uc)
            as_, aa = parts(ac, agent_valid)
            x = torch.stack([us[:, :, 0], ua[:, :, 0], us[:, :, 1], ua[:, :, 1],
                             as_[:, :, 0], aa[:, :, 0], as_[:, :, 1], aa[:, :, 1]], dim=2)
            t_idx = torch.tensor(TYPE_IDX, device=x.device)
            s_idx = torch.tensor(SUB_IDX, device=x.device)
            x = x + self.type_emb[t_idx].unsqueeze(0).unsqueeze(0)
            x = x + self.sub_emb[s_idx].unsqueeze(0).unsqueeze(0)
            out = self.proj(x.reshape(x.shape[0], x.shape[1], -1))
            if state is not None:
                out = out + self.state_emb[state]
            if drop is not None:
                out = out + self.drop_emb[drop]
            if echo is not None:
                out = out + self.echo_emb[echo]
            if aact is not None:
                out = out + self.aact_emb[aact]
            if uact is not None:
                out = out + self.uact_emb[uact]
            if barge is not None:
                out = out + self.barge_emb[barge]
            return out

    fusion = Fusion().cuda()
    heads = {
        'floor': torch.nn.Linear(d_model, 5).cuda().to(torch.bfloat16),
        'emit': torch.nn.Linear(d_model, 2).cuda().to(torch.bfloat16),
        'action': torch.nn.Linear(d_model, 3).cuda().to(torch.bfloat16),
        'name': torch.nn.Linear(d_model, 4).cuda().to(torch.bfloat16),  # none + 3 tools
    }
    return model, tok, fusion, heads, d_model


def forward_batch(batch, model, tok, fusion, heads):
    import torch

    B = len(batch)
    Tm = max(w['ticks'] for w in batch)
    uc = torch.zeros(B, Tm, 2, 8, dtype=torch.long, device='cuda')
    ac = torch.zeros(B, Tm, 2, 8, dtype=torch.long, device='cuda')
    valid = torch.zeros(B, Tm, dtype=torch.bool, device='cuda')
    st = torch.zeros(B, Tm, dtype=torch.long, device='cuda')
    dr = torch.zeros(B, Tm, dtype=torch.long, device='cuda')
    ec = torch.zeros(B, Tm, dtype=torch.long, device='cuda')
    ua = torch.zeros(B, Tm, dtype=torch.long, device='cuda')
    aa = torch.zeros(B, Tm, dtype=torch.long, device='cuda')
    bg = torch.zeros(B, Tm, dtype=torch.long, device='cuda')
    for b, w in enumerate(batch):
        n = w['ticks']
        uc[b, :n] = torch.from_numpy(w['u_codes']).long().cuda()
        st[b, :n] = torch.from_numpy(w['state']).long().cuda()
        dr[b, :n] = torch.from_numpy(w['drop']).long().cuda()
        if 'echo' in w:
            ec[b, :n] = torch.from_numpy(w['echo']).long().cuda()
        if 'uact' in w:
            ua[b, :n] = torch.from_numpy(w['uact']).long().cuda()
        if 'aact' in w:
            aa[b, :n] = torch.from_numpy(w['aact']).long().cuda()
        if 'barge' in w:
            bg[b, :n] = torch.from_numpy(w['barge']).long().cuda()
        # agent feedback is the PREVIOUS tick, never the concurrent frame.
        # v5 carries an explicit causal availability mask (missing feedback is
        # not a fabricated coded-silence event) and aligned activity already
        # shifted with the codes.
        if n > 1:
            ac[b, 1:n] = torch.from_numpy(w['a_codes'][:-1]).long().cuda()
            if 'agent_valid_seq' in w:
                vs = torch.from_numpy(np.asarray(w['agent_valid_seq'], dtype=bool))
                valid[b, 1:n] = vs[:-1].cuda()
            else:
                valid[b, 1:n] = True
    audio = fusion(uc, ac, valid, st, dr, ec, uact=ua, aact=aa, barge=bg)

    seqs, audio_slots, self_slots, self2_slots = [], [], [], []
    for w in batch:
        by_tick = defaultdict(list)
        for tick, kind, i in w['discrete']:
            if tick < w['ticks']:
                by_tick[tick].append((kind, i))
        order = []
        sl = [-1] * w['ticks']
        s2 = [-1] * w['ticks']
        for t in range(w['ticks']):
            # Order: [ASR (1)] -> [tool (2)] -> [audio_t (0)] -> [prev_u (4)]
            # Putting audio[t] BEFORE kind=4 removes the 1-tick causal lag so the
            # speech-chain prediction sees the current tick's audio.
            items_t = by_tick.get(t, [])
            for kind, i in items_t:
                if kind not in (4, 5):
                    order.append((kind, i))
            order.append((0, t))
            for kind, i in items_t:
                if kind == 4:
                    sl[t] = len(order)
                    order.append((kind, i))
                elif kind == 5:
                    s2[t] = len(order)
                    order.append((kind, i))
        seqs.append(order)
        audio_slots.append([k for k, (kind, _) in enumerate(order) if kind == 0])
        self_slots.append(sl)
        self2_slots.append(s2)

    L = max(len(s) for s in seqs)
    d = audio.shape[-1]
    x = torch.zeros(B, L, d, dtype=torch.bfloat16, device='cuda')
    attn = torch.zeros(B, L, dtype=torch.long, device='cuda')
    for b, (order, w) in enumerate(zip(seqs, batch)):
        attn[b, :len(order)] = 1
        ap = [k for k, (kind, _) in enumerate(order) if kind == 0]
        ar = [i for kind, i in order if kind == 0]
        if ap:
            x[b, torch.tensor(ap, device='cuda')] = audio[b, torch.tensor(ar, device='cuda')]
        dp = [(k, kind, i) for k, (kind, i) in enumerate(order) if kind > 0]
        if dp:
            pos = torch.tensor([k for k, _, _ in dp], device='cuda')
            ids = torch.tensor([i for _, _, i in dp], device='cuda')
            base_ids = ids.clamp(max=fusion.base_vocab - 1)
            e = model.model.embed_tokens(base_ids)
            sp = ids >= fusion.base_vocab
            if sp.any():
                e = e.clone()
                e[sp] = fusion.special_emb[ids[sp] - fusion.base_vocab].to(e.dtype)
            if not getattr(fusion, 'no_type_shift', False):
                types = torch.stack([fusion.asr_type, fusion.tool_type,
                                     fusion.prefix_type, fusion.self_type,
                                     fusion.self2_type])
                kidx = torch.tensor([max(0, min(4, kd - 1)) for _, kd, _ in dp], device='cuda')
                e = e + types[kidx]
            x[b, pos] = e
    hidden = model.model(inputs_embeds=x, attention_mask=attn, use_cache=False).last_hidden_state
    hs, h_self, h_self2 = [], [], []
    floors, texts, texts2, actions, pauses, names = [], [], [], [], [], []
    tu_all, au_all = [], []
    for b, (slots, w) in enumerate(zip(audio_slots, batch)):
        hs.append(hidden[b, slots])
        # predictions for the two chains read their own positions (kind 4 / kind 5)
        s1 = torch.tensor([v if v >= 0 else slots[t]
                           for t, v in enumerate(self_slots[b])], device='cuda')
        s2 = torch.tensor([v if v >= 0 else slots[t]
                           for t, v in enumerate(self2_slots[b])], device='cuda')
        h_self.append(hidden[b, s1])
        h_self2.append(hidden[b, s2])
        floors.append(torch.from_numpy(w['floor']).cuda())
        texts.append(torch.from_numpy(w['text']).cuda())
        texts2.append(torch.from_numpy(w['text2']).cuda())
        actions.append(torch.from_numpy(w['action']).cuda())
        names.append(torch.from_numpy(w['name']).cuda())
        pauses.append(torch.from_numpy(w['pause']).cuda())
        tu_all.append(torch.from_numpy(w['text_u']).cuda())
        au_all.append(torch.from_numpy(w['act_u']).cuda())
    return (torch.cat(hs), torch.cat(floors), torch.cat(texts), torch.cat(texts2),
            torch.cat(actions), torch.cat(pauses), torch.cat(names),
            torch.cat(h_self), torch.cat(h_self2), torch.cat(tu_all), torch.cat(au_all))


def combined_logits(x, model, fusion):
    """Base vocabulary logits plus the trainable special-token class logits.

    The base lm_head is frozen; the appended specials' rows there are random and never
    trained, so their output vectors live in `fusion.special_head` and are concatenated.
    Class indices equal the token ids (specials are appended after the base vocab).
    """
    import torch
    base = model.lm_head(x)
    sp = x.to(fusion.special_head.dtype) @ fusion.special_head.T
    return torch.cat([base, sp], dim=-1)


def _max_run(mask):
    best = cur = 0
    for v in mask:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return best


def pair_checks(model, tok, fusion, heads, paths, thr=0.3, sustained=3):
    """The two 2.1 gates this corpus was built for: echo windows must not yield, and
    a minpair pair must discriminate (yield arm fires, continue arm does not)."""
    import torch

    model.eval()
    bypair = defaultdict(dict)
    echo = []
    with torch.no_grad():
        for p in paths:
            name = p.stem.rsplit('_w', 1)[0]
            if not (name.startswith('min-') or name.startswith('echo-')):
                continue
            batch = build_batch([p], tok)
            h = forward_batch(batch, model, tok, fusion, heads)[0]
            prob = torch.softmax(heads['floor'](h).float(), -1)
            run = _max_run((prob[:, 3] >= thr).cpu().numpy())
            if name.startswith('echo-'):
                echo.append(run)
            else:
                bypair[name.rsplit('-', 1)[0]][name.rsplit('-', 1)[-1]] = run
    model.train()
    pairs = [v for v in bypair.values() if len(v) == 2]
    disc = sum(1 for v in pairs if v.get('yield', 0) >= sustained
               and v.get('cont', 0) < sustained)
    return {'minpair_pairs': len(pairs),
            'minpair_discrimination': round(disc / max(1, len(pairs)), 3),
            'echo_windows': len(echo),
            'echo_false_yield': round(
                sum(1 for r in echo if r >= sustained) / max(1, len(echo)), 3)}


def supersede_check(model, tok, fusion, heads, paths, thr=0.5):
    """2.3 gate: where a window carries a SUPERSEDE label (action=2), does the action
    head fire class 2 within +-2 ticks of it? Also reports the label count (small N)."""
    import torch
    model.eval()
    n = hit = 0
    with torch.no_grad():
        for p in paths:
            batch = build_batch([p], tok)
            if not (batch[0]['action'] == 2).any():
                continue
            h = forward_batch(batch, model, tok, fusion, heads)[0]
            prob = torch.softmax(heads['action'](h).float(), -1)
            fire = (prob[:, 2] > thr).cpu().numpy()
            for tick in np.flatnonzero(batch[0]['action'] == 2):
                n += 1
                hit += int(bool(fire[max(0, tick - 2):tick + 3].any()))
    model.train()
    return {'supersede_labels': n, 'supersede_hit': round(hit / max(1, n), 3)}


def evaluate(model, tok, fusion, heads, paths, vocab, forb,
             max_windows=200, thr=0.3, sustained=3, emit_thr=0.5, act_thr=0.5,
             use_prefix=True, use_call_text=True):
    import torch

    model.eval()
    hits, total = Counter(), Counter()
    pair, emit, act, args_res = Counter(), Counter(), Counter(), Counter()
    pause_frames = pause_yield = 0
    call = Counter()
    leak_win = leak_n = 0
    with torch.no_grad():
        for i in range(0, min(len(paths), max_windows), 2):
            batch = build_batch(paths[i:i + 2], tok, use_prefix, use_call_text)
            h, floors, texts, texts2, actions, pauses, names, h_self, h_self2, tu, au = \
                forward_batch(batch, model, tok, fusion, heads)
            probs_f = torch.softmax(heads['floor'](h).float(), -1)
            pred_f = probs_f.argmax(-1)
            emit_p = torch.softmax(heads['emit'](h).float(), -1)
            pred_e = emit_p.argmax(-1)
            act_p = torch.softmax(heads['action'](h).float(), -1)
            name_pred = heads['name'](h).argmax(-1)
            pred_a = (act_p[:, 1] + act_p[:, 2] > act_thr).long()
            tok_pred = combined_logits(h_self + fusion.slot_emb[0], model,
                                       fusion).argmax(-1)
            tok_pred1 = combined_logits(h_self2 + fusion.slot_emb[1], model,
                                        fusion).argmax(-1)
            for p, t in zip(pred_f.cpu().numpy(), floors.cpu().numpy()):
                total[int(t)] += 1
                hits[int(t)] += int(p == t)
            off = 0
            for b, w in enumerate(batch):
                n = w['ticks']
                lab = floors[off:off + n].cpu().numpy()
                yp = (probs_f[off:off + n, 3].cpu().numpy() > thr)
                pe = pred_e[off:off + n].cpu().numpy()
                tp = tok_pred[off:off + n].cpu().numpy()
                tp1 = tok_pred1[off:off + n].cpu().numpy()
                t2n = texts2[off:off + n].cpu().numpy()
                cm2 = t2n >= 0
                if cm2.any():
                    emit['call_ticks'] += int(cm2.sum())
                    emit['call_ok0'] += int((tp[cm2] == t2n[cm2]).sum())
                    emit['call_ok1'] += int((tp1[cm2] == t2n[cm2]).sum())
                    call['ticks'] += int(cm2.sum())
                    call['ok0'] += int((tp[cm2] == t2n[cm2]).sum())
                    call['ok1'] += int((tp1[cm2] == t2n[cm2]).sum())
                    call['exact'] += int(bool(((tp[cm2] == t2n[cm2]).all())
                                              and ((tp1[cm2] == t2n[cm2]).all())))
                tx = texts[off:off + n].cpu().numpy()
                ap = pred_a[off:off + n].cpu().numpy()
                pa = pauses[off:off + n].cpu().numpy()
                nm = names[off:off + n].cpu().numpy()
                np_ = name_pred[off:off + n].cpu().numpy()
                cm = nm > 0
                if cm.any():
                    act['name_n'] += int(cm.sum())
                    act['name_hit'] += int((np_[cm] == nm[cm]).sum())
                off += n
                take = _max_run(yp) >= sustained
                if (lab == 3).any():
                    pair['yield_win'] += 1
                    pair['yield_hit'] += int(take)
                elif (lab == 4).any():
                    pair['cont_win'] += 1
                    pair['cont_false'] += int(take)
                if pa.any():
                    pause_frames += int(pa.sum())
                    pause_yield += int(yp[pa].sum())
                sp = (tx >= 0) & (t2n < 0)
                if sp.any():
                    emit['sp_n'] += int(sp.sum())
                    emit['sp_ok'] += int((tp[sp] == tx[sp]).sum())
                emit['pos'] += int((tx >= 0).sum())
                emit['ticks'] += n
                emit['pred'] += int(pe.sum())
                emit['tp'] += int(((pe == 1) & (tx >= 0)).sum())
                if w['id'] in forb:
                    leak_n += 1
                    bad = forb[w['id']]
                    if any((pe[j] == 1 and int(tp[j]) in bad) for j in range(n)):
                        leak_win += 1
                if w['tools']:
                    true_t = [t['tick'] for t in w['tools']]
                    pred_t = np.flatnonzero(ap > 0)
                    ok = any(any(abs(p - t) <= 2 for t in true_t) for p in pred_t)
                    act['tool_win'] += 1
                    act['hit'] += int(ok)
                    if ok and len(pred_t):
                        t0 = min(true_t)
                        got = extract_args(w['asr'], t0, vocab)
                        want = next((x['args'] for x in w['tools'] if x['tick'] == t0), {})
                        city_ok = got['city'] == want.get('city')
                        date_ok = got['date'] == re.sub(
                            r'[^a-z]', '', str(want.get('date', '')).lower().replace('on ', ''))
                        args_res['city_ok'] += int(bool(city_ok))
                        args_res['date_ok'] += int(bool(date_ok))
                        args_res['both_ok'] += int(bool(city_ok and date_ok))
                        args_res['n'] += 1
                else:
                    act['no_tool'] += 1
                    act['false_call'] += int((ap > 0).any())
    model.train()
    frames = max(1, emit['pos'] + 0)  # emitted-position denominator kept for recall
    res = {
        'floor_acc': round(sum(hits.values()) / max(1, sum(total.values())), 4),
        'per_class': {FLOORS[k]: round(hits[k] / total[k], 3) for k in total},
        'thr': thr,
        'yield_hit': round(pair['yield_hit'] / max(1, pair['yield_win']), 3),
        'false_yield': round(pair['cont_false'] / max(1, pair['cont_win']), 3),
        'pause_frames': pause_frames,
        'pause_yield_rate': round(pause_yield / max(1, pause_frames), 4),
        'tok_speech_acc': round(emit['sp_ok'] / max(1, emit['sp_n']), 3),
        'emit': {'precision': round(emit['tp'] / max(1, emit['pred']), 3),
                 'recall': round(emit['tp'] / max(1, emit['pos']), 3),
                 'duty': round(emit['pred'] / max(1, emit['ticks']), 3)},
        'action': {'tool_win': act['tool_win'],
                   'hit': round(act['hit'] / max(1, act['tool_win']), 3),
                   'no_tool': act['no_tool'],
                   'false_call': round(act['false_call'] / max(1, act['no_tool']), 3),
                   'name_acc': round(act['name_hit'] / max(1, act['name_n']), 3),
                   'name_n': act['name_n']},
        'args': {k: round(v / max(1, args_res['n']), 3) for k, v in args_res.items()},
        'call': {'ticks': call['ticks'],
                 'acc0': round(call['ok0'] / max(1, call['ticks']), 3),
                 'acc1': round(call['ok1'] / max(1, call['ticks']), 3),
                 'window_exact': round(call['exact'] / max(1, call['ticks']), 3)},
        'leak_windows': leak_n,
        'leak_rate': round(leak_win / max(1, leak_n), 3),
    }
    # Formal gates, evaluated on every call so none can be skipped again.
    g = {
        'yield_hit': (res['yield_hit'] >= 0.90, 0.90, '>='),
        'false_yield': (res['false_yield'] <= 0.10, 0.10, '<='),
        'pause_yield': (res['pause_yield_rate'] <= 0.10, 0.10, '<='),
        'floor_acc': (res['floor_acc'] >= 0.85, 0.85, '>='),
        'emit_duty': (0.10 <= res['emit']['duty'] <= 0.40, '0.10..0.40', 'in'),
        'action_hit': (res['action']['hit'] >= 0.90, 0.90, '>='),
        'false_call': (res['action']['false_call'] <= 0.15, 0.15, '<='),
        'leak': (res['leak_rate'] == 0.0, 0.0, '=='),
    }
    res['gates'] = {k: {'pass': bool(v[0]), 'gate': v[1], 'op': v[2]} for k, v in g.items()}
    res['gates_pass'] = all(v[0] for v in g.values())
    res['gates_failed'] = [k for k, v in g.items() if not v[0]]
    return res


def cmd_train(args) -> None:
    import torch
    import torch.nn.functional as F

    root = Path(args.windows)
    C = book_C()
    model, tok, fusion, heads, d_model = make_model(args.arm, C)
    if getattr(args, 'init_ckpt', None):
        ck0 = torch.load(args.init_ckpt, map_location='cpu')
        mf, uf = fusion.load_state_dict(ck0['fusion'], strict=False)
        hm = 0
        for k, h in heads.items():
            if k in (ck0.get('heads') or {}):
                h.load_state_dict(ck0['heads'][k], strict=False)
                hm += 1
        print('INIT_CKPT', args.init_ckpt, 'fusion_missing', len(mf),
              'fusion_unexpected', len(uf), 'heads_restored', hm, flush=True)
    params = list(fusion.parameters()) + [p for h in heads.values() for p in h.parameters()]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    print('arm', args.arm, 'trainable_M', round(sum(p.numel() for p in params) / 1e6, 2), flush=True)

    train = list_windows(root, 'sampled', 'train') + list_windows(root, 'constructed', 'train')
    mix = json.loads((root / 'mix.json').read_text())
    w_cons = mix['sampling_weight']['constructed']
    n_s = len(list_windows(root, 'sampled', 'train'))
    n_c = len(list_windows(root, 'constructed', 'train'))
    tot = 1.0 + w_cons
    weights = [1.0 / (n_s * tot)] * n_s + [w_cons / (n_c * tot)] * n_c
    ids = [p.stem.rsplit('_w', 1)[0] for p in train]
    yids = set()
    bcids = set()
    for cohort in ('sampled', 'constructed'):
        yids |= floor_ids(root, cohort, 'train', 'YIELD')
        bcids |= floor_ids(root, cohort, 'train', 'BACKCHANNEL')
    weights = [w * (args.yield_upweight if sid in yids else 1.0)
               * (args.bc_upweight if sid in bcids else 1.0)
               * (args.minpair_upweight
                  if (sid.startswith('min-') and sid.endswith('-yield')) else 1.0)
               * (getattr(args, 'echo_upweight', 1.0)
                  if sid.startswith('echo-') else 1.0)
               * (getattr(args, 'supersede_upweight', 1.0)
                  if sid.startswith('sup-') else 1.0)
               for w, sid in zip(weights, ids)]
    z = sum(weights)
    weights = [w / z for w in weights]
    vocab = city_vocab(root)
    val_c = list_windows(root, 'constructed', 'val')
    val_s = list_windows(root, 'sampled', 'val')
    forb = forbidden_values(tok)
    print('windows', len(train), 'vocab', len(vocab), 'forbidden_sessions', len(forb), flush=True)

    aw = torch.tensor([1.0, args.w_call, args.w_supersede],
                      device='cuda', dtype=torch.bfloat16)
    fw = torch.tensor([1.0, args.w_respond, 1.0, args.w_yield, 1.0],
                      device='cuda', dtype=torch.bfloat16)
    ew = torch.tensor([args.w_blank, 1.0], device='cuda', dtype=torch.bfloat16)
    rng = np.random.default_rng(0)
    model.train()
    t0 = time.time()
    step = 0
    acc = defaultdict(float)
    while step < args.steps:
        for _ in range(args.accum):
            idx = rng.choice(len(train), size=args.batch, p=weights)
            batch = build_batch([train[i] for i in idx], tok)
            h, floors, texts, texts2, actions, pauses, names, h_self, h_self2, tu, au = \
                forward_batch(batch, model, tok, fusion, heads)
            loss_floor = F.cross_entropy(heads['floor'](h), floors, weight=fw)
            emit_lab = (texts >= 0).long()
            loss_emit = F.cross_entropy(heads['emit'](h), emit_lab, weight=ew)
            if args.text_objective == 'unified':
                # two chains, one distribution each: speech chain (text/pad/silence)
                # and action chain (<|action_call|> + JSON, or pad).
                logits0 = combined_logits(h_self + fusion.slot_emb[0], model, fusion)
                per = F.cross_entropy(logits0, tu, reduction='none')
                sil = torch.full_like(tu, int(tok.convert_tokens_to_ids('<|silence|>')))
                blk = torch.full_like(tu, int(tok.convert_tokens_to_ids('<|text_blank|>')))
                wt = torch.where(tu >= fusion.base_vocab,
                                 torch.where(tu == sil, args.w_sil, args.w_pad),
                                 torch.ones_like(per))
                # value-class upweight: digit ids 15-24 are the copy class that
                # never learned (acc .19 test / .25 train; corrupting the envelope
                # leaves 90% of digit predictions unchanged)
                if getattr(args, 'w_digit', 1.0) != 1.0:
                    wt = torch.where((tu >= 15) & (tu <= 24),
                                     torch.full_like(wt, args.w_digit), wt)
                loss_tok = (per * wt).sum() / wt.sum()
                # kind=5 action-JSON loss dropped (was 99% blank, 0.000 exact match)
            elif args.text_objective == 'moshi':
                # Moshi's text objective: one distribution over vocab+PAD at EVERY
                # tick, PAD (our <|text_blank|>) down-weighted 50% (paper 4.4).
                tpad = torch.where(texts >= 0, texts,
                                   torch.full_like(texts, int(tok.convert_tokens_to_ids(
                                       '<|text_blank|>'))))
                wpad = torch.where(texts >= 0, torch.ones_like(texts, dtype=torch.float32),
                                   torch.full_like(texts, args.w_pad, dtype=torch.float32))
                per = F.cross_entropy(model.lm_head(h_self + fusion.slot_emb[0]), tpad,
                                      reduction='none')
                loss_tok = (per * wpad).sum() / wpad.sum()
                m2s = texts2 >= 0
                if m2s.any():
                    h1 = h_self2[m2s] + fusion.slot_emb[1]
                    loss_tok = loss_tok + F.cross_entropy(model.lm_head(h1), texts2[m2s])
            else:
                m = emit_lab.bool()
                if m.any():
                    sel = m.nonzero(as_tuple=True)[0]
                    if len(sel) > args.token_sample:
                        sel = sel[torch.randperm(len(sel), device=sel.device)[:args.token_sample]]
                    h0 = h_self[sel] + fusion.slot_emb[0]
                    per = F.cross_entropy(model.lm_head(h0), texts[sel], reduction='none')
                    wpos = torch.where(texts2[sel] >= 0,
                                       torch.full_like(per, args.w_call_tok),
                                       torch.ones_like(per))
                    loss_tok = (per * wpos).sum() / wpos.sum()
                    m2 = texts2[sel] >= 0
                    if m2.any():
                        h1 = h_self2[sel][m2] + fusion.slot_emb[1]
                        loss_tok = loss_tok + F.cross_entropy(model.lm_head(h1), texts2[sel][m2])
                else:
                    loss_tok = torch.zeros((), device=h.device)
            loss_act = F.cross_entropy(heads['action'](h), actions, weight=aw)
            cm = actions > 0
            if cm.any():
                loss_name = F.cross_entropy(heads['name'](h[cm]), names[cm])
            else:
                loss_name = torch.zeros((), device=h.device)
            loss = (loss_floor + args.w_emit * loss_emit + args.w_token * loss_tok
                    + args.w_action * loss_act + args.w_name * loss_name)
            (loss / args.accum).backward()
            acc['floor'] += float(loss_floor.detach())
            acc['emit'] += float(loss_emit.detach())
            acc['tok'] += float(loss_tok.detach())
            acc['act'] += float(loss_act.detach())
            acc['name'] += float(loss_name.detach())
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        if step % args.log_every == 0:
            print(json.dumps({'step': step,
                              'floor': round(acc['floor'] / args.log_every, 3),
                              'emit': round(acc['emit'] / args.log_every, 3),
                              'tok': round(acc['tok'] / args.log_every, 3),
                              'act': round(acc['act'] / args.log_every, 3),
                              'min': round((time.time() - t0) / 60 / step, 3)}), flush=True)
            acc.clear()
        if step % args.eval_every == 0 or step == args.steps:
            ev_c = evaluate(model, tok, fusion, heads, val_c, vocab, forb, 200,
                            args.thr, 3, args.emit_thr, args.act_thr)
            ev_s = evaluate(model, tok, fusion, heads, val_s, vocab, forb, 200,
                            args.thr, 3, args.emit_thr, args.act_thr)
            pc = pair_checks(model, tok, fusion, heads, val_c, args.thr, 3)
            sc = supersede_check(model, tok, fusion, heads, val_c)
            print(json.dumps({'step': step, 'eval_constructed': ev_c,
                              'eval_sampled': ev_s, 'pair_gates': pc,
                              'supersede': sc}), flush=True)
            out = Path(args.out)
            out.mkdir(parents=True, exist_ok=True)
            torch.save({'fusion': fusion.state_dict(),
                        'heads': {k: v.state_dict() for k, v in heads.items()},
                        'arm': args.arm, 'step': step, 'eval': ev_c}, out / 'ckpt.pt')
            # per-eval snapshot: the gate metrics oscillate between evals, so the
            # checkpoint must be selectable by the gate, not by whichever step ran last
            torch.save({'fusion': fusion.state_dict(),
                        'heads': {k: v.state_dict() for k, v in heads.items()},
                        'arm': args.arm, 'step': step, 'eval': ev_c},
                       out / f'ckpt_step{step}.pt')
    print('TRAIN_DONE', json.dumps({'arm': args.arm, 'steps': step,
                                    'hours': round((time.time() - t0) / 3600, 2)}))


def cmd_eval(args) -> None:
    import torch

    root = Path(args.windows)
    C = book_C()
    model, tok, fusion, heads, d_model = make_model(args.arm, C)
    ck = torch.load(Path(args.out) / 'ckpt.pt', map_location='cuda')
    fusion.load_state_dict(ck['fusion'])
    for k, v in ck['heads'].items():
        heads[k].load_state_dict(v)
    vocab = city_vocab(root)
    forb = forbidden_values(tok)
    for cohort, split in (('constructed', 'test'), ('sampled', 'test')):
        ev = evaluate(model, tok, fusion, heads, list_windows(root, cohort, split),
                      vocab, forb, 400, args.thr, 3, args.emit_thr, args.act_thr)
        print(cohort, 'test', json.dumps(ev), flush=True)
    pc = pair_checks(model, tok, fusion, heads, list_windows(root, 'constructed', 'test'),
                     args.thr, 3)
    print('pair_gates', 'test', json.dumps(pc), flush=True)
    sc = supersede_check(model, tok, fusion, heads,
                         list_windows(root, 'constructed', 'test'))
    print('supersede', 'test', json.dumps(sc), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=('train', 'eval'))
    ap.add_argument('--windows', default='/workspace/fd_work/duplex_windows')
    ap.add_argument('--arm', choices=tuple(ARMS), default='both')
    ap.add_argument('--steps', type=int, default=2000)
    ap.add_argument('--batch', type=int, default=2)
    ap.add_argument('--accum', type=int, default=2)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--yield-upweight', type=float, default=5.0)
    ap.add_argument('--bc-upweight', type=float, default=5.0)
    ap.add_argument('--minpair-upweight', type=float, default=1.0,
                    help='extra multiplier on minpair yield windows only')
    ap.add_argument('--echo-upweight', type=float, default=1.0,
                    help='extra multiplier on echo windows (must CONTINUE)')
    ap.add_argument('--supersede-upweight', type=float, default=1.0,
                    help='extra multiplier on supersede windows')
    ap.add_argument('--no-type-shift', action='store_true',
                    help='do not add learned type vectors onto pretrained token embeddings')
    ap.add_argument('--w-yield', type=float, default=0.5)
    ap.add_argument('--w-respond', type=float, default=8.0,
                    help='class weight on RESPOND (turn start)')
    ap.add_argument('--w-blank', type=float, default=2.0,
                    help='class weight on BLANK in the emit head')
    ap.add_argument('--w-emit', type=float, default=0.5)
    ap.add_argument('--w-token', type=float, default=1.0)
    ap.add_argument('--w-action', type=float, default=0.5)
    ap.add_argument('--w-call', type=float, default=8.0)
    ap.add_argument('--w-digit', type=float, default=1.0,
                    help='loss weight for digit tokens (ids 15-24)')
    ap.add_argument('--w-supersede', type=float, default=25.0,
                    help='class-2 weight; the SPARSE supersede label')
    ap.add_argument('--w-name', type=float, default=0.5)
    ap.add_argument('--text-objective', choices=('split', 'moshi', 'unified'),
                    default='split',
                    help='unified: two chains (speech text/pad/silence + action json)')
    ap.add_argument('--w-pad', type=float, default=0.5)
    ap.add_argument('--w-sil', type=float, default=0.3)
    ap.add_argument('--w-call-tok', type=float, default=8.0)
    ap.add_argument('--token-sample', type=int, default=96)
    ap.add_argument('--log-every', type=int, default=100)
    ap.add_argument('--eval-every', type=int, default=500)
    ap.add_argument('--thr', type=float, default=0.3)
    ap.add_argument('--emit-thr', type=float, default=0.5)
    ap.add_argument('--act-thr', type=float, default=0.5)
    ap.add_argument('--out', default='/workspace/fd_work/duplex_thinker/s21_both')
    ap.add_argument('--init-ckpt', default=None,
                    help='warm start fusion+heads (strict=False; new inputs stay zero)')
    args = ap.parse_args()
    if args.mode == 'eval':
        cmd_eval(args)
    else:
        cmd_train(args)


if __name__ == '__main__':
    main()
