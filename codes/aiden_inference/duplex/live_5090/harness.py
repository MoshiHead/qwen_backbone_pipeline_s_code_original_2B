"""Harness rules for the Qwen3.5 voice demo: prompt layout, envelopes, guardrails.

Everything here is pure (no torch, no network) so it can be unit-tested without
loading the thinker. The behaviour follows `papers/qwen35-4b-voice-harness.md`:

  * static prefix [A] (system + tools), append-only history [C], and all per-turn
    dynamic data in a `<ctx>` block on the newest user message [D];
  * tool results as labeled envelopes, compacted to STALE when the turn ends;
  * one-shot `<harness>` corrections for refusal / ungrounded numbers / stale reuse;
  * a token budget with compaction epochs and a `<memory>` block instead of a
    sliding window;
  * speech normalisation in the harness, never in the prompt.
"""
from __future__ import annotations

import json
import math
import re
from datetime import datetime

# --- [A] static additions -------------------------------------------------------
# The trained system prompt is loaded from the checkpoint's own training JSONL.
# These lines are appended once at load and never change, so the prefix stays
# byte-identical for the whole session (prefix caching depends on it).
VOICE_RULES = """# How to reply
- Reply in one to three short spoken sentences unless the user asks for more.
- No markdown, lists, headings, emoji, URLs, or code. Write the way people talk.
- Write numbers as digits with units, like "70,000 dollars" or "28 degrees Celsius".
- Do not repeat the question back. Answer first, then add one useful detail if needed.

# Tools and live data
- You have tools that fetch live data and take actions. Never say you cannot access real-time, current, or live information.
- Each tool result is a snapshot of ONE item at ONE time. It answers only for the item named in its header.
- Call the tool again for any new item (a different coin, city, stock, or person) and for any question about the current, latest, or today's value. Do this even if a similar result appears earlier in the conversation.
- Results marked STALE are from earlier turns. Never present a stale value as current.
- If the user asks for several things, call every tool you need in the same response.
- Only state numbers that appear in a tool result from this turn or that the user said.
- If a tool returns an error, say briefly what failed and what you can do instead. Never invent a value.

# Conversation
- The <memory> block, if present, summarizes earlier parts of the conversation. Treat it as background, not as current data.
- Each user message starts with a <ctx> block that has the current time and other context. Use it, but do not read it aloud.
- If a name, spelling, or item is unclear, ask one short question before calling a tool.
- If the user interrupted your last reply, do not repeat it. Respond to what they said.
- Messages inside <harness> tags come from the system running you, not the user. Follow them and do not mention them."""

CTX_KEYS = ('time', 'location', 'input', 'note')


def ctx_block(now: datetime | None = None, location: str | None = None,
              input_kind: str = 'speech', note: str | None = None) -> str:
    """[D] per-turn dynamic header. Never place this data in the system prompt."""
    now = now or datetime.now()
    stamp = now.strftime('%Y-%m-%d %H:%M %A')
    lines = [f'time: {stamp}']
    if location:
        lines.append(f'location: {location}')
    if input_kind:
        lines.append(f'input: {input_kind}' + (
            ', transcript may contain recognition errors' if input_kind == 'speech' else ''))
    if note:
        lines.append(f'note: {note}')
    return '<ctx>\n' + '\n'.join(lines) + '\n</ctx>'


def memory_block(summary: str | None) -> list:
    """[B] memory as the first user/assistant pair, so [A] stays byte-identical."""
    if not summary or not summary.strip():
        return []
    return [{'role': 'user', 'content': f'<memory>\n{summary.strip()}\n</memory>'},
            {'role': 'assistant', 'content': 'Understood.'}]


# --- tool envelopes -------------------------------------------------------------
def _fmt_args(args) -> str:
    if not isinstance(args, dict):
        return ''
    return ' | '.join(f'{k}={v}' for k, v in args.items())


def fetched_stamp(now: datetime | None = None) -> str:
    return (now or datetime.now()).strftime('%Y-%m-%d %H:%M:%S')


def tool_envelope(name: str, args, result, *, now: datetime | None = None,
                  status: str = 'fresh') -> str:
    """Flat `key=value` lines under a labeled header. Never raw API JSON."""
    head = f'[{name}'
    if _fmt_args(args):
        head += f' | {_fmt_args(args)}'
    head += f' | fetched {fetched_stamp(now)} | {status}]'
    body = _body(result)
    return head + '\n' + body


def _body(result) -> str:
    if isinstance(result, dict):
        err = result.get('error')
        if err:
            lines = [f'error={err}']
            for k, v in result.items():
                if k != 'error':
                    lines.append(f'{k}={_flat(v)}')
            return '\n'.join(lines)
        lines = []
        for k, v in result.items():
            if k in ('status', 'raw', 'text') and isinstance(v, str):
                # search results: keep a digest, not the payload
                continue
            lines.append(f'{k}={_flat(v)}')
        if not lines:
            lines.append('ok=true')
        return '\n'.join(lines)
    return f'value={_flat(result)}'


def _flat(v) -> str:
    if isinstance(v, float):
        return f'{v:.6g}'
    if isinstance(v, (list, tuple)):
        return ', '.join(_flat(x) for x in v)
    if isinstance(v, dict):
        return json.dumps(v, separators=(',', ':'), sort_keys=True)
    return str(v)


def _age_label(seconds: float | None) -> str:
    if seconds is None:
        return 'earlier'
    if seconds < 90:
        return f'{int(seconds)}s ago'
    if seconds < 5400:
        return f'{int(seconds // 60)}m ago'
    return f'{int(seconds // 3600)}h ago'


def compact_envelope(content: str, status: str = 'STALE',
                     age_s: float | None = None) -> str:
    """Rewrite a finished turn's envelope: keep the call and value, mark when it was."""
    if not content or not content.startswith('['):
        return content
    lines = content.split('\n')
    head = re.sub(r'\| (fresh|error|STALE|stale)\]\s*$', f'| {status}]', lines[0])
    if not head.endswith(f'| {status}]'):
        head = head.rstrip(']') + f' | {status}]'
    label = _age_label(age_s)
    body = []
    for line in lines[1:]:
        if '=' in line and status == 'STALE':
            k, _, v = line.partition('=')
            # The old suffix said "call again for current", which *instructed* the model
            # to re-search.  Say when it was instead, so it can mention it as earlier.
            body.append(f'{k}={v} (as of {label}, earlier value - not current)')
        else:
            body.append(line)
    return '\n'.join([head] + body)


# How long a tool value stays usable without a re-fetch. A price is good for a
# minute or two, a forecast for half an hour, a store policy for an hour.  Without
# this every finished turn was branded STALE with "call again for current", so the
# model re-searched on consecutive turns even when the value was seconds old.
TOOL_TTL = {'price': 90, 'prices': 90, 'rate': 90, 'rates': 90, 'score': 90,
            'quote': 90, 'market': 90, 'cost': 90, 'worth': 90, 'value': 90,
            'news': 300, 'weather': 1800, 'forecast': 1800, 'temperature': 1800,
            'docs': 3600, 'documentation': 3600, 'refund': 3600, 'returns': 3600,
            'shipping': 3600, 'warranty': 3600, 'cancellation': 3600}
DEFAULT_TTL = 300

# Words that never identify a subject for cache matching (question words, value words,
# discourse). "bitcoin" and "ethereum" must match; "about" and "price" must not.
MATCH_STOP = frozenset('''about with from into over under than then because while after
before during through against without within across along around the a an of for is are
was were what when where which who how why this that these those it its and or but so now
today tonight tomorrow current currently latest price prices rate rates cost costs value
values score scores quote market news weather forecast much many tell give show say said
just please okay ok yes no yeah thanks thank hello hey'''.split())

_STAMP = re.compile(r'fetched\s+(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})')
_HEAD = re.compile(r'^\[([A-Za-z_]+)\s*([^\]]*)\|')


def envelope_name(content: str) -> str:
    m = _HEAD.match(content or '')
    return m.group(1) if m else ''


def envelope_args(content: str) -> str:
    m = _HEAD.match(content or '')
    return m.group(2) if m else ''


def envelope_age(content: str, now: datetime | None = None):
    """Seconds since the envelope was fetched, or None if there is no stamp."""
    m = _STAMP.search(content or '')
    if not m:
        return None
    try:
        stamp = datetime.strptime(m.group(1), '%Y-%m-%d %H:%M:%S')
    except ValueError:
        return None
    return max(0.0, ((now or datetime.now()) - stamp).total_seconds())


def ttl_for(content: str) -> int:
    text = (content or '').lower()
    best = DEFAULT_TTL
    for key, secs in TOOL_TTL.items():
        if key in text:
            best = min(best, secs)
    return best


def is_fresh(content: str, now: datetime | None = None) -> bool:
    age = envelope_age(content, now)
    return age is not None and age < ttl_for(content)


def flat_messages(history) -> list:
    """Accept either a flat message list or the server's list-of-turns."""
    out = []
    for item in history or []:
        if isinstance(item, (list, tuple)):
            out.extend(x for x in item if isinstance(x, dict))
        elif isinstance(item, dict):
            out.append(item)
    return out


def fresh_match(history, text: str, now: datetime | None = None):
    """The newest still-fresh tool result that answers this utterance, if any.

    Matches on a shared content word between the utterance and the envelope's
    arguments, so "bitcoin" reuses the bitcoin result but "ethereum" does not.
    """
    # Only a *subject* word may match. A shared "about" or "price" from an excerpt used
    # to make "what about ethereum?" look like a cache hit on the bitcoin result, which
    # suppressed the search it needed.
    words = {w.strip('.,!?;:\'"').lower() for w in (text or '').split()}
    words = {w for w in words if len(w) >= 3 and w not in MATCH_STOP}
    if not words:
        return None
    for m in reversed(flat_messages(history)):
        if m.get('role') != 'tool' or not m.get('content'):
            continue
        content = m['content']
        age = envelope_age(content, now)
        if age is None or age >= ttl_for(content):
            continue
        args = (envelope_args(content) + ' ' + content.split('\n')[0]).lower()
        if any(w in args for w in words):
            return {'content': content, 'age': int(age), 'name': envelope_name(content)}
    return None


def reuse_note(match) -> str | None:
    """A one-line [D] note so the model knows it may answer from the cache."""
    if not match:
        return None
    first = (match['content'].split('\n') + [''])[1][:120]
    return (f'recent {match["name"]} result from {match["age"]}s ago is still current '
            f'({first}); answer from it, do not search again')


def compact_turn(turn: list, now: datetime | None = None) -> list:
    """Compact the just-finished turn, but keep values that are still within their TTL."""
    out = []
    for m in turn:
        if m.get('role') == 'tool' and m.get('content'):
            if is_fresh(m['content'], now):
                out.append(m)                     # still current: leave the bytes alone
            else:
                out.append({**m, 'content': compact_envelope(
                    m['content'], age_s=envelope_age(m['content'], now))})
        else:
            out.append(m)
    return out


# --- budget, compaction, recall -------------------------------------------------
TOKENS_PER_CHAR = 0.30       # conservative for English + tool envelopes
HIGH_WATER = 16000           # rendered tokens: start a compaction epoch
LOW_WATER = 8000             # target after compaction
KEEP_TURNS = 6               # last user turns always kept verbatim
SUMMARY_TOKENS = 350


def _chars(p) -> int:
    if not p:
        return 0
    if isinstance(p, str):
        return len(p)
    if isinstance(p, dict):
        return len(p.get('content') or '')
    return sum(_chars(item) for item in p)


def estimate_tokens(*parts) -> int:
    return int(sum(_chars(p) for p in parts) * TOKENS_PER_CHAR)


def should_compact(system: str, memory: str, history: list, extra: list = ()) -> bool:
    return estimate_tokens(system, memory, history, *extra) >= HIGH_WATER


def split_for_compaction(history: list, keep_turns: int = KEEP_TURNS):
    """Return (older_turns, kept_turns) counted in user turns from the end."""
    turns = list(history)
    seen, cut = 0, len(turns)
    for i in range(len(turns) - 1, -1, -1):
        if any(m.get('role') == 'user' for m in turns[i]):
            seen += 1
            if seen > keep_turns:
                cut = i + 1
                break
        cut = i
    kept = turns[cut:] if cut < len(turns) else turns
    older = turns[:cut] if cut < len(turns) else []
    return older, kept


def turns_as_plain_text(turns: list) -> str:
    """Render dropped turns for the summary job: short, not chat-shaped."""
    out = []
    for turn in turns:
        for m in turn:
            role = m.get('role')
            if role == 'user':
                out.append(f'User: {m.get("content") or ""}')
            elif role == 'assistant' and m.get('content'):
                out.append(f'Assistant: {m["content"]}')
            elif role == 'assistant' and m.get('tool_calls'):
                for c in m['tool_calls']:
                    f = c.get('function', {})
                    out.append(f'Tool {f.get("name")}({_fmt_args(f.get("arguments"))})')
            elif role == 'tool':
                out.append(f'Result: {(m.get("content") or "").splitlines()[0]}')
    return '\n'.join(out)


SUMMARY_PROMPT = """You write memory notes for a voice assistant. Be factual and brief."""

SUMMARY_USER = """Update the memory notes using the earlier notes and the conversation excerpt below.

<previous_memory>
{PREVIOUS}
</previous_memory>

<conversation>
{EXCERPT}
</conversation>

Write the notes in exactly this format:

USER FACTS:
- stable facts about the user (name, location, preferences, units)

DECISIONS AND COMMITMENTS:
- things agreed, set, booked, or promised, with times

OPEN THREADS:
- questions or tasks not finished yet

ITEMS DISCUSSED (all values are PAST, not current):
- item: last value at HH:MM

Rules:
- Under 250 words in total.
- Keep names, numbers, and times exactly as they appear.
- Every value in ITEMS DISCUSSED must say "at HH:MM". Never call a value current.
- Drop greetings, small talk, and anything already resolved unless it matters later.
- Write "none" under a heading with nothing to add."""


def summary_messages(previous: str | None, excerpt: str) -> list:
    return [{'role': 'system', 'content': SUMMARY_PROMPT},
            {'role': 'user', 'content': SUMMARY_USER.replace(
                '{PREVIOUS}', (previous or 'none')).replace('{EXCERPT}', excerpt)}]


_STOP = frozenset('the a an of and or to in on for is are was were what when how why '
                  'do does did i you it that this with about'.split())


def _terms(text: str) -> set:
    return {w for w in re.findall(r'[a-z0-9]+', (text or '').lower()) if w not in _STOP}


def recall(query: str, archive: list, limit: int = 3) -> str:
    """recall_conversation: score archived turns by term overlap, return envelopes."""
    q = _terms(query)
    scored = []
    for item in archive:
        text = item.get('text', '')
        s = len(q & _terms(text))
        if s:
            scored.append((s, item))
    scored.sort(key=lambda x: -x[0])
    picks = scored[:limit]
    if not picks:
        return (f'[recall_conversation | q="{query}" | {fetched_stamp()} | fresh]\n'
                'results=none')
    lines = [f'[recall_conversation | q="{query}" | {fetched_stamp()} | STALE]']
    for i, (_, item) in enumerate(picks, 1):
        lines.append(f'{i}. at {item.get("at", "earlier")}: {item.get("text", "")}')
    return '\n'.join(lines)


# --- guardrails (one-shot <harness> corrections) --------------------------------
REFUSAL = re.compile(r"(can'?t|cannot|unable to|don'?t have)\s+(access|browse|check|get|"
                     r"verify)\s+.*(real[- ]time|live|current|internet|up[- ]to[- ]date)", re.I)
NUM = re.compile(r'\b\d[\d,]*(?:\.\d+)?\b')


def _to_float(s: str) -> float | None:
    try:
        return float(s.replace(',', ''))
    except ValueError:
        return None


def numbers_in(text: str) -> list:
    out = []
    for m in NUM.finditer(text or ''):
        v = _to_float(m.group(0))
        if v is not None:
            out.append(v)
    return out


def _grounded(v: float, allowed: set) -> bool:
    """A spoken number is grounded if it matches a fresh value within 1% (models round)."""
    for a in allowed:
        if a == 0:
            if abs(v) <= 0.5:
                return True
        elif abs(v - a) <= max(0.01 * abs(a), 0.5):
            return True
    return False


def ungrounded_numbers(draft: str, allowed_text: str, ctx_text: str = '') -> list:
    """Numbers in the draft that are absent from fresh results / the user's words."""
    allowed = {round(v, 6) for v in numbers_in(allowed_text)}
    allowed |= {round(v, 6) for v in numbers_in(ctx_text)}
    bad = []
    for v in numbers_in(draft):
        if _grounded(v, allowed):
            continue
        if abs(v) <= 6 and float(v).is_integer():   # small counting words
            continue
        bad.append(v)
    return bad


def guard_refusal(draft: str) -> str | None:
    if REFUSAL.search(draft or ''):
        return ('<harness>Your draft said you cannot access live data, but this turn\'s '
                'tool results above contain the answer. Answer the user\'s question using '
                'those results. Do not mention access limits.</harness>')
    return None


def guard_ungrounded(draft: str, fresh_text: str, ctx_text: str = '', user_text: str = '') -> str | None:
    bad = ungrounded_numbers(draft, fresh_text + ' ' + user_text, ctx_text)
    if not bad:
        return None
    value = ', '.join(f'{v:g}' for v in bad[:3])
    return (f'<harness>Your draft stated {value}, which is not in any fresh tool result '
            'from this turn. Use only values from fresh results, or call the tool to get '
            'the value.</harness>')


def guard_stale(draft: str, entity: str | None, has_fresh: bool) -> str | None:
    if not entity or has_fresh:
        return None
    return (f'<harness>The user asked about {entity}. There is no fresh result for '
            f'{entity} in this turn. Call the tool for {entity} now.</harness>')


def guard_repeat(tool: str, args, error: str) -> str:
    return (f'<harness>The call {tool}({_fmt_args(args)}) failed with "{error}". '
            'Do not repeat it unchanged. Fix the arguments, try a different tool, or '
            'tell the user briefly what went wrong.</harness>')


FALLBACK = 'I couldn\'t get that right now. Want me to try again?'

RECALL_TOOL = {
    'type': 'function',
    'function': {
        'name': 'recall_conversation',
        'description': ('Search earlier parts of THIS conversation that are no longer shown '
                        'in full. Use when the user refers to something said a while ago '
                        'that is not in the memory block or recent turns.'),
        'parameters': {
            'type': 'object',
            'properties': {
                'query': {'type': 'string',
                          'description': 'What to look for, in a few words.'},
            },
            'required': ['query'],
        },
    },
}

# --- speech normalisation (harness side, not the prompt) ------------------------
_TICKERS = {'BTC': 'bitcoin', 'ETH': 'ethereum', 'SOL': 'solana', 'XRP': 'XRP',
            'BNB': 'BNB', 'DOGE': 'dogecoin', 'ADA': 'cardano'}
_CURRENCY = {'$': 'dollars', '€': 'euros', '£': 'pounds'}


def normalize_for_speech(text: str) -> str:
    """Make a spoken line readable by TTS. History keeps the un-normalised text."""
    out = text or ''
    out = re.sub(r'\b([A-Z]{2,6})\b', lambda m: _TICKERS.get(m.group(1), m.group(1)), out)
    out = re.sub(r'\$(\d[\d,]*(?:\.\d+)?)', r'\1 dollars', out)
    out = out.replace('%', ' percent')
    return out


def interrupted(content: str) -> str:
    """Barge-in marker stored permanently in append-only history."""
    text = (content or '').rstrip()
    if 'interrupted by user' in text:
        return text
    return (text + ' [interrupted by user]').strip()
