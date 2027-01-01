"""Transcript update transport for the duplex ASR lane.

Pure, dependency-free helpers used by both the browser connection and the
streaming worker:

* word/hypothesis normalization;
* a tracker that commits only a stable prefix and reports final revisions;
* a turn-owned token queue that preserves text spacing, keeps turns isolated,
  and replaces only unconsumed tokens when an authoritative final arrives.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import threading
from typing import Any


def word_strings(words: Any) -> list[str]:
    """Extract non-empty word strings from ASR word dicts or plain tokens."""
    if words is None:
        return []
    if isinstance(words, str):
        words = words.split()
    out: list[str] = []
    for w in words:
        if isinstance(w, dict):
            s = w.get('w') or w.get('word') or w.get('text') or ''
        else:
            s = str(w)
        s = s.strip()
        if s:
            out.append(s)
    return out


def hypothesis_words(result: dict | None = None, text: str | None = None) -> list[str]:
    """Prefer structured ASR words; otherwise split the returned text."""
    if isinstance(result, dict):
        words = word_strings(result.get('words'))
        if words:
            return words
        if text is None:
            text = str(result.get('text') or '')
    return str(text or '').split()


def words_text(words: Any = None, text: str | None = None) -> str:
    """Normalize a word list or direct text into one transcript string."""
    if text is not None and str(text).strip():
        return str(text).strip()
    return ' '.join(word_strings(words)).strip()


def _common_prefix(a: list[str], b: list[str]) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


class TranscriptTracker:
    """Track partial hypotheses and emit only stable append-only word deltas.

    A partial commit is the common prefix of this and the previous hypothesis,
    minus ``holdback`` trailing words.  Already committed words are never
    retracted by a partial.  A final hypothesis that contradicts the committed
    prefix is reported explicitly via ``revision=True`` so the caller can
    reconcile the browser/history and warn the streaming thinker instead of
    silently ignoring the correction.
    """

    def __init__(self, holdback: int = 1, commit_partials: bool = True):
        self.holdback = max(0, int(holdback))
        self.commit_partials = bool(commit_partials)
        self.reset()

    def reset(self):
        self.committed: list[str] = []
        self.hypothesis: list[str] | None = None
        self.visible_text = ''

    def _visible(self, words: list[str], text: str | None) -> str:
        if text is not None and str(text).strip():
            return str(text).strip()
        return ' '.join(words)

    def partial(self, words: Any = None, text: str | None = None) -> dict:
        cur = word_strings(words) if words is not None else []
        if not cur:
            cur = str(text or '').split()
        delta: list[str] = []
        consistent = True
        if self.hypothesis is not None and self.commit_partials:
            common = _common_prefix(self.hypothesis, cur)
            stable = cur[:common]
            candidate = stable[:-self.holdback] if self.holdback else stable
            if (len(candidate) >= len(self.committed)
                    and candidate[:len(self.committed)] == self.committed):
                delta = candidate[len(self.committed):]
                self.committed = candidate
            else:
                consistent = False
        elif not self.commit_partials:
            consistent = True
        self.hypothesis = cur
        self.visible_text = self._visible(cur, text)
        return {
            'kind': 'partial', 'final': False, 'visible_text': self.visible_text,
            'delta': delta, 'committed': list(self.committed),
            'revision': False, 'prefix_consistent': consistent,
        }

    def final(self, words: Any = None, text: str | None = None) -> dict:
        cur = word_strings(words) if words is not None else []
        if not cur:
            cur = str(text or '').split()
        before = list(self.committed)
        revision = bool(before) and cur[:len(before)] != before
        if revision:
            delta: list[str] = []
        else:
            delta = cur[len(before):]
        self.committed = cur
        self.hypothesis = cur
        self.visible_text = self._visible(cur, text)
        return {
            'kind': 'final', 'final': True, 'visible_text': self.visible_text,
            'delta': delta, 'committed': list(self.committed),
            'revision': revision, 'prefix_consistent': not revision,
        }


@dataclass
class _ASRTurn:
    rev: Any
    tokens: deque[int] = field(default_factory=deque)
    start_consumed: bool = False
    end_consumed: bool = False
    text_consumed: int = 0
    assembled: str = ''
    had_body: bool = False
    finalized: bool = False
    closed: bool = False
    final_text: str | None = None


class ASRTokenQueue:
    """Turn-owned queued ASR tokens with authoritative final replacement.

    Turns are drained in arrival order.  A final transcript replaces only the
    pending tokens of its own ``rev`` when no body token of that turn has been
    consumed.  If body tokens already entered the thinker KV cache, the final
    is reported as ``applied=False, revision=True`` and only that turn's
    pending suffix is discarded before its end marker; other turns are left
    intact.  All queue operations are synchronized because stdin handling and
    the tick thread touch the queue concurrently.
    """

    def __init__(self, tokenize, start_id: int, end_id: int):
        self.tokenize = tokenize
        self.start_id = int(start_id)
        self.end_id = int(end_id)
        self._lock = threading.RLock()
        self._turns: dict[Any, _ASRTurn] = {}
        self._order: deque[Any] = deque()
        self._pending = 0

    @property
    def pending_count(self) -> int:
        with self._lock:
            return self._pending

    @property
    def tokens(self) -> deque[int]:
        """Snapshot of pending tokens across turns (diagnostics/tests)."""
        with self._lock:
            out: deque[int] = deque()
            for rev in self._order:
                rec = self._turns.get(rev)
                if rec is not None:
                    out.extend(rec.tokens)
            return out

    @property
    def start_consumed(self) -> bool:
        with self._lock:
            return any(r.start_consumed for r in self._turns.values())

    @property
    def text_consumed(self) -> int:
        with self._lock:
            return sum(r.text_consumed for r in self._turns.values())

    def clear(self):
        with self._lock:
            self._turns.clear()
            self._order.clear()
            self._pending = 0

    def _get_turn(self, rev: Any) -> _ASRTurn:
        rec = self._turns.get(rev)
        if rec is None:
            rec = _ASRTurn(rev=rev)
            self._turns[rev] = rec
            self._order.append(rev)
        return rec

    def _add(self, rec: _ASRTurn, tid: int):
        rec.tokens.append(int(tid))
        self._pending += 1

    def _discard_pending(self, rec: _ASRTurn) -> int:
        n = len(rec.tokens)
        if n:
            self._pending -= n
            rec.tokens.clear()
        return n

    def _append_end(self, rec: _ASRTurn) -> int:
        if rec.end_consumed or self.end_id in rec.tokens:
            return 0
        self._add(rec, self.end_id)
        return 1

    def queue(self, words: Any = None, text: str | None = None,
              start: bool = True, end: bool = True,
              rev: int | None = None) -> int:
        rev = 0 if rev is None else rev
        body = words_text(words, text)
        with self._lock:
            rec = self._get_turn(rev)
            if rec.finalized or rec.closed:
                return 0
            before = self._pending
            if start and not rec.start_consumed and self.start_id not in rec.tokens:
                self._add(rec, self.start_id)
            if body:
                if rec.assembled:
                    chunk = ' ' + body
                    rec.assembled = rec.assembled + ' ' + body
                else:
                    chunk = body
                    rec.assembled = body
                rec.had_body = True
                for tid in self.tokenize(chunk):
                    self._add(rec, int(tid))
            if end:
                self._append_end(rec)
                rec.closed = True
            return self._pending - before

    def pop_upto(self, n: int) -> list[int]:
        out: list[int] = []
        with self._lock:
            for _ in range(max(0, int(n))):
                while self._order:
                    rec = self._turns[self._order[0]]
                    if rec.tokens:
                        break
                    if rec.closed:
                        self._order.popleft()
                        continue
                    # An open earlier turn blocks later turns until it has
                    # tokens or is finalized.  This keeps transcript order.
                    break
                if not self._order:
                    break
                rec = self._turns[self._order[0]]
                if not rec.tokens:
                    break
                tid = int(rec.tokens.popleft())
                self._pending -= 1
                out.append(tid)
                if tid == self.start_id:
                    rec.start_consumed = True
                elif tid == self.end_id:
                    rec.end_consumed = True
                    rec.closed = True
                else:
                    rec.text_consumed += 1
                if not rec.tokens and rec.closed:
                    self._order.popleft()
        return out

    def finalize(self, words: Any = None, text: str | None = None,
                 rev: int | None = None, end: bool = True,
                 start: bool = True) -> dict:
        """Apply an authoritative final transcript to its own turn.

        Returns metadata with ``applied`` (final text can drive the thinker),
        ``revision`` (it changed previously queued text), consumed/discarded
        counts, and the number of tokens queued onto the thinker stream.
        """
        rev = 0 if rev is None else rev
        body = words_text(words, text)
        with self._lock:
            existing = self._turns.get(rev)
            if existing is not None and existing.finalized:
                old = existing.final_text or ''
                changed = old != body
                return {
                    'applied': not changed, 'revision': changed,
                    'consumed_text_tokens': existing.text_consumed,
                    'discarded_pending': 0, 'queued': 0, 'rev': rev,
                    'pending_after': self._pending,
                }
            rec = existing if existing is not None else self._get_turn(rev)
            old_assembled = rec.assembled
            old_text_touched = bool(old_assembled) or rec.text_consumed > 0
            had_start = rec.start_consumed or self.start_id in rec.tokens
            consumed = rec.text_consumed
            before_pending = self._pending
            discarded = 0
            if consumed == 0:
                # No transcript body entered the thinker cache: safe to replace
                # this turn's pending tokens with the authoritative full text.
                discarded = self._discard_pending(rec)
                if body:
                    if (start or had_start) and not rec.start_consumed:
                        self._add(rec, self.start_id)
                    for tid in self.tokenize(body):
                        self._add(rec, int(tid))
                    rec.assembled = body
                    rec.had_body = True
                    if end:
                        self._append_end(rec)
                else:
                    rec.assembled = ''
                    rec.had_body = False
                    if rec.start_consumed and end:
                        self._append_end(rec)
                rec.closed = True
                revision = bool(old_text_touched
                                and old_assembled.strip() != body.strip())
                applied = True
            else:
                changed = old_assembled.strip() != body.strip()
                if not changed:
                    if end:
                        self._append_end(rec)
                    rec.closed = True
                    applied, revision = True, False
                else:
                    # Consumed tokens cannot be retracted.  Drop only this
                    # turn's pending suffix and close its span; other turns stay
                    # queued untouched.
                    discarded = self._discard_pending(rec)
                    if end:
                        self._append_end(rec)
                    rec.closed = True
                    rec.assembled = body
                    rec.had_body = bool(body)
                    applied, revision = False, True
            rec.finalized = True
            rec.final_text = body
            queued = self._pending - (before_pending - discarded)
            return {
                'applied': applied, 'revision': revision,
                'consumed_text_tokens': consumed,
                'discarded_pending': discarded, 'queued': queued,
                'rev': rev, 'pending_after': self._pending,
            }
