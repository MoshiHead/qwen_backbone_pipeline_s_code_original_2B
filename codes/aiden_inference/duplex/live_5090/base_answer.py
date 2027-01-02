"""The base model writes Aiden's answers (AIDEN_ANSWER_BACKEND=base).

The duplex thinker has learned when to speak, but not to answer questions. The same Qwen
weights without its LoRA can. So the thinker keeps deciding when a reply may start and when
Aiden must stop, and this module supplies the words. They take the place of the thinker's
own words, one token per 80 ms step, so text, voice, pacing and interruptions work as before.

`step()` does one piece of GPU work, a part of the prompt or one token. With `gaps` set it
pauses between two layers whenever the next thinker step is due (see rt_sync.Gaps).
"""
from __future__ import annotations

import json
import os
import re
import sys
import threading
import time
from collections import deque

import torch

import harness
from kv_cache import fork

PREFILL_CHUNK = 96               # prompt tokens per GPU turn
MAX_NEW = 130                    # tokens per answer, about 30 s of speech
CONTEXT_TOKENS = 2400            # conversation kept besides the persona prompt
TOOL_WAIT_S = 14.0               # then say that it did not work
HOLD_WORDS = 3                   # of an answer with facts from a tool, see `_held_from`
EXCERPT_CHARS = 200              # of the one source that is read besides a web answer, see `brief`
UNSURE = '... sorry, I am not sure about that number.'
WORD = re.compile(r'\s*\S+')
MARKUP = re.compile(r'[*#`_~|]+')
# The end of a text that can still become what harness.REFUSAL finds: "I", "I can't", "sorry, I am
# unable to", "I cannot access the". Any other next word ends the match, and the text is free.
MAYBE_REFUSAL = re.compile(
    r"(?<![\w'])(?:(?:but|sorry|unfortunately|currently|i|we|i'm|we're|i am|we are)\b[\s,]*)*"
    r"(?:(?:can'?t|cannot|unable(?:\s+to)?|don'?t(?:\s+have)?)"
    r"|(?:can'?t|cannot|unable\s+to|don'?t\s+have)\s+(?:access|browse|check|get|verify)\b[^.!?]*)?\s*$", re.I)
# A search answer that says it does not know: then the sources are read as well.
NO_ANSWER = re.compile(r"(?:\b(?:not|no|unable|cannot)|n't)\b[^.]*\b(?:provid|specif|availab|found|find|mention"
                       r"|inform|contain|includ|determin|access|answer|known|data|results?\b)|\b(?:unclear|unknown)\b", re.I)
SENTENCES = re.compile(r'.*[.!?]["\')\]]*(?=\s|$)', re.S)


class Cancelled(Exception):
    """Stop or an interruption arrived in the middle of a token."""


class Draft:
    """One answer while it is being written."""
    def __init__(self, prompt, grounds=None, user_text='', attempt=0):
        self.prompt, self.grounds, self.user_text, self.attempt = prompt, grounds, user_text, attempt
        self.cache, self.fed, self.next_id = None, [], None
        self.tokens = []             # everything written
        self.out = deque()           # released, not yet taken by the thinker's step
        self.released = 0
        self.checked = 0             # characters that passed the guards
        self.done = False
        self.t0 = time.monotonic()
        self.parts = self.read = 0   # of the prompt, without what was known already
        self.started_s = self.first_token_s = self.released_s = self.taken_s = None
        self.tokens_before = 0       # written before the first one was released


class BaseAnswer:
    def __init__(self, model, tok, lora_on, prefix_ids, emit, device='cuda'):
        self.model, self.tok, self.lora_on, self.emit, self.device = model, tok, lora_on, emit, device
        self.prefix = list(prefix_ids)
        self.lock = threading.RLock()        # conversation state; never held during GPU work
        self.im_end = int(tok.convert_tokens_to_ids('<|im_end|>'))
        self.call_id = int(tok.convert_tokens_to_ids('<tool_call>'))
        self.persona = None
        self.gaps, self.running = None, None
        for layer in getattr(model.model, 'layers', ()):
            layer.register_forward_pre_hook(lambda *_: self._between())
        # 0: write "[interrupted by user]" into the history, as before. Aiden then says it aloud.
        self.note_interruptions = os.environ.get('AIDEN_INTERRUPTION_NOTE', '1') != '0'
        # full: the model reads every excerpt of a web result, as before.
        self.brief_results = os.environ.get('AIDEN_WEB_READ', 'short') != 'full'
        # words: the last three words of an answer with found facts always wait, as before.
        self.hold_needed = os.environ.get('AIDEN_WEB_HOLD', 'needed') != 'words'
        self.times = deque(maxlen=20)        # of answers with found facts, see `_note_times`
        self.ms = deque(maxlen=600)          # time of each token
        self.wait_ms = deque(maxlen=600)     # part of it: waiting for the GPU
        self.every = deque(maxlen=600)       # seconds from one token to the next, pauses included
        self.token_at = None
        self.stats = {'answers': 0, 'guard_retries': 0, 'guard_fallbacks': 0}
        self.reset()

    # ------------------------------------------------------------ conversation
    def reset(self):
        with self.lock:
            self.messages, self.points = [], ([self.persona] if self.persona else [])
            self.draft, self.waiting_tool, self.version = None, None, 0
            self.note = ''                   # about a cut-off answer, for the next question

    def _ids(self, text):
        return [int(i) for i in self.tok(text, add_special_tokens=False)['input_ids']]

    def _message(self, role, text=None, tokens=None, **extra):
        body = list(tokens) if tokens is not None else self._ids(text)
        head = ('<|im_start|>assistant\n<think>\n\n</think>\n\n' if role == 'assistant'
                else '<|im_start|>user\n')
        return {'role': role, 'text': text, 'ids': self._ids(head) + body + self._ids('<|im_end|>\n'), **extra}

    def question(self, text):
        """The user asked something: start writing at once, before the thinker has read it."""
        text = str(text or '').strip()
        if not text:
            return
        with self.lock:
            self._stale_results()
            note, self.note = self.note, ''
            self.messages.append({**self._message('user', note + text, asked=True), 'text': text, 'note': note})
            self._trim()
            self.waiting_tool = None
            self._new_draft()

    def tool_pending(self, name):
        """The server has started a tool for this question: no answer before its result."""
        with self.lock:
            self.draft, self.waiting_tool = None, (name, time.monotonic())
            self.version += 1

    def tool_result(self, name, args, result):
        with self.lock:
            if self.waiting_tool is None:    # stopped, interrupted or given up meanwhile
                return
            call = ''.join(f'<parameter={k}>\n{v}\n</parameter>\n' for k, v in (args or {}).items())
            if not (self.messages and self.messages[-1].get('call')):
                self.messages.append(self._message(
                    'assistant', f'<tool_call>\n<function={name}>\n{call}</function>\n</tool_call>', call=True))
            found = harness.tool_envelope(name, args, flat_result(result))      # numbers are checked against all of it
            envelope = harness.tool_envelope(name, args, flat_result(brief(result))) if self.brief_results else found
            self.messages.append(self._message(
                'user', f'<tool_response>\n{envelope}\n</tool_response>', envelope=envelope, found=found,
                answer=str((result or {}).get('answer') or '') if isinstance(result, dict) else ''))
            self.waiting_tool = None
            self._new_draft()

    def _stale_results(self):
        """Results of earlier questions that are too old must not be quoted as current."""
        for i, m in enumerate(self.messages):
            e = m.get('envelope')
            if e and not harness.is_fresh(e) and '| STALE]' not in e.split('\n')[0]:
                e = harness.compact_envelope(e, age_s=harness.envelope_age(e))
                self.messages[i] = self._message('user', f'<tool_response>\n{e}\n</tool_response>', envelope=e, answer='')

    def _trim(self):
        """Drop whole old questions, several at once, so the kept part stays reusable."""
        size = lambda: sum(len(m['ids']) for m in self.messages)
        if size() <= CONTEXT_TOKENS:
            return
        while size() > CONTEXT_TOKENS // 2:
            starts = [i for i, m in enumerate(self.messages) if m.get('asked')]
            if len(starts) < 2:
                return
            del self.messages[:starts[1]]

    def _turn(self):
        """Messages since the last question, and that question."""
        at = max((i for i, m in enumerate(self.messages) if m.get('asked')), default=0)
        return self.messages[at:]

    def _new_draft(self, correction=None, attempt=0):
        turn = self._turn()
        results = [m for m in turn if m.get('envelope')]
        fresh = [m.get('found') or m['envelope'] for m in self.messages
                 if m.get('envelope') and '| STALE]' not in m['envelope'].split('\n')[0]]
        ids = self.prefix + [i for m in self.messages for i in m['ids']]
        if correction:
            ids += self._message('user', correction)['ids']
        ids += self._ids('<|im_start|>assistant\n<think>\n\n</think>\n\n')
        self.draft = Draft(ids, grounds='\n'.join(fresh) if results else None,
                           user_text=turn[0]['text'] if turn else '', attempt=attempt)
        self.version += 1

    def cancel(self, heard=''):
        """Stop or interruption. `heard`: what the user heard of the current answer."""
        with self.lock:
            self.version += 1                # a step in progress sees this and drops its result
            open_question = self.draft is not None or self.waiting_tool is not None
            self.draft, self.waiting_tool = None, None
            if not heard and not open_question:
                return
            if not self.note_interruptions:
                self.messages.append(self._message('assistant', harness.interrupted(heard)))
                return
            self._forget_cut_answer(heard)

    def _forget_cut_answer(self, heard):
        """The model copies its own earlier answers: a marker in them, or the habit of ending
        in the middle of a sentence. So only whole sentences stay, and what happened is told
        with the next question, in the block that the persona prompt describes as not spoken."""
        at = max((i for i, m in enumerate(self.messages) if m.get('asked')), default=None)
        if at is None:
            return
        asked = self.messages[at]['text']
        whole = SENTENCES.match(heard)
        if whole:
            self.messages.append(self._message('assistant', whole.group(0).strip()))
        elif not self.messages[-1].get('envelope'):      # found facts stay, for a follow-up question
            del self.messages[at:]
        self.note = ('<ctx>\nnote: the user interrupted your answer to "%s"%s\n</ctx>\n'
                     % (asked, f' after you said "{heard}"' if heard else ' before you said anything'))

    def withdraw(self):
        """The user goes on with the last question: forget it, the complete one follows."""
        with self.lock:
            self.version += 1
            self.draft, self.waiting_tool = None, None
            asked = [i for i, m in enumerate(self.messages) if m.get('asked')]
            if asked:
                self.note = self.messages[asked[-1]].get('note', '')
                del self.messages[asked[-1]:]

    def finished(self):
        """The whole answer has been handed to the voice."""
        with self.lock:
            d, self.draft = self.draft, None
            self.version += 1
            if d is None or not d.tokens:
                return
            self.messages.append(self._message('assistant', tokens=d.tokens))
            self.stats['answers'] += 1
            if d.cache is not None:
                self._keep(d.fed, d.cache)

    # ------------------------------------------------------------ for the thinker's step
    def busy(self):
        """More words may still come for the current question."""
        d = self.draft
        return self.waiting_tool is not None or (d is not None and (bool(d.out) or not d.done))

    def next_token(self):
        with self.lock:
            d = self.draft
            if d is None or not d.out:
                return None
            if d.taken_s is None:
                d.taken_s = time.monotonic() - d.t0
                self._note_times(d)
            return d.out.popleft()

    def _note_times(self, d):
        """Where the time from a tool result to the first word went, in seconds since the result."""
        if d.grounds is None or d.first_token_s is None:
            return
        row = {'read_tokens': d.read, 'parts': d.parts, 'started_s': d.started_s, 'read_s': d.first_token_s,
               'released_s': d.released_s, 'taken_s': d.taken_s, 'tokens_before': d.tokens_before, 'attempt': d.attempt}
        row = {k: round(v, 2) if isinstance(v, float) else v for k, v in row.items()}
        self.times.append(row)
        print('[base] result to first word', json.dumps(row), file=sys.stderr, flush=True)

    # ------------------------------------------------------------ GPU work
    def has_work(self):
        d = self.draft
        if self.waiting_tool and time.monotonic() - self.waiting_tool[1] > TOOL_WAIT_S:
            return True
        return d is not None and not d.done

    def _keep(self, ids, cache):
        """Remember the model's state after `ids`, so the next prompt only adds its new part."""
        self.points = self.points[:1] + [p for p in self.points[1:] if p[0] != ids][-2:] + [(list(ids), fork(cache))]

    def _between(self):
        """Runs before every layer, also before those of the thinker, where it does nothing."""
        if self.gaps is None or self.running is None or self.gaps.owner != threading.get_ident():
            return
        if self.gaps.between(lambda: self._lora(True), lambda: self._lora(False)) \
                and self.running != self.version:
            raise Cancelled

    def _lora(self, on):
        self.lora_on[0] = on

    @torch.no_grad()
    def _forward(self, ids, cache):
        self.lora_on[0] = False
        try:
            x = torch.tensor([ids], dtype=torch.long, device=self.device)
            out = self.model.model(inputs_embeds=self.model.model.embed_tokens(x),
                                   past_key_values=cache, use_cache=True)
            self._between()
            nxt = self.model.lm_head(out.last_hidden_state[:, -1:]).argmax(-1)
            return int(nxt.item()), out.past_key_values
        finally:
            self.lora_on[0] = True

    def prepare(self):
        """At start-up: read the persona prompt once, and warm up the one-token path."""
        nxt, cache = self._forward(self.prefix, None)
        self.persona = (list(self.prefix), fork(cache))
        for _ in range(3):
            nxt, cache = self._forward([nxt], cache)
        self.reset()

    def step(self):
        """One piece of GPU work. The caller holds the GPU lock."""
        try:
            return self._step()
        except Cancelled:
            return True
        finally:
            self.running = None

    def _step(self):
        with self.lock:
            d, version = self.draft, self.version
            if d is None:
                if self.waiting_tool and time.monotonic() - self.waiting_tool[1] > TOOL_WAIT_S:
                    self._say(harness.FALLBACK)
                return False
            if d.done:
                return False
            if d.cache is None and not d.fed:
                best = max((p for p in self.points if d.prompt[:len(p[0])] == p[0] and len(p[0]) < len(d.prompt)),
                           key=lambda p: len(p[0]), default=None)
                if best is not None:
                    d.fed, d.cache = list(best[0]), fork(best[1])
        self.running = version
        work = lambda: time.perf_counter() if self.gaps is None else \
            self.gaps.used_s + time.monotonic() - self.gaps.slice_at        # pauses excluded
        t0, waited = work(), self.gaps.waited_s if self.gaps else 0.0
        if d.next_id is None:
            part = d.prompt[len(d.fed):len(d.fed) + PREFILL_CHUNK]
            if d.started_s is None:
                d.started_s = time.monotonic() - d.t0
            nxt, cache = self._forward(part, d.cache)
            with self.lock:
                if self.version != version:
                    return True
                d.cache = cache
                d.fed += part
                d.parts, d.read = d.parts + 1, d.read + len(part)
                if len(d.fed) == len(d.prompt):
                    if d.attempt == 0:
                        self._keep(d.fed, cache)
                    self._accept(d, nxt)
            return True
        nxt, cache = self._forward([d.next_id], d.cache)
        self.ms.append((work() - t0) * 1000)
        self.wait_ms.append((self.gaps.waited_s - waited) * 1000 if self.gaps else 0.0)
        now = time.monotonic()
        if self.token_at is not None and self.token_at[0] is d:
            self.every.append(now - self.token_at[1])
        self.token_at = (d, now)
        with self.lock:
            if self.version == version:
                d.cache = cache
                d.fed.append(d.next_id)
                self._accept(d, nxt)
        return True

    # ------------------------------------------------------------ what the model wrote
    def _accept(self, d, token):
        if d.first_token_s is None:
            d.first_token_s = time.monotonic() - d.t0
        d.next_id = token
        end = token == self.im_end or len(d.tokens) >= MAX_NEW
        if not end:
            d.tokens.append(token)
        if self.call_id in d.tokens:
            self._tool_call(d, end)
            return
        text = self.tok.decode(d.tokens)
        if d.grounds is None:
            self._release(d, len(d.tokens))
        else:                                # facts from a tool: check them before they are spoken
            whole = len(text) if end else max(text.rfind(' '), text.rfind('\n'), 0)   # complete words
            if whole > d.checked:
                fix = (harness.guard_refusal(text[:whole])
                       or harness.guard_ungrounded(text[:whole], d.grounds, user_text=d.user_text))
                if fix:
                    self._guard_failed(d, fix, text[:whole])
                    return
                d.checked = whole
            upto = whole if end else self._held_from(text, whole)
            n = len(d.tokens)
            while n > d.released and len(self.tok.decode(d.tokens[:n])) > upto:
                n -= 1
            self._release(d, n)
        if end:
            d.done = True

    def _held_from(self, text, whole):
        """From which character on the words have to wait, although they passed the checks.

        A refusal ("I can't access ...") or a number in groups ("1 083") shows only after a few
        words. Holding the last three words back at all times covers that, but it also delays every
        other word, and a year takes five tokens. Needed is less: the first three words, because an
        answer that fails there is written again and nothing of it may have been spoken, and later
        only an ending that can still turn into one of the two.
        """
        words = [m.start() for m in WORD.finditer(text[:whole])]
        if not self.hold_needed:
            return max(words[-HOLD_WORDS:][:1] or [0])
        if len(words) < HOLD_WORDS:
            return 0
        refusal = MAYBE_REFUSAL.search(text[:whole])
        held = refusal.start() if refusal else whole
        rest = text[whole:].strip()
        if text[:whole].rstrip()[-1:].isdigit() and (not rest or rest[0].isdigit()):
            held = min(held, words[-1])
        return held

    def _release(self, d, upto):
        d.out.extend(d.tokens[d.released:upto])
        d.released = max(d.released, upto)
        if d.released_s is None and d.released:
            d.released_s, d.tokens_before = time.monotonic() - d.t0, len(d.tokens)

    def _guard_failed(self, d, fix, text):
        print(f'[base] guard: {text[:120]!r}', file=sys.stderr, flush=True)
        if d.released:                       # the words before it may be spoken already
            del d.tokens[d.released:]
            d.tokens += self._ids(UNSURE)
            d.cache, d.done = None, True
            self._release(d, len(d.tokens))
            return
        if d.attempt == 0:
            self.stats['guard_retries'] += 1
            self._new_draft(correction=fix, attempt=1)
            return
        self.stats['guard_fallbacks'] += 1
        answers = [m['answer'] for m in self._turn() if m.get('answer')]
        self._say(answers[-1] if answers else harness.FALLBACK)

    def _say(self, text):
        """Use this text instead of writing one."""
        self.waiting_tool = None
        d = self.draft = Draft([])
        d.tokens, d.fed, d.done = self._ids(text), ['fixed text'], True
        self.version += 1
        self._release(d, len(d.tokens))

    def _tool_call(self, d, end):
        raw = self.tok.decode(d.tokens)
        before = d.tokens.index(self.call_id)
        if d.grounds is None:
            self._release(d, before)         # "Let me check that."
        if '</tool_call>' not in raw and not end:
            return
        import duplex_xml_call_5090 as XML
        m = re.search(r'<tool_call>\s*(.*?)\s*(?:</tool_call>|$)', raw, flags=re.S)
        call = XML.parse_tool_call(m.group(1)) if m else None
        name = (call or {}).get('name') or ((call or {}).get('function') or {}).get('name')
        args = (call or {}).get('args') or (call or {}).get('arguments') or ((call or {}).get('function') or {}).get('arguments') or {}
        d.done = True
        del d.tokens[before:]
        d.released = min(d.released, before)
        if not name or any(m.get('envelope') for m in self._turn()):
            if not d.out and not d.released:
                self._say(harness.FALLBACK)  # not a usable call, or a second one in a row
            return
        self.waiting_tool = (str(name), time.monotonic())
        self.emit({'op': 'stream_tool', 'name': str(name), 'args': args})


def brief(result):
    """What the model reads of a web result: the search service's answer and its best source.

    The answer is made from the sources, and the model repeats it. Three long excerpts only took
    time: 470 to 650 tokens in 5 to 7 turns on the GPU before the first word. Without an answer,
    or when the answer only says that it does not know, all excerpts stay.
    """
    if not isinstance(result, dict) or not isinstance(result.get('results'), list):
        return result
    answer = str(result.get('answer') or '')
    if not answer or NO_ANSWER.search(answer):
        return result
    rows = [row for row in result['results'] if isinstance(row, dict)][:1]
    return {**result, 'results': [{**row, 'excerpt': cut(row.get('excerpt'), EXCERPT_CHARS)} for row in rows]}


def cut(text, length):
    """Whole words only: half a number would be a wrong number."""
    text = str(text or '')
    return text if len(text) <= length else text[:length + 1].rsplit(' ', 1)[0]


def flat_result(result):
    """A web result with all its sources, one line each; other results as they are."""
    if not isinstance(result, dict) or not isinstance(result.get('results'), list):
        return result if isinstance(result, dict) else {'value': result}
    out = {k: v for k, v in result.items() if k not in ('results', 'source', 'query') and v not in (None, '')}
    for i, row in enumerate(result['results'], 1):
        if isinstance(row, dict):
            out[f'source_{i}'] = f'{row.get("title") or row.get("url") or ""}: {row.get("excerpt") or ""}'
    return out


def clean(text):
    """What is said and shown: no markdown, one line. Grows only at its end."""
    return re.sub(r'\s+', ' ', MARKUP.sub('', text)).strip().rstrip('\ufffd')
