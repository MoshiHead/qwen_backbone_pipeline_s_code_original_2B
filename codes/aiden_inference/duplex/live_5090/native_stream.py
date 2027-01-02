"""Native full-duplex server path: s37 thinker + CV2 streaming talker worker.

This module keeps the browser protocol (`page.html`) compatible while replacing
the old stage2 Brain + Qwen-TTS turn loop with one streaming worker:
  microphone 16k PCM -> StreamLane -> stream_worker.py (Qwen s37 + CV2 bridge + CosyVoice2)
  streamed 24k PCM + partial/final text + floor/tool events -> browser
The server-side harness (Tavily search routing, compact envelopes, mock tools,
session topic/history) is kept in `NativeConnection` so live search/tool behaviour
still routes through the same harness conventions.
"""
from __future__ import annotations

import asyncio
import base64
import json
import os
import re
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
from aiohttp import WSMsgType, web

import live_session as LS
import harness
import turn_control as TC
from transcript_stream import TranscriptTracker, hypothesis_words

RATE = 16000
FLOORS = ['LISTEN', 'RESPOND', 'CONTINUE', 'YIELD', 'BACKCHANNEL']
CTRL_FOR_FLOOR = {
    0: '<|listen|>', 1: '<|respond|>', 2: '<|continue|>',
    3: '<|yield|>', 4: '<|continue|>',
}


class ProtectedLaneQueue:
    """Bounded worker->controller queue that never evicts control events.

    Audio is dropped first under pressure, then volatile partial-text updates.
    Completion, reply, cancellation, tool, floor and error events are retained
    even if the control backlog grows past the nominal size.
    """

    def __init__(self, maxsize: int = 512):
        self.maxsize = max(1, int(maxsize))
        self._items: deque = deque()
        self._event = asyncio.Event()
        self.dropped_audio = 0
        self.dropped_partial = 0
        self.control_overflow = 0

    def qsize(self) -> int:
        return len(self._items)

    def _drop_one(self, op: str) -> bool:
        for i, item in enumerate(self._items):
            if isinstance(item, dict) and item.get('op') == op:
                del self._items[i]
                return True
        return False

    def put_nowait(self, msg: dict):
        op = msg.get('op') if isinstance(msg, dict) else None
        if len(self._items) >= self.maxsize:
            if op == 'stream_audio':
                self.dropped_audio += 1
                return
            if self._drop_one('stream_audio'):
                self.dropped_audio += 1
            elif op == 'stream_text':
                self.dropped_partial += 1
                return
            elif self._drop_one('stream_text'):
                self.dropped_partial += 1
            else:
                # Keep protected events: terminal/tool/state messages are more
                # important than a strict queue-size bound.
                self.control_overflow += 1
        self._items.append(msg)
        self._event.set()

    async def get(self):
        while True:
            if self._items:
                item = self._items.popleft()
                if not self._items:
                    self._event.clear()
                return item
            self._event.clear()
            await self._event.wait()


def validate_tool_call(name, args) -> tuple[str, dict] | None:
    """Accept only known tools with complete, bounded string arguments."""
    if not isinstance(name, str) or not isinstance(args, dict):
        return None
    name = name.strip()
    specs = {
        'get_weather': (('city', 'date'), ('city', 'date')),
        'search_local_docs': (('query',), ('query',)),
        'calculate': (('expression',), ('expression',)),
        'web_search': (('query',), ('query',)),
    }
    if name not in specs:
        return None
    required, allowed = specs[name]
    clean = {}
    for k, v in args.items():
        if k not in allowed:
            continue
        if not isinstance(v, (str, int, float)):
            return None
        s = str(v).strip()
        if not s or len(s) > 256:
            return None
        clean[k] = s
    if any(not str(clean.get(k, '')).strip() for k in required):
        return None
    if name == 'get_weather':
        for k in required:
            if len(clean[k]) > 80:
                return None
    return name, clean


DATE_PHRASES = ('next week', 'this weekend', 'tomorrow', 'today', 'tonight',
                'monday', 'tuesday', 'wednesday', 'thursday', 'friday',
                'saturday', 'sunday', 'weekend')


def relative_date_from_text(text: str) -> str | None:
    """Extract an explicit relative/day phrase from the latest user utterance.

    The corpus labels weather dates as these canonical lowercase phrases, while
    a base Qwen route may emit an approximate ISO date. Grounding the argument
    back to what the user actually said avoids accepting a guessed calendar day.
    """
    t = re.sub(r'\s+', ' ', str(text or '').lower())
    for phrase in DATE_PHRASES:
        if re.search(rf'\b{re.escape(phrase)}\b', t):
            return phrase
    return None


def make_envelope(name: str, args: dict, result: dict) -> str:
    """Compact `<tool_response>` envelope for the streaming thinker (kind 2)."""
    if not isinstance(result, dict):
        return ''
    payload = {}
    status = result.get('status')
    if status and status != 'ok':
        payload['status'] = status
    for k in ('temperature_c', 'precipitation_chance_percent', 'wind_kph',
              'condition', 'city', 'date', 'expression', 'query'):
        if result.get(k) not in (None, ''):
            payload[k] = result[k]
    for k in ('value', 'result', 'policy', 'message', 'answer', 'sources'):
        if result.get(k) not in (None, ''):
            if k == 'answer' and isinstance(result[k], str):
                payload[k] = result[k][:320]
            else:
                payload[k] = result[k]
    if name == 'calculate' and result.get('result') is not None:
        payload['value'] = result['result']
    # The thinker reads 2 tokens per 80 ms tick. Answer plus both excerpts was 289 tokens,
    # almost 12 s before it could reply. The page still shows the full result; the thinker
    # gets the answer and its first source, and the excerpts only if there is no answer.
    extras = (('source_1',) if payload.get('answer')
              else ('source_1', 'excerpt_1', 'source_2', 'excerpt_2'))
    for k in extras:
        if result.get(k):
            payload[k] = str(result[k])[:220]
    for k in ('query',):
        if k in args and k not in payload and args[k]:
            payload[k] = args[k]
    body = json.dumps({'name': name, 'result': payload},
                      separators=(',', ': '), ensure_ascii=False)
    return f'<tool_response>\n{body}\n</tool_response>'


class StreamLane:
    """Subprocess wrapper around stream_worker.py with an async event queue."""

    def __init__(self, python: str, script: str, ckpt: str,
                 bridge_ckpt: str | None = None, hop_tok: int = 12,
                 steps: int = 4, ctx_toks: int = 50, tick_s: float = 0.16,
                 extra_args: list[str] | None = None):
        self.python, self.script, self.ckpt = python, script, ckpt
        self.bridge_ckpt = bridge_ckpt
        self.hop_tok, self.steps, self.ctx_toks, self.tick_s = (
            int(hop_tok), int(steps), int(ctx_toks), float(tick_s))
        self.extra_args = list(extra_args or [])
        self.proc = None
        self.reader = None
        self.writer = None
        self.ready = asyncio.Event()
        self.queue = ProtectedLaneQueue(512)
        self.out = deque()
        self.out_event = asyncio.Event()
        self.out_limit = 4096
        self.dropped_audio = 0
        self.out_control_overflow = 0
        self.closing = False
        self.pending: dict[int, asyncio.Future] = {}
        self.next_id = 1
        self.dead = False
        self.info = {}
        self.load_s = 0.0

    async def start(self):
        cmd = [self.python, '-u', self.script, '--ckpt', self.ckpt,
               '--hop-tok', str(self.hop_tok), '--steps', str(self.steps),
               '--ctx-toks', str(self.ctx_toks), '--tick-s', str(self.tick_s)]
        if self.bridge_ckpt:
            cmd += ['--bridge-ckpt', self.bridge_ckpt]
        cmd += self.extra_args
        self.proc = await asyncio.create_subprocess_exec(
            *cmd, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=None, limit=64 * 1024 * 1024)
        self.reader = asyncio.create_task(self._reader())
        self.writer = asyncio.create_task(self._writer())
        ready = asyncio.create_task(self.ready.wait())
        try:
            await asyncio.wait((ready, self.reader), timeout=300,
                               return_when=asyncio.FIRST_COMPLETED)
            if not self.ready.is_set():
                raise RuntimeError('stream worker did not become ready')
        finally:
            ready.cancel()
        self.send({'op': 'rate', 'role': 'user', 'rate': RATE})

    async def _writer(self):
        assert self.proc and self.proc.stdin
        while True:
            await self.out_event.wait()
            closing = False
            while self.out:
                obj = self.out.popleft()
                if obj is None:
                    closing = True
                    break
                try:
                    self.proc.stdin.write((json.dumps(obj) + '\n').encode())
                    await self.proc.stdin.drain()
                except Exception:
                    self.dead = True
                    return
            if closing:
                return
            if not self.out:
                self.out_event.clear()

    def _queue_out(self, obj):
        if obj is None:
            self.out.append(None)
            self.out_event.set()
            return
        if len(self.out) >= self.out_limit:
            if isinstance(obj, dict) and obj.get('op') == 'audio':
                self.dropped_audio += 1
                return
            # Control/transcript messages are never evicted by overflow.  Make
            # room by discarding the oldest queued audio first; if none exists,
            # keep the message and count the exceptional control backlog.
            for i, item in enumerate(self.out):
                if isinstance(item, dict) and item.get('op') == 'audio':
                    del self.out[i]
                    self.dropped_audio += 1
                    break
            else:
                self.out_control_overflow += 1
        self.out.append(obj)
        self.out_event.set()

    def send(self, obj: dict):
        if self.dead or self.proc is None or self.closing:
            return
        self._queue_out(obj)

    def feed_user(self, pcm: bytes):
        if not pcm:
            return
        self.send({'op': 'audio', 'role': 'user',
                   'pcm': base64.b64encode(pcm).decode('ascii')})

    async def _reader(self):
        assert self.proc and self.proc.stdout
        while True:
            line = await self.proc.stdout.readline()
            if not line:
                self.dead = True
                print('[stream] worker stdout closed', flush=True)
                break
            try:
                msg = json.loads(line.decode('utf-8', 'replace'))
            except ValueError:
                print('[stream] non-json stdout:', line[:160], flush=True)
                continue
            op = msg.get('op')
            if op == 'ready':
                self.info = msg
                self.load_s = float(msg.get('load_s') or 0.0)
                self.ready.set()
                print(f'STREAM_READY step={msg.get("step")} load_s={self.load_s}', flush=True)
                continue
            if op in ('rate_ok', 'reset_ok', 'user_text'):
                continue
            if op in ('route_result', 'state'):
                rid = msg.get('id')
                fut = self.pending.pop(rid, None) if rid is not None else None
                if fut is not None and not fut.done():
                    fut.set_result(msg)
                continue
            self.queue.put_nowait(msg)
        if not self.ready.is_set():
            print('[stream] worker exited before ready', flush=True)

    async def route(self, text: str, tools: list | None = None,
                    system: str | None = None, timeout: float = 15.0) -> dict:
        if self.dead or not self.proc or not self.ready.is_set():
            return {}
        rid = self.next_id
        self.next_id += 1
        fut = asyncio.get_running_loop().create_future()
        self.pending[rid] = fut
        obj = {'op': 'route', 'id': rid, 'text': text}
        if tools is not None:
            obj['tools'] = tools
        if system is not None:
            obj['system'] = system
        self.send(obj)
        try:
            return await asyncio.wait_for(fut, timeout)
        except asyncio.TimeoutError:
            self.pending.pop(rid, None)
            return {}

    async def close(self):
        if self.proc:
            if not self.dead:
                self._queue_out({'op': 'bye'})
            self.closing = True
            self._queue_out(None)
            try:
                await asyncio.wait_for(self.proc.wait(), 5)
            except asyncio.TimeoutError:
                self.proc.kill()
                await self.proc.wait()
            self.dead = True
            if self.writer:
                try:
                    await asyncio.wait_for(self.writer, 2)
                except Exception:
                    pass


class NativeConnection:
    """Browser WebSocket connection for the native streaming worker."""

    # Turn rules, see "turns" below. The values are read from the environment in __init__.
    spoken_stop = True               # AIDEN_SPOKEN_STOP
    replace_answers = True           # AIDEN_INTERRUPT=replace | queue
    barge_in_words = 3               # AIDEN_BARGE_IN_WORDS
    join_s = 8.0                     # AIDEN_JOIN_SPEECH_S
    hold_audio = True                # AIDEN_HOLD_WHILE_TALKING
    text_with_voice = False          # AIDEN_TEXT_WITH_VOICE, on by default, see _init_turns
    ignore_nods = True               # AIDEN_IGNORE_NODS
    barge_in_check_s = 0.19          # AIDEN_BARGE_IN_CHECK_S
    question = None                  # the last request, until its answer has been played
    last_pcm_at = 0.0
    spoken_text = ''                 # of the answer that is being played
    releasing = False

    def __init__(self, demo, ws):
        self.demo, self.ws = demo, ws
        self.epoch = 1
        self.closed = False
        self.send_lock = asyncio.Lock()
        self.pcm = bytearray()
        self.pre = deque(maxlen=8)
        self.in_utt = False
        self.quiet = 0
        self.voiced = 0
        self.asr_rev = 0
        self.partial_bytes_done = 0
        self.partial_task = None
        # Final-only thinker transcript is the safe default: final revisions
        # cannot retract tokens already consumed by the streaming thinker.
        self.feed_partial_asr = os.environ.get('AIDEN_ASR_FEED_PARTIAL', '0') == '1'
        self.speech_gen = 0
        self._init_transcript_state()
        self._init_turns()
        self.input_jobs = set()
        self.streaming = False
        self.responses: dict[int, dict] = {}
        self.retired_responses: deque = deque(maxlen=256)
        self.active_response_id = None
        self.latest_response_id = 0
        shared_stops = getattr(demo, '_pending_stop_ids', None)
        if shared_stops is None:
            shared_stops = set()
            try:
                setattr(demo, '_pending_stop_ids', shared_stops)
            except Exception:
                pass
        # A previously closed connection may have queued Stop after leaving
        # events from its old response in the shared lane queue.  Ignore those
        # events until the worker acknowledges every outstanding Stop.
        self.pending_stop_ids = set(shared_stops)
        self._disconnect_stop_sent = False
        self.drain_grace_s = max(0.0, float(os.environ.get('AIDEN_DRAIN_GRACE_S', '3.0')))
        self.playback_drain_timeouts = 0
        self.stale_events_ignored = 0
        self.turn_seq = 0
        self.partial_text = ''
        self.last_floor = 0
        self.last_tool_at = 0.0
        self.turn_tool_done = False
        state = getattr(demo, 'session', None) or {}
        self.topic_subject = state.get('subject')
        self.topic_aspect = state.get('aspect')
        self.flat_history = state.setdefault('history', [])
        self.pump_task = asyncio.create_task(self._pump())
        self.finishing = set()

    async def send(self, kind: str, **payload):
        if self.ws.closed:
            return
        async with self.send_lock:
            await self.ws.send_json({'type': kind, **payload})

    async def _pump(self):
        while not self.closed:
            msg = await self.demo.stream.queue.get()
            try:
                await self.on_lane(msg)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                print('[native] event error', repr(exc), flush=True)

    def _ensure_responses(self):
        if not hasattr(self, 'responses'):
            self.responses = {}
        if not hasattr(self, 'active_response_id'):
            self.active_response_id = None
        if not hasattr(self, 'latest_response_id'):
            self.latest_response_id = 0
        if not hasattr(self, 'retired_responses'):
            self.retired_responses = deque(maxlen=256)
        if not hasattr(self, 'pending_stop_ids'):
            self.pending_stop_ids = set()
        if not hasattr(self, 'stale_events_ignored'):
            self.stale_events_ignored = 0
        if not hasattr(self, 'drain_grace_s'):
            self.drain_grace_s = max(0.0, float(os.environ.get('AIDEN_DRAIN_GRACE_S', '3.0')))
        if not hasattr(self, 'playback_drain_timeouts'):
            self.playback_drain_timeouts = 0

    def _response_entry(self, rid: int, epoch: int | None = None) -> dict:
        self._ensure_responses()
        st = self.responses.get(rid)
        if st is None:
            st = {'epoch': self.epoch if epoch is None else int(epoch),
                  'audio_s': 0.0, 'done': False, 'drained': False, 'task': None}
            self.responses[rid] = st
        return st

    @staticmethod
    def _cancel_task(task):
        if task is not None and not task.done():
            task.cancel()

    def _drop_response(self, rid: int):
        st = self.responses.pop(rid, None)
        if st is not None:
            self._cancel_task(st.get('task'))
        if getattr(self, 'active_response_id', None) == rid:
            self.active_response_id = None

    def _retire_response(self, rid):
        if rid is None:
            return
        self._ensure_responses()
        rid = int(rid)
        self._drop_response(rid)
        if rid not in self.retired_responses:
            self.retired_responses.append(rid)

    def _clear_responses(self):
        self._ensure_responses()
        for rid in list(self.responses):
            self._retire_response(rid)
        self.responses.clear()
        self.active_response_id = None

    def _request_worker_stop(self, withdraw=False):
        """Send a Stop with an ID the worker echoes after applying it."""
        self._ensure_responses()
        stream = getattr(getattr(self, 'demo', None), 'stream', None)
        if stream is None:
            return
        demo = self.demo
        sid = int(getattr(demo, '_next_stop_id', 0)) + 1
        try:
            setattr(demo, '_next_stop_id', sid)
        except Exception:
            pass
        shared = getattr(demo, '_pending_stop_ids', None)
        if shared is None:
            shared = set()
            try:
                setattr(demo, '_pending_stop_ids', shared)
            except Exception:
                pass
        self.pending_stop_ids.add(sid)
        try:
            shared.add(sid)
        except Exception:
            pass
        stream.send({'op': 'stop', 'stop_id': sid, **({'withdraw': True} if withdraw else {})})

    def _ack_worker_stop(self, stop_id):
        self._ensure_responses()
        if stop_id is None:
            self.pending_stop_ids.clear()
            shared = getattr(getattr(self, 'demo', None), '_pending_stop_ids', None)
            if shared is not None:
                shared.clear()
            return
        try:
            sid = int(stop_id)
        except (TypeError, ValueError):
            return
        self.pending_stop_ids.discard(sid)
        shared = getattr(getattr(self, 'demo', None), '_pending_stop_ids', None)
        if shared is not None:
            shared.discard(sid)

    def _is_stale_response(self, rid, op: str) -> bool:
        """Reject old, cancelled, completed, or regressing response events."""
        if rid is None:
            return False
        self._ensure_responses()
        rid = int(rid)
        if rid in self.retired_responses:
            return True
        if rid < int(self.latest_response_id or 0):
            return True
        st = self.responses.get(rid)
        if st is not None and (st.get('done') or st.get('cancelled')):
            return True
        return False

    def _activate_response(self, rid: int) -> dict | None:
        self._ensure_responses()
        if rid is None:
            return None
        rid = int(rid)
        if self._is_stale_response(rid, 'activate'):
            return None
        old = getattr(self, 'active_response_id', None)
        if old is not None and old != rid:
            self._retire_response(old)
        self.latest_response_id = max(int(self.latest_response_id or 0), rid)
        self.active_response_id = rid
        return self._response_entry(rid)

    async def _finish_response(self, rid: int):
        st = getattr(self, 'responses', {}).get(rid)
        if st is None:
            return
        was_active = getattr(self, 'active_response_id', None) == rid
        self._retire_response(rid)
        if not was_active:
            # An older response must not flip the UI after a newer one started.
            return
        self.active_response_id = None
        self.question = None                     # answered and played
        was_speaking = bool(getattr(self, 'streaming', False))
        self.streaming = False
        self.partial_text = ''
        if was_speaking:
            await self.send('state', state='listening')

    async def _drain_timeout(self, rid: int, delay: float):
        try:
            await asyncio.sleep(max(0.0, float(delay)))
        except asyncio.CancelledError:
            return
        st = getattr(self, 'responses', {}).get(rid)
        if st is None or st.get('drained') or not st.get('done'):
            return
        st['drained'] = True
        st['task'] = None
        self.playback_drain_timeouts = getattr(self, 'playback_drain_timeouts', 0) + 1
        print(f'[native] playback drain timeout response={rid} audio_s={st.get("audio_s", 0):.2f}',
              flush=True)
        await self._finish_response(rid)

    async def _playback_drained(self, rid: int, epoch: int | None = None):
        self._ensure_responses()
        st = self.responses.get(rid)
        if st is None:
            return
        if epoch is not None and int(epoch) != st['epoch']:
            return
        st['drained'] = True
        if st.get('done'):
            await self._finish_response(rid)

    def _begin_response_audio(self, rid: int):
        return self._activate_response(rid)

    def spawn(self, coro):
        async def observe():
            try:
                await coro
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                print('[native] task error', repr(exc), flush=True)
        task = asyncio.create_task(observe())
        self.finishing.add(task)
        task.add_done_callback(self.finishing.discard)
        return task

    # ---------------- per-utterance transcript state ---------------------
    def _init_transcript_state(self):
        self.utterances: dict[int, dict] = {}
        self.final_order: deque[int] = deque()
        self.final_lock = asyncio.Lock()

    def _begin_utterance(self, rev: int):
        st = {
            'rev': rev,
            'gen': self.speech_gen,
            'tracker': TranscriptTracker(
                holdback=1, commit_partials=self.feed_partial_asr),
            'partial_text': '',
            'worker_started': False,
            'worker_words': [],
            'resolved': False,
            'final_text': '',
            'words': [],
            'asr_ms': None,
            'error': None,
            'started': time.monotonic(),
            'ended': None,
            'has_words': False,      # the speech recognition has found at least one word
            'cut': False,            # this utterance has already silenced Aiden
            'prefix': '',            # the unanswered request that this utterance continues
            'over': bool(getattr(self, 'streaming', False)),     # it began while Aiden was audible
        }
        self.utterances[rev] = st
        self.final_order.append(rev)
        return st

    def _clear_transcripts(self):
        self.speech_gen += 1
        self.utterances.clear()
        self.final_order.clear()

    def _resolve_utterance(self, rev: int, *, text: str = '',
                           words: list | None = None, asr_ms=None,
                           error=None) -> bool:
        st = self.utterances.get(rev)
        if st is None or st['resolved']:
            return False
        final_text = str(text or '').strip()
        final_words = list(words or ([] if not final_text else final_text.split()))
        st['resolved'] = True
        st['final_text'] = final_text
        st['words'] = final_words
        st['asr_ms'] = asr_ms
        st['error'] = error
        st['final_revision'] = st['tracker'].final(
            final_words, text=final_text)['revision']
        return True

    def _pop_ready_finals(self):
        ready = []
        while self.final_order:
            rev = self.final_order[0]
            st = self.utterances.get(rev)
            if st is None:
                self.final_order.popleft()
                continue
            if not st['resolved']:
                break
            self.final_order.popleft()
            self.utterances.pop(rev, None)
            ready.append(st)
        return ready

    async def _deliver_final(self, st: dict):
        rev = st['rev']
        text = shown = st['final_text']
        words = st['words']
        partial_fed = bool(st['worker_started'])
        if not text and not partial_fed:
            text = self._lost_request(st)        # it was only a noise: answer the request after all
            if text:
                await self._ask(text, text.split(), rev=rev)
                self._new_turn(text)
        if not shown:
            if partial_fed:
                self.demo.stream.send({'op': 'words_final', 'text': '', 'words': words,
                                       'start': False, 'end': True, 'rev': rev})
            if st['partial_text']:
                await self.send('user_partial', epoch=self.epoch, rev=rev, text='')
            return
        if os.environ.get('STREAM_DEBUG') == '1':
            print(f'[native] final rev={rev} partial_fed={partial_fed} '
                  f'revision={st.get("final_revision")} text={text!r}', flush=True)
        text, cleared = await self._take_turn(st, text, partial_fed)
        if not text:                             # a command, or a sentence that only begins
            await self.send('user', text=shown, asr_ms=st['asr_ms'], rev=rev)
            return
        if text != shown:
            words = text.split()
        await self._ask(text, words, rev=rev, start=cleared or not partial_fed)
        await self._user_text(text, source='voice', asr_ms=st['asr_ms'], rev=rev,
                              **({'shown': shown} if shown != text else {}))

    # ---------------- turns -----------------------------------------------
    # A pause of 0.56 s ends an utterance, and people pause longer than that inside one
    # request. Waiting longer would slow down every answer. So an utterance is answered at
    # once, and taken back if the user goes on speaking before Aiden is heard.
    def _init_turns(self):
        env = os.environ.get
        self.spoken_stop = env('AIDEN_SPOKEN_STOP', '1') != '0'
        self.replace_answers = env('AIDEN_INTERRUPT', 'replace') != 'queue'
        self.barge_in_words = int(env('AIDEN_BARGE_IN_WORDS', '3'))
        self.join_s = float(env('AIDEN_JOIN_SPEECH_S', '8'))
        self.hold_audio = env('AIDEN_HOLD_WHILE_TALKING', '1') != '0'
        self.text_with_voice = env('AIDEN_TEXT_WITH_VOICE', '1') != '0'
        self.ignore_nods = env('AIDEN_IGNORE_NODS', '1') != '0'
        self.barge_in_check_s = max(0.1, float(env('AIDEN_BARGE_IN_CHECK_S', '0.19')))
        self.question = None
        self.held = deque()          # events of an answer that waits until the user is quiet

    def _held(self):
        if not hasattr(self, 'held'):
            self.held = deque()
        return self.held

    def _answer_open(self):
        """Something of an answer may still be written, spoken or played."""
        return bool(self.question is not None or getattr(self, 'streaming', False) or self._held()
                    or getattr(self, 'active_response_id', None) is not None)

    def _continues(self, started):
        """Does an utterance that began at `started` go on with the last request?

        Yes if Aiden's answer was not audible yet. Nobody reacts within 0.4 s, so speech
        that begins just after Aiden's first sound was on its way already.
        """
        q = self.question
        if q is None or q['source'] != 'voice' or not self.join_s or started - q['at'] > self.join_s:
            return False
        return q['heard'] is None or started - q['heard'] < 0.4

    async def _take_turn(self, st, text, partial_fed):
        """A complete utterance: (what to answer, has the worker been cleared for it?)"""
        stopped = False
        if self.spoken_stop:
            stopped, text = TC.split_stop(text)
        if stopped:
            if self._answer_open() or not st['cut']:
                await self._stop_answer('spoken stop')
            return text, True
        cleared = st['cut']
        if self.replace_answers:
            if (getattr(self, 'streaming', False) and not partial_fed and
                    (TC.is_backchannel(text) or TC.is_echo(text, self.spoken_text))):
                return '', cleared               # "yeah", or Aiden's own voice: it goes on
            if (self.ignore_nods and not partial_fed and not st['cut'] and self.question is None
                    and not getattr(self, 'streaming', False)
                    and (TC.asks_nothing(text, st['over'], self.spoken_text)
                         or st['over'] and TC.is_echo(text, self.spoken_text))):
                return '', cleared               # the same, but Aiden has finished meanwhile
            if self._answer_open():
                await self._replace_answer(st)
                cleared = True
        text = TC.join(st['prefix'], text)
        if self.join_s and not partial_fed and TC.is_filler(text):
            self.question = {'text': text, 'source': 'voice', 'at': time.monotonic(),
                             'heard': None, 'asked': False, 'lost': False}
            return '', cleared
        return text, cleared

    async def _ask(self, text, words, *, rev, start=True):
        self.demo.stream.send({'op': 'words_final', 'text': text, 'words': words,
                               'start': start, 'end': True, 'rev': rev})
        self.question = {'text': text, 'source': 'voice', 'at': time.monotonic(),
                         'heard': None, 'asked': True, 'lost': False}

    async def _replace_answer(self, st):
        """A new utterance: drop the answer under way, or take back the request it continues."""
        q = self.question
        goes_on = self._continues(st['started'])
        if goes_on:
            st['prefix'] = q['text']
        if q is not None and not q['asked'] and not getattr(self, 'streaming', False):
            self.question = None                 # the worker does not know it yet
            return
        await self._stop_answer('you went on speaking' if goes_on else 'interrupted', withdraw=goes_on)

    async def _barge_in(self, st, text):
        """First words of an utterance while Aiden is audible: silence it now, not at the end."""
        st['has_words'] = True
        if st['cut'] or not getattr(self, 'streaming', False):
            return
        if self.spoken_stop and TC.is_stop(text):
            st['cut'] = True
            await self._stop_answer('spoken stop')
        elif (self.replace_answers and self.barge_in_words > 0
                and TC.wants_floor(text, self.spoken_text, self.barge_in_words)):
            st['cut'] = True
            await self._replace_answer(st)

    def _lost_request(self, st):
        """The utterance had no words after all. What was cancelled because of it?"""
        q = self.question
        if st['prefix']:
            return st['prefix']
        if q is not None and q['lost'] and q['heard'] is None:
            self._request_worker_stop(withdraw=True)
            return q['text']
        return ''

    def _user_talking(self):
        """Is the user in the middle of an utterance, or is its transcript still on the way?

        Sound without words counts for 0.9 s only. Otherwise a noisy room would mute Aiden.
        """
        now = time.monotonic()
        if getattr(self, 'in_utt', False) and now - self.last_pcm_at < 0.5:
            st = self.utterances.get(self.asr_rev)
            if st is not None and (st['has_words'] or self.voiced >= 0.1 * RATE and now - st['started'] < 0.9):
                return True
        return any(u['ended'] is not None and not u['resolved'] and now - u['ended'] < 5.0
                   for u in getattr(self, 'utterances', {}).values())

    async def _release_held(self):
        """Start the waiting answer once the user is quiet. A new utterance clears it instead."""
        while self._held() and not self.closed:
            if self._user_talking():
                await asyncio.sleep(0.04)
                continue
            self.releasing = True
            try:
                while self.held:
                    await self._lane_event(self.held.popleft())
            finally:
                self.releasing = False

    async def _stop_answer(self, reason, *, mic=False, withdraw=False):
        """Cancel text, speech and everything that is queued. `mic`: also forget what the user
        is saying now (Stop button). `withdraw`: the request will be asked again, completed."""
        old_epoch = self.epoch
        shown = mic or not withdraw or getattr(self, 'streaming', False) \
            or getattr(self, 'active_response_id', None) is not None
        self._held().clear()
        self.question = None
        if mic:
            self.asr_rev += 1
            self.in_utt = False
            self.pcm.clear()
            self._clear_transcripts()
            self.partial_task = None
        self._retire_response(getattr(self, 'active_response_id', None))
        self._clear_responses()
        self.epoch += 1
        self.turn_seq = getattr(self, 'turn_seq', 0) + 1
        self.streaming = False
        self.partial_text = ''
        self._request_worker_stop(withdraw=withdraw)
        if mic:
            await self.send('user_partial', epoch=self.epoch, rev=self.asr_rev, text='')
        if shown:
            # Cancel the audio epoch that was actually being played. Using the
            # new epoch here would make the browser blacklist the next reply.
            await self.send('cancel', epoch=old_epoch, reason=reason)
            await self.send('state', state='listening')

    async def _flush_ready_finals(self):
        async with self.final_lock:
            while True:
                ready = self._pop_ready_finals()
                if not ready:
                    return
                for st in ready:
                    if self.closed or st['gen'] != self.speech_gen:
                        continue
                    await self._deliver_final(st)

    # ---------------- audio / endpointing --------------------------------
    def pcm_frame(self, pcm: bytes):
        if self.closed or not pcm or len(pcm) % 2:
            return
        if len(pcm) > 8192:
            pcm = pcm[-8192:]
        self.last_pcm_at = time.monotonic()
        # every mic chunk goes to the streaming worker
        self.demo.stream.feed_user(pcm)
        # light energy endpointer for the ASR lane (the worker owns the floor)
        x = np.frombuffer(pcm, dtype='<i2').astype(np.float32)
        voiced = float(np.sqrt(np.mean(x * x))) > 360.0
        if not self.in_utt:
            self.pre.append(pcm)
            if not voiced:
                return
            self.in_utt = True
            self.quiet = 0
            self.voiced = len(x)
            self.pcm = bytearray(b''.join(self.pre))
            self.pre.clear()
            # New utterance id: late finals from the previous utterance may
            # still arrive, but they stay ordered ahead of this one.
            self.asr_rev += 1
            self._begin_utterance(self.asr_rev)
            self.partial_bytes_done = 0
            self.partial_task = None
        else:
            self.pcm.extend(pcm)
            if voiced:
                self.voiced += len(x)
                self.quiet = 0
            else:
                self.quiet += len(x)
        # incremental partial ASR so word commits arrive during speech (the
        # corpus commits words ~0.6 s after they are spoken; waiting for the
        # endpoint feeds the thinker words after it already decided the floor).
        if self.in_utt and (self.partial_task is None or self.partial_task.done()):
            # Over Aiden's voice the words are checked twice as often, so that it stops sooner.
            st = self.utterances.get(self.asr_rev)
            hurry = self.partial_bytes_done and getattr(self, 'streaming', False) and st and not st['cut']
            every = min(0.38, self.barge_in_check_s) if hurry else 0.38
            if len(self.pcm) - self.partial_bytes_done >= int(every * RATE * 2):
                self.partial_bytes_done = len(self.pcm)
                self.partial_task = self.spawn(
                    self._partial_asr(bytes(self.pcm), self.asr_rev))
        if self.quiet >= int(0.56 * RATE) or len(self.pcm) >= 28 * RATE * 2:
            rev = self.asr_rev
            pcm_bytes = bytes(self.pcm)
            voiced_n = self.voiced
            self.pcm.clear()
            self.in_utt = False
            self.quiet = 0
            self.voiced = 0
            self.partial_task = None
            if rev in self.utterances:
                self.utterances[rev]['ended'] = time.monotonic()
            if len(pcm_bytes) >= int(0.11 * RATE) * 2 and voiced_n >= int(0.25 * RATE):
                self.spawn(self._transcribe(pcm_bytes, rev))
            else:
                # Silence/short blip: close this utterance so later finals are
                # not blocked behind an utterance that will never run ASR.
                self._resolve_utterance(rev, text='', words=[])
                self.spawn(self._flush_ready_finals())

    async def _partial_asr(self, pcm: bytes, rev: int):
        if self.closed or rev not in self.utterances:
            return
        try:
            res = await self.demo.input.call(LS.audio_payload(pcm, 'partial'))
        except Exception:
            return
        if (self.closed or rev != self.asr_rev or not self.in_utt):
            return
        st = self.utterances.get(rev)
        if st is None or st['resolved']:
            return
        text = str(res.get('text') or '').strip()
        words = hypothesis_words(res, text)
        if not words and not text:
            return
        if res.get('speech', True):              # the recogniser invents words for a cough
            await self._barge_in(st, text or ' '.join(str(w) for w in words))
        upd = st['tracker'].partial(words, text=text)
        if upd['visible_text'] and upd['visible_text'] != st['partial_text']:
            st['partial_text'] = upd['visible_text']
            await self.send('user_partial', epoch=self.epoch, rev=rev,
                            text=upd['visible_text'])
        if upd['delta'] and self.feed_partial_asr:
            start = not st['worker_started']
            st['worker_started'] = True
            st['worker_words'] = list(upd['committed'])
            if os.environ.get('STREAM_DEBUG') == '1':
                print(f'[native] partial rev={rev} delta={upd["delta"]} '
                      f'total={len(st["worker_words"])}', flush=True)
            self.demo.stream.send({'op': 'words', 'words': upd['delta'],
                                   'start': start, 'end': False, 'rev': rev})

    async def _transcribe(self, pcm: bytes, rev: int):
        if self.closed or rev not in self.utterances:
            return
        try:
            res = await self.demo.input.call(LS.audio_payload(pcm, 'asr'))
        except Exception as exc:
            print('[native] asr failed', repr(exc), flush=True)
            self._resolve_utterance(rev, text='', words=[], error=repr(exc))
            await self._flush_ready_finals()
            return
        if self.closed or rev not in self.utterances:
            return
        text = str(res.get('text') or '').strip()
        words = hypothesis_words(res, text)
        self._resolve_utterance(rev, text=text, words=words, asr_ms=res.get('ms'))
        await self._flush_ready_finals()

    async def _user_text(self, text: str, *, source='voice', asr_ms=None,
                         rev=None, shown=None):
        await self.send('user', text=shown or text, asr_ms=asr_ms, rev=rev)
        self.flat_history.append({'role': 'user', 'content': text})
        if len(self.flat_history) > 80:
            del self.flat_history[:-80]
        self._new_turn(text)

    def _new_turn(self, text):
        # New utterance starts a new tool-execution epoch. Any in-flight tool
        # call or search from the previous utterance must not inject a result
        # into the new turn.
        self.turn_seq += 1
        self.turn_tool_done = False
        turn_seq = self.turn_seq
        # Fit the existing harness search router + LoRA-off native XML tool
        # routing on the SAME backbone (zero extra VRAM).
        self.spawn(self._route_and_run(text, self.epoch, turn_seq))

    # ---------------- harness search routing ------------------------------
    def _search_query(self, text):
        if (LS.NO_WEB.search(text) or LS.META_TALK.search(text)
                or LS.SMALL_TALK.search(text)):
            return None
        try:
            q = LS.requested_search(text, self.flat_history)
        except Exception:
            q = None
        subject = LS.search_subject(text)
        aspect = LS.search_aspect(text, self.topic_aspect)
        asked = bool(LS.VALUE_WORDS.search(text)) or bool(LS.WEATHER.search(text))
        is_q = re.match(r'^\s*(?:who|what|when|where|which|how|why)\b', text, re.I)
        short = subject and len(text.split()) <= 4 and not is_q
        if q is None and not (asked or short):
            return None
        if (q is not None or asked) and subject:
            self.topic_subject = subject
        if (q is not None or asked) and aspect:
            self.topic_aspect = aspect
        state = getattr(self.demo, 'session', None)
        if state is not None:
            state['subject'] = self.topic_subject
            state['aspect'] = self.topic_aspect
        if q is not None:
            return q
        if LS.WEATHER.search(text):
            return None
        if self.topic_subject and (asked or short):
            return f'{self.topic_subject} {self.topic_aspect or "price"} today'.lower()[:256]
        return None

    def _base_answers(self):
        """The worker's base model writes the answers and asks for tools itself."""
        return (getattr(self.demo.stream, 'info', None) or {}).get('answers') == 'base'

    def _send_tool_result(self, name, args, result, envelope, full=None):
        tool = {'name': name, 'args': args, 'result': result, 'envelope': envelope}
        if self._base_answers():
            # The base model gets everything that was found. The thinker only has to know
            # that something came back, and reads 2 tokens per step: keep its part short.
            tool['full'] = full if full is not None else result
            short = str(result.get('answer') or result.get('message') or result.get('status') or '')[:100]
            tool['envelope'] = make_envelope(name, {}, {'answer': short} if short else result)
        self.demo.stream.send({'op': 'tool_result', 'tool': tool})

    async def _route_and_run(self, text: str, epoch: int, turn_seq: int):
        def stale():
            return self.closed or epoch != self.epoch or turn_seq != self.turn_seq
        # 1) Harness web_search route (Tavily)
        q = self._search_query(text)
        if stale():
            return
        if q and self.demo.web_search:
            self.last_tool_at = time.monotonic()
            self.turn_tool_done = True
            if self._base_answers():
                self.demo.stream.send({'op': 'tool_pending', 'name': 'web_search'})
            await self._run_search(q, epoch, turn_seq=turn_seq)
            return
        if self._base_answers():
            return                       # a tool call, if any, comes as `stream_tool`
        # 2) Native duplex fc_dec gets first refusal on ordinary tool calls.
        # Give its tool tick/FC decoder time to arrive before falling back to
        # the LoRA-off XML router, otherwise the fallback would steal the turn.
        # A worker without tool heads (the 2B one) says so; waiting for it only adds delay.
        native_tools = (getattr(self.demo.stream, 'info', None) or {}).get('native_tools', True)
        if q is None and native_tools:
            await asyncio.sleep(0.9)
            if stale() or self.turn_tool_done or \
                    (time.monotonic() - self.last_tool_at < 2.0):
                return
        elif self.turn_tool_done or (time.monotonic() - self.last_tool_at < 2.0):
            return
        res = await self.demo.stream.route(text)
        if stale() or not res:
            return
        # A native stream_tool may have claimed this turn while route() was
        # waiting on the GPU. Do not execute a second fallback call.
        if self.turn_tool_done or (time.monotonic() - self.last_tool_at < 2.0):
            return
        calls = res.get('tool_calls') or []
        if os.environ.get('STREAM_DEBUG') == '1':
            print(f'[native] route calls={calls} text={str(res.get("text") or "")[:100]!r} ttft={res.get("ttft_ms")}ms', flush=True)
        for c in calls[:2]:
            if stale() or self.turn_tool_done:
                break
            nm = str((c.get('name') or (c.get('function') or {}).get('name') or '')).strip()
            args = (c.get('args')
                    or c.get('arguments')
                    or (c.get('function') or {}).get('arguments')
                    or {})
            if not nm:
                continue
            self.last_tool_at = time.monotonic()
            self.turn_tool_done = True
            await self._handle_tool({'name': nm, 'args': args},
                                    turn_epoch=epoch, turn_seq=turn_seq)
            break

    async def _run_search(self, query: str, epoch: int, *, turn_seq=None):
        q = str(query)[:256]
        await self.send('tool', stage='pending', name='web_search',
                        args={'query': q}, epoch=epoch)
        raw = None
        try:
            raw = await self.demo.web_search(q)
            comp = LS.compact_search(raw)
        except Exception as exc:
            comp = {'status': 'error', 'reason': str(exc)[:120]}
        if self.closed or epoch != self.epoch or (turn_seq is not None and turn_seq != self.turn_seq):
            return
        await self.send('tool', stage='ready', name='web_search', result=comp,
                        epoch=epoch)
        env = make_envelope('web_search', {'query': q}, comp)
        self.flat_history.append({'role': 'tool', 'content': env})
        if env:
            self._send_tool_result('web_search', {'query': q}, comp, env, full=raw or comp)

    # ---------------- worker events ---------------------------------------
    async def on_lane(self, msg: dict):
        op = msg.get('op')
        rid_raw = msg.get('response_id')
        rid = int(rid_raw) if rid_raw is not None else None
        self._ensure_responses()
        if op == 'stop_ok':
            self._ack_worker_stop(msg.get('stop_id'))
            return
        response_ops = ('stream_audio', 'stream_text', 'stream_reply', 'stream_cancel',
                        'stream_done', 'stream_error', 'stream_tool')
        if op in response_ops and self.pending_stop_ids:
            # Events already queued before the worker applies Stop must not
            # reopen the UI or be mistaken for the next response.
            self.stale_events_ignored += 1
            return
        if op == 'stream_cancel':
            self._held().clear()
            if self.question is not None:
                if self.question['heard'] is None:
                    self.question['lost'] = True         # see _lost_request
                else:
                    self.question = None
        elif op in response_ops and op != 'stream_tool' and self.hold_audio and (
                self.releasing or self._held() or
                not getattr(self, 'streaming', False) and self._user_talking()):
            # Aiden does not begin to speak while the user does.
            self._held().append(msg)
            if len(self.held) == 1 and not self.releasing:
                self.spawn(self._release_held())
            return
        await self._lane_event(msg)

    async def _show_text(self, rid):
        """Send the words that waited for the voice. `waited_s`: since the first of them."""
        text, since = (self.responses.get(rid) or {}).pop('unshown', None) or (None, 0)
        if text:
            await self.send('partial', epoch=self.epoch, response_id=rid, text=text,
                            waited_s=round(time.monotonic() - since, 3))

    async def _lane_event(self, msg: dict):
        op = msg.get('op')
        rid = int(msg['response_id']) if msg.get('response_id') is not None else None
        if op in ('stream_tool', 'stream_reply', 'stream_cancel', 'stream_done', 'stream_error') \
                and os.environ.get('STREAM_DEBUG') == '1':
            print(f'[native] lane {op} rid={rid} {({k: v for k, v in msg.items() if k in ("name","args","text","reason")})}', flush=True)
        if op == 'stream_audio':
            if rid is not None:
                st = self._activate_response(rid)
                if st is None:
                    self.stale_events_ignored += 1
                    return
                st['audio_s'] += float(msg.get('dur') or 0.0)
                await self._show_text(rid)
            if self.question is not None and self.question['heard'] is None:
                self.question['heard'] = time.monotonic()
            if not self.streaming:
                self.streaming = True
                await self.send('state', state='speaking')
            await self.send('stream_audio', epoch=self.epoch, response_id=rid,
                            seq=msg.get('seq'), b64=msg.get('b64'), dur=msg.get('dur'))
        elif op == 'stream_text':
            txt = str(msg.get('text') or '')
            if rid is not None and self._activate_response(rid) is None:
                self.stale_events_ignored += 1
                return
            if txt:
                self.partial_text = self.spoken_text = txt
                st = self.responses.get(rid)
                if self.text_with_voice and st is not None and not st['audio_s']:
                    # The user may still go on with the question: then these words are taken
                    # back, so they are shown only once the answer can be heard.
                    st['unshown'] = (txt, (st.get('unshown') or (0, time.monotonic()))[1])
                    return
                await self.send('partial', epoch=self.epoch, response_id=rid, text=txt)
        elif op == 'stream_reply':
            txt = str(msg.get('text') or '').strip()
            if rid is not None and self._activate_response(rid) is None:
                self.stale_events_ignored += 1
                return
            if txt:
                if rid is None or rid == getattr(self, 'active_response_id', None):
                    self.partial_text = ''
                await self.send('reply', epoch=self.epoch, response_id=rid, text=txt)
                self.flat_history.append({'role': 'assistant', 'content': txt})
                if len(self.flat_history) > 80:
                    del self.flat_history[:-80]
        elif op == 'stream_done':
            reason = msg.get('reason') or 'done'
            if rid is None:
                # Legacy worker without response IDs: finish immediately.
                was_speaking = self.streaming
                self.streaming = False
                self.partial_text = ''
                if was_speaking:
                    await self.send('state', state='listening')
            else:
                if self._is_stale_response(rid, 'stream_done'):
                    self.stale_events_ignored += 1
                    return
                st = self._activate_response(rid)
                if st is None:
                    self.stale_events_ignored += 1
                    return
                await self._show_text(rid)
                st['done'] = True
                st['reason'] = reason
                if rid == getattr(self, 'active_response_id', None):
                    self.partial_text = ''
                await self.send('generation_done', response_id=rid, epoch=self.epoch,
                                reason=reason)
                if st.get('drained'):
                    await self._finish_response(rid)
                else:
                    self._cancel_task(st.get('task'))
                    delay = max(0.05, float(st.get('audio_s') or 0.0) + self.drain_grace_s)
                    st['task'] = asyncio.create_task(self._drain_timeout(rid, delay))
        elif op == 'stream_error':
            if rid is not None:
                if self._is_stale_response(rid, 'stream_error'):
                    self.stale_events_ignored += 1
                    return
                if self._activate_response(rid) is None:
                    self.stale_events_ignored += 1
                    return
                await self._show_text(rid)           # no voice: at least the words
            await self.send('stream_error', epoch=self.epoch, response_id=rid,
                            reason=msg.get('reason') or 'synth_error',
                            message=str(msg.get('message') or '')[:240])
        elif op == 'stream_floor':
            fl = int(msg.get('floor', 0))
            if fl != self.last_floor:
                self.last_floor = fl
                control = CTRL_FOR_FLOOR.get(fl, '<|listen|>')
                await self.send('floor', control=control, source='native stream',
                                epoch=self.epoch, floor=fl)
        elif op == 'stream_cancel':
            active = getattr(self, 'active_response_id', None)
            if rid is None:
                active = getattr(self, 'active_response_id', None)
            elif self._is_stale_response(rid, 'stream_cancel'):
                self.stale_events_ignored += 1
                return
            elif active is not None and rid != active:
                # An old response cannot cancel the response that replaced it.
                self.stale_events_ignored += 1
                return
            old = self.epoch
            self._retire_response(rid if rid is not None else active)
            self._clear_responses()
            self.epoch += 1
            self.partial_text = ''
            self.streaming = False
            await self.send('cancel', epoch=old, reason=msg.get('reason') or 'yield',
                            response_id=rid)
            await self.send('state', state='listening')
        elif op == 'stream_tool':
            # Accept the duplex worker's tool call only on the same live turn,
            # once per turn, and only after schema validation. Otherwise the
            # route fallback remains responsible for the call.
            if rid is not None and self._is_stale_response(rid, 'stream_tool'):
                self.stale_events_ignored += 1
                return
            validated = validate_tool_call(msg.get('name'), msg.get('args'))
            base = self._base_answers()
            if (validated and not self.turn_tool_done
                    and (base or time.monotonic() - self.last_tool_at >= 2.5)):
                call_name, call_args = validated
                self.last_tool_at = time.monotonic()
                self.turn_tool_done = True
                self.spawn(self._handle_tool({'name': call_name, 'args': call_args},
                                             turn_epoch=self.epoch,
                                             turn_seq=self.turn_seq))
            elif base and not self.turn_tool_done:       # the answer waits for a result
                self._send_tool_result(str(msg.get('name')), {}, {
                    'status': 'error', 'message': 'This tool call is not valid.'}, '')
        elif op in ('asr_final', 'asr_revision'):
            print(f'[native] {op} applied={msg.get("applied")} '
                  f'revision={msg.get("revision")} rev={msg.get("rev")} '
                  f'consumed={msg.get("consumed_text_tokens")} '
                  f'discarded={msg.get("discarded_pending")} '
                  f'text={str(msg.get("text") or "")[:120]!r}', flush=True)

    async def _handle_tool(self, msg: dict, *, turn_epoch=None, turn_seq=None):
        name = str(msg.get('name') or '')
        args = msg.get('args') or {}
        validated = validate_tool_call(name, args)
        if not validated:
            return
        name, args = validated
        if turn_epoch is not None and (turn_epoch != self.epoch or
                                       (turn_seq is not None and turn_seq != self.turn_seq)):
            return
        if name == 'get_weather':
            user_txt = ''
            for item in reversed(self.flat_history):
                if item.get('role') == 'user':
                    user_txt = str(item.get('content') or '')
                    break
            rel = relative_date_from_text(user_txt)
            if rel:
                args = {**args, 'date': rel}
        if name == 'web_search':
            q = str(args.get('query') or '')
            if not q:
                return
            await self._run_search(q, self.epoch, turn_seq=turn_seq)
            return
        call = {'type': 'function', 'function': {'name': name, 'arguments': args}}
        await self.send('tool', stage='pending', name=name, args=args, epoch=self.epoch)
        try:
            res = LS.demo_tool(call)
        except Exception as exc:
            res = {'status': 'error', 'message': str(exc)[:120]}
        if turn_epoch is not None and (turn_epoch != self.epoch or
                                       (turn_seq is not None and turn_seq != self.turn_seq)):
            return
        await self.send('tool', stage='ready', name=name, result=res, epoch=self.epoch)
        env = make_envelope(name, args, res)
        self.flat_history.append({'role': 'tool', 'content': env})
        if env:
            self._send_tool_result(name, args, res, env)

    # ---------------- browser JSON ----------------------------------------
    async def message(self, data: dict):
        kind = data.get('type')
        if kind == 'playback_drained':
            rid = data.get('response_id')
            if rid is not None:
                try:
                    await self._playback_drained(int(rid), data.get('epoch'))
                except (TypeError, ValueError):
                    pass
            return
        if kind == 'stop':
            await self._stop_answer(data.get('reason') or 'Stop button', mic=True)
        elif kind == 'text':
            text = str(data.get('text') or '')[:1500].strip()
            if not text:
                return
            stopped = False
            if self.spoken_stop:
                stopped, text = TC.split_stop(text)
            if stopped or self.streaming or getattr(self, 'active_response_id', None) is not None \
                    or self.replace_answers and self._answer_open():
                # A typed message is an interruption, but the thinker only reacts to voice
                # activity and would talk on. Stop the current reply first.
                await self.message({'type': 'stop', 'reason': 'typed message'})
            if not text:
                return
            self.asr_rev += 1
            self.in_utt = False
            self.pcm.clear()
            self._clear_transcripts()
            self.partial_task = None
            self.demo.stream.send({'op': 'text', 'text': text, 'rev': self.asr_rev})
            self.question = {'text': text, 'source': 'typed', 'at': time.monotonic(),
                             'heard': None, 'asked': True, 'lost': False}
            self.flat_history.append({'role': 'user', 'content': text})
            if len(self.flat_history) > 80:
                del self.flat_history[:-80]
            self.turn_tool_done = False
            self.turn_seq += 1
            self.spawn(self._route_and_run(text, self.epoch, self.turn_seq))

    async def close(self):
        self.closed = True
        self.streaming = False
        self.turn_seq += 1
        # A browser disconnect must not leave an old spoken response running
        # into the next connection. Stop synthesis/ASR state without erasing
        # thinker history; full reset still happens on a fresh session.
        if not getattr(self, '_disconnect_stop_sent', False):
            try:
                self._disconnect_stop_sent = True
                self._request_worker_stop()
            except Exception:
                pass
        self._clear_transcripts()
        self._clear_responses()
        try:
            self.pump_task.cancel()
            await asyncio.gather(self.pump_task, return_exceptions=True)
        except Exception:
            pass
        for t in list(self.finishing):
            t.cancel()
        await asyncio.gather(*list(self.finishing), return_exceptions=True)


class NativeDemo(LS.Demo):
    """Demo with the native streaming lane instead of stage2 Brain + Qwen-TTS."""

    def __init__(self, page, ckpt, tool_delay=0.0, *, public_origin=None,
                 access_code=None, web_search=None, avatar_origin=None):
        super().__init__(page, ckpt, tool_delay, public_origin=public_origin,
                         access_code=access_code, web_search=web_search,
                         avatar_origin=None)
        self.native = True
        self.stream = None
        self.input = None
        self.tts = None
        self.brain = None

    async def health(self, _request):
        inp_ok = bool(self.input and self.input.reader and not self.input.reader.done())
        st_ok = bool(self.stream and self.stream.ready.is_set() and not self.stream.dead)
        ready = inp_ok and st_ok
        info = (self.stream.info if self.stream else None) or {}
        payload = {'ready': ready, 'engine': 'native-duplex',
                   'speech': info.get('speech'), 'lora': info.get('lora'),
                   'dropped_audio': getattr(self.stream, 'dropped_audio', 0),
                   'control_overflow': getattr(self.stream, 'out_control_overflow', 0),
                   'inbound_audio_dropped': getattr(getattr(self.stream, 'queue', None), 'dropped_audio', 0),
                   'inbound_partial_dropped': getattr(getattr(self.stream, 'queue', None), 'dropped_partial', 0),
                   'inbound_control_overflow': getattr(getattr(self.stream, 'queue', None), 'control_overflow', 0)}
        if not self.public_origin:
            payload.update(duplex_ckpt=getattr(self, 'duplex_ckpt', None),
                           bridge_ckpt=getattr(self, 'bridge_ckpt', None),
                           worker_model=getattr(self, 'worker_model', None),
                           stream_step=(self.stream.info.get('step') if self.stream else None),
                           stream_load_s=(self.stream.load_s if self.stream else None))
        return web.json_response(payload, status=200 if ready else 503)

    async def ws(self, request):
        if not self.authorized(request) or not self.valid_origin(request):
            raise web.HTTPForbidden()
        previous = self.connection
        if previous is not None:
            self.connection = None
            try:
                await previous.close()
            except Exception:
                pass
            try:
                await previous.ws.close()
            except Exception:
                pass
        ws = web.WebSocketResponse(heartbeat=20, max_msg_size=16384)
        fresh = previous is None and (time.monotonic() - self.last_seen > self.fresh_after_s)
        if fresh:
            self.session = {'history': [], 'memory': None, 'archive': [],
                            'subject': None, 'aspect': None}
            if self.stream is not None and self.stream.ready.is_set():
                self.stream.send({'op': 'reset'})
            print('[session] new conversation', flush=True)
        conn = self.connection = NativeConnection(self, ws)
        try:
            await ws.prepare(request)
            await conn.send('state', state='listening')
            async for msg in ws:
                if msg.type == WSMsgType.BINARY:
                    conn.pcm_frame(msg.data)
                elif msg.type == WSMsgType.TEXT:
                    try:
                        data = json.loads(msg.data)
                    except ValueError:
                        continue
                    if isinstance(data, dict):
                        await conn.message(data)
        finally:
            if self.connection is conn:
                self.connection = None
            await conn.close()
            self.last_seen = time.monotonic()
        return ws
