"""Runtime protocol fixes: protected queues, response lifecycle, synthesis errors.

Pure CPU tests; no GPU/model load.
"""
import asyncio
from collections import deque
import queue
from types import SimpleNamespace
import threading
import unittest

import numpy as np

import native_stream as NS


class FakeTok:
    def decode(self, ids, skip_special_tokens=True):
        return ' '.join(str(x) for x in ids)


def make_conn():
    c = NS.NativeConnection.__new__(NS.NativeConnection)
    c.closed = False
    c.epoch = 1
    c.streaming = False
    c.partial_text = ''
    c.responses = {}
    c.retired_responses = deque(maxlen=256)
    c.active_response_id = None
    c.latest_response_id = 0
    c.drain_grace_s = 5.0
    c.playback_drain_timeouts = 0
    c.stale_events_ignored = 0
    c.pending_stop_ids = set()
    c.turn_seq = 0
    c.last_floor = 0
    c.last_tool_at = 0.0
    c.turn_tool_done = False
    c.topic_subject = None
    c.topic_aspect = None
    c.flat_history = []
    c.sent = []
    c.stream_sent = []
    c.asr_rev = 0
    c.speech_gen = 0
    c.in_utt = False
    c.pcm = bytearray()
    c.partial_task = None
    c._init_transcript_state()
    c.demo = SimpleNamespace(
        stream=SimpleNamespace(send=lambda msg: c.stream_sent.append(msg)),
        _pending_stop_ids=set(), _next_stop_id=0)

    async def send(kind, **payload):
        c.sent.append((kind, payload))

    c.send = send
    return c


class ProtectedQueueTests(unittest.IsolatedAsyncioTestCase):
    async def test_audio_dropped_before_control_and_order_preserved(self):
        q = NS.ProtectedLaneQueue(3)
        for i in range(3):
            q.put_nowait({'op': 'stream_audio', 'seq': i})
        q.put_nowait({'op': 'stream_done', 'response_id': 9})
        self.assertEqual(q.dropped_audio, 1)
        q.put_nowait({'op': 'stream_text', 'text': 'partial'})
        self.assertEqual(q.dropped_audio, 2)
        q.put_nowait({'op': 'stream_text', 'text': 'new partial'})
        self.assertEqual(q.dropped_audio, 3)
        self.assertEqual(q.dropped_partial, 0)
        got = [await q.get() for _ in range(q.qsize())]
        self.assertEqual([m['op'] for m in got],
                         ['stream_done', 'stream_text', 'stream_text'])
        self.assertEqual([m.get('text') for m in got[1:]],
                         ['partial', 'new partial'])
        # With no audio left to evict, new volatile partials are dropped while
        # protected controls remain intact.
        q2 = NS.ProtectedLaneQueue(2)
        q2.put_nowait({'op': 'stream_done', 'response_id': 1})
        q2.put_nowait({'op': 'stream_cancel', 'response_id': 2})
        q2.put_nowait({'op': 'stream_text', 'text': 'volatile'})
        self.assertEqual(q2.dropped_partial, 1)
        self.assertEqual([(await q2.get())['op'] for _ in range(q2.qsize())],
                         ['stream_done', 'stream_cancel'])

    async def test_controls_never_evicted_even_over_nominal_size(self):
        q = NS.ProtectedLaneQueue(2)
        q.put_nowait({'op': 'stream_audio', 'seq': 1})
        q.put_nowait({'op': 'stream_done', 'response_id': 1})
        q.put_nowait({'op': 'stream_cancel', 'response_id': 2})
        q.put_nowait({'op': 'stream_tool', 'name': 'calculate'})
        msgs = [await q.get() for _ in range(q.qsize())]
        self.assertEqual([m['op'] for m in msgs],
                         ['stream_done', 'stream_cancel', 'stream_tool'])
        self.assertEqual(q.dropped_audio, 1)
        self.assertEqual(q.control_overflow, 1)


class ResponseLifecycleTests(unittest.IsolatedAsyncioTestCase):
    async def test_done_waits_for_playback_drain_ack(self):
        c = make_conn()
        c.stream_sent = []
        await c.on_lane({'op': 'stream_audio', 'response_id': 7, 'seq': 1,
                         'b64': '', 'dur': 0.4})
        self.assertTrue(c.streaming)
        self.assertIn(('state', {'state': 'speaking'}), c.sent)
        c.sent.clear()
        await c.on_lane({'op': 'stream_done', 'response_id': 7,
                         'reason': 'blank_timeout'})
        self.assertTrue(c.streaming)
        self.assertIn(('generation_done',
                       {'response_id': 7, 'epoch': 1, 'reason': 'blank_timeout'}),
                      c.sent)
        self.assertFalse(any(k == 'state' and p.get('state') == 'listening'
                             for k, p in c.sent))
        await c.message({'type': 'playback_drained', 'response_id': 7, 'epoch': 1})
        self.assertFalse(c.streaming)
        self.assertEqual(c.sent[-1], ('state', {'state': 'listening'}))
        self.assertNotIn(7, c.responses)

    async def test_stale_done_and_drain_do_not_reset_new_response(self):
        c = make_conn()
        await c.on_lane({'op': 'stream_audio', 'response_id': 1, 'seq': 1,
                         'b64': '', 'dur': 0.2})
        await c.on_lane({'op': 'stream_audio', 'response_id': 2, 'seq': 2,
                         'b64': '', 'dur': 0.2})
        self.assertEqual(c.active_response_id, 2)
        await c.on_lane({'op': 'stream_done', 'response_id': 1, 'reason': 'blank_timeout'})
        await c._playback_drained(1, 1)
        self.assertTrue(c.streaming)
        self.assertEqual(c.active_response_id, 2)
        await c.on_lane({'op': 'stream_done', 'response_id': 2, 'reason': 'blank_timeout'})
        await c._playback_drained(2, 1)
        self.assertFalse(c.streaming)

    async def test_drain_timeout_fallback_recovers_ui(self):
        c = make_conn()
        c.drain_grace_s = 0.01
        await c.on_lane({'op': 'stream_audio', 'response_id': 3, 'seq': 1,
                         'b64': '', 'dur': 0.0})
        await c.on_lane({'op': 'stream_done', 'response_id': 3, 'reason': 'blank_timeout'})
        await asyncio.sleep(0.08)
        self.assertFalse(c.streaming)
        self.assertEqual(c.playback_drain_timeouts, 1)
        self.assertEqual(c.sent[-1], ('state', {'state': 'listening'}))

    async def test_fallback_route_cannot_duplicate_native_tool_claim(self):
        c = make_conn()
        c.demo.web_search = None
        c.flat_history = [{'role': 'user', 'content': 'What is the price of bitcoin?'}]
        c.turn_seq = 1
        c.turn_tool_done = False
        handled = []

        async def route(_text):
            # A native stream_tool claims the turn while route() is in flight.
            c.turn_tool_done = True
            c.last_tool_at = __import__('time').monotonic()
            return {'tool_calls': [{'name': 'web_search', 'args': {'query': 'bitcoin'}}]}

        async def handle(msg, **kw):
            handled.append(msg)

        c.demo.stream = SimpleNamespace(
            route=route, send=lambda msg: c.stream_sent.append(msg))
        c._handle_tool = handle
        await c._route_and_run('What is the price of bitcoin?', c.epoch, 1)
        self.assertEqual(handled, [])

    async def test_route_dispatches_at_most_one_tool(self):
        c = make_conn()
        c.demo.web_search = None
        c.flat_history = [{'role': 'user', 'content': 'What is the price of bitcoin?'}]
        c.turn_seq = 1
        c.turn_tool_done = False
        handled = []

        async def route(_text):
            return {'tool_calls': [
                {'name': 'web_search', 'args': {'query': 'bitcoin'}},
                {'name': 'web_search', 'args': {'query': 'ethereum'}}]}

        async def handle(msg, **kw):
            handled.append(msg)

        c.demo.stream = SimpleNamespace(
            route=route, send=lambda msg: c.stream_sent.append(msg))
        c._handle_tool = handle
        await c._route_and_run('What is the price of bitcoin?', c.epoch, 1)
        self.assertEqual(len(handled), 1)
        self.assertEqual(handled[0]['args'], {'query': 'bitcoin'})

    async def test_disconnect_stops_old_worker_response(self):
        c = make_conn()
        c.closed = False
        c.pump_task = asyncio.create_task(asyncio.sleep(10))
        c.finishing = set()
        c.final_order = deque()
        c.utterances = {}
        c.final_lock = asyncio.Lock()
        c._clear_transcripts = lambda: None
        await c.close()
        stop = [m for m in c.stream_sent if m.get('op') == 'stop'][-1]
        self.assertEqual(stop['op'], 'stop')
        self.assertIn(stop['stop_id'], c.demo._pending_stop_ids)
        self.assertTrue(c.closed)

    async def test_stop_before_audio_gates_old_events_until_worker_ack(self):
        c = make_conn()
        await c.on_lane({'op': 'stream_text', 'response_id': 10, 'text': 'old partial'})
        self.assertEqual(c.active_response_id, 10)
        await c.message({'type': 'stop'})
        stop = [m for m in c.stream_sent if m.get('op') == 'stop'][-1]
        self.assertTrue(c.pending_stop_ids)
        await c.on_lane({'op': 'stream_audio', 'response_id': 10, 'seq': 1,
                         'b64': '', 'dur': 0.2})
        self.assertFalse(c.streaming)
        self.assertIsNone(c.active_response_id)
        # Worker applied Stop and echoed its ID; stale pre-Stop audio still in
        # the lane queue is ignored, while a later response is accepted.
        await c.on_lane({'op': 'stop_ok', 'stop_id': stop['stop_id']})
        self.assertFalse(c.pending_stop_ids)
        await c.on_lane({'op': 'stream_audio', 'response_id': 11, 'seq': 2,
                         'b64': '', 'dur': 0.2})
        self.assertTrue(c.streaming)
        self.assertEqual(c.active_response_id, 11)

    async def test_old_cancel_and_old_audio_cannot_stop_or_replace_new_response(self):
        c = make_conn()
        await c.on_lane({'op': 'stream_audio', 'response_id': 10, 'seq': 1,
                         'b64': '', 'dur': 0.2})
        await c.on_lane({'op': 'stream_audio', 'response_id': 11, 'seq': 2,
                         'b64': '', 'dur': 0.2})
        self.assertEqual(c.active_response_id, 11)
        await c.on_lane({'op': 'stream_cancel', 'response_id': 10, 'reason': 'yield'})
        await c.on_lane({'op': 'stream_audio', 'response_id': 10, 'seq': 3,
                         'b64': '', 'dur': 0.2})
        self.assertTrue(c.streaming)
        self.assertEqual(c.active_response_id, 11)
        self.assertEqual(c.epoch, 1)

    async def test_completed_response_cannot_reopen_on_late_audio(self):
        c = make_conn()
        await c.on_lane({'op': 'stream_audio', 'response_id': 12, 'seq': 1,
                         'b64': '', 'dur': 0.2})
        await c.on_lane({'op': 'stream_done', 'response_id': 12, 'reason': 'reply_done'})
        await c._playback_drained(12, 1)
        self.assertFalse(c.streaming)
        await c.on_lane({'op': 'stream_audio', 'response_id': 12, 'seq': 2,
                         'b64': '', 'dur': 0.2})
        self.assertFalse(c.streaming)
        self.assertIsNone(c.active_response_id)
        self.assertIn(12, c.retired_responses)

    async def test_cancel_and_stop_retire_stale_events_and_keep_new_epoch_playable(self):
        c = make_conn()
        c.stream_sent = []
        await c.on_lane({'op': 'stream_audio', 'response_id': 4, 'seq': 1,
                         'b64': '', 'dur': 0.2})
        await c.on_lane({'op': 'stream_cancel', 'response_id': 4, 'reason': 'yield'})
        self.assertEqual(c.epoch, 2)
        self.assertIn(4, c.retired_responses)
        self.assertFalse(c.streaming)
        # A late text event from the cancelled response must not leak into the UI.
        c.sent.clear()
        await c.on_lane({'op': 'stream_text', 'response_id': 4, 'text': 'old words'})
        self.assertEqual(c.sent, [])
        await c.on_lane({'op': 'stream_audio', 'response_id': 5, 'seq': 2,
                         'b64': '', 'dur': 0.2})
        self.assertTrue(c.streaming)
        await c.message({'type': 'stop'})
        self.assertEqual(c.epoch, 3)
        cancel = [p for k, p in c.sent if k == 'cancel'][-1]
        # Stop cancels the epoch that was playing, not the new epoch.
        self.assertEqual(cancel['epoch'], 2)
        self.assertFalse(c.streaming)
        self.assertIsNone(c.active_response_id)


class WorkerRuntimeTests(unittest.TestCase):
    def test_dedup_text_preserves_repeated_tokens(self):
        import stream_worker as SW
        self.assertEqual(SW.dedup_text([5, 5, 6, 5], FakeTok()), '5 5 6 5')

    def test_finish_talker_carries_response_id(self):
        import stream_worker as SW
        rt = SW.StreamRuntime.__new__(SW.StreamRuntime)
        rt.tok = FakeTok()
        rt.synth_q = queue.Queue()
        rt.response_seq = 5
        rt.last_response_id = 5
        rt.talker_running = True
        rt.talker_response_id = 5
        rt.public_response_id = 5
        rt.reply_tokens = [12, 12, 13]
        rt.silent_run = 2
        rt.last_head_text = 'old'
        rt.last_agent_frame = object()
        rt.talker_gen = 9
        rt._finish_talker(44, reason='blank_timeout')
        self.assertFalse(rt.talker_running)
        self.assertIsNone(rt.talker_response_id)
        self.assertIsNone(rt.public_response_id)
        self.assertEqual(rt.synth_q.get_nowait(),
                         ('finish', 9, 5, 44, 'blank_timeout', '12 12 13'))

    def _run_synth(self, rt):
        t = threading.Thread(target=rt._synth_loop, daemon=True)
        t.start()
        t.join(timeout=3.0)
        self.assertFalse(t.is_alive())

    def _base_runtime(self, events, streamer):
        import stream_worker as SW
        rt = SW.StreamRuntime.__new__(SW.StreamRuntime)
        rt.stop_flag = threading.Event()
        rt.synth_q = queue.Queue()
        rt.synth_gen = 1
        rt.gpu_lock = threading.RLock()
        rt.streamer = streamer
        rt.lat_synth = 0.0
        rt.agent_fb_q = deque()
        rt._agent_pcm_rem = np.zeros((0,), dtype=np.float32)
        rt.dropping = False
        rt.talker_running = True
        rt.public_response_id = 7
        rt.talker_response_id = 7
        rt.reply_tokens = [11, 12]
        rt.tick_index = 1
        rt.seq = 0
        rt.out_lock = threading.Lock()
        rt.emit = lambda obj: events.append(obj)
        rt._emit_audio_chunks = (
            lambda chunks, t, gen=None, response_id=None:
            events.append({'op': 'audio_batch', 'n': len(chunks),
                           'response_id': response_id}))
        return rt

    def test_normal_finish_flushes_once_then_replies_and_done(self):
        events = []

        class OKStreamer:
            def __init__(self):
                self.resets = 0
                self.flushes = 0
                self.feeds = 0

            def reset(self):
                self.resets += 1

            def feed(self, toks):
                self.feeds += 1
                return [np.zeros(0)]

            def flush(self):
                self.flushes += 1
                return [np.zeros(0)]

        st = OKStreamer()
        rt = self._base_runtime(events, st)
        rt.synth_q.put(('start', 1, 7))
        rt.synth_q.put(('feed', 1, 7, 4, [1, 2, 3, 4]))
        rt.synth_q.put(('finish', 1, 7, 5, 'blank_timeout', 'hello'))
        rt.synth_q.put(None)
        self._run_synth(rt)
        self.assertEqual(st.feeds, 1)
        self.assertEqual(st.flushes, 1)
        replies = [e for e in events if e.get('op') == 'stream_reply']
        dones = [e for e in events if e.get('op') == 'stream_done']
        self.assertEqual(replies[0]['response_id'], 7)
        self.assertEqual(replies[0]['text'], 'hello')
        self.assertEqual(dones[-1]['response_id'], 7)
        self.assertEqual(dones[-1]['reason'], 'blank_timeout')

    def test_synth_failure_emits_error_and_done_and_invalidates_generation(self):
        events = []

        class BadStreamer:
            def reset(self):
                pass

            def feed(self, toks):
                raise RuntimeError('synthesis exploded')

        rt = self._base_runtime(events, BadStreamer())
        rt.synth_q.put(('start', 1, 7))
        rt.synth_q.put(('feed', 1, 7, 4, [1, 2, 3, 4]))
        rt.synth_q.put(None)
        self._run_synth(rt)
        errs = [e for e in events if e.get('op') == 'stream_error']
        dones = [e for e in events if e.get('op') == 'stream_done']
        self.assertEqual(errs[0]['response_id'], 7)
        self.assertIn('synthesis exploded', errs[0]['message'])
        self.assertEqual(dones[-1]['response_id'], 7)
        self.assertEqual(dones[-1]['reason'], 'synth_error')
        self.assertEqual(rt.synth_gen, 1)
        self.assertFalse(rt.talker_running)
        self.assertIsNone(rt.public_response_id)
        self.assertEqual(rt.reply_tokens, [])

    def test_old_synth_failure_does_not_tear_down_newer_response(self):
        class FlakyStreamer:
            def __init__(self):
                self.calls = 0

            def reset(self):
                pass

            def feed(self, toks):
                self.calls += 1
                if self.calls == 1:
                    raise RuntimeError('old response exploded')
                return [np.zeros(0)]

            def flush(self):
                return [np.zeros(0)]

        events = []
        rt = self._base_runtime(events, FlakyStreamer())
        # Ticker has already opened response 11 while the owner is response 10.
        rt.public_response_id = 11
        rt.talker_response_id = 11
        rt.reply_tokens = [21, 22, 23]
        rt.synth_q.put(('start', 1, 10))
        rt.synth_q.put(('feed', 1, 10, 4, [1, 2, 3, 4]))
        rt.synth_q.put(('start', 1, 11))
        rt.synth_q.put(('feed', 1, 11, 5, [5, 6, 7, 8]))
        rt.synth_q.put(('finish', 1, 11, 6, 'blank_timeout', 'new reply'))
        rt.synth_q.put(None)
        self._run_synth(rt)
        self.assertEqual(rt.synth_gen, 1)
        self.assertTrue(rt.talker_response_id == 11 or rt.talker_response_id is None)
        self.assertEqual(rt.public_response_id, 11)
        self.assertEqual(rt.reply_tokens, [21, 22, 23])
        done = [e for e in events if e.get('op') == 'stream_done']
        self.assertIn((10, 'synth_error'),
                      [(e.get('response_id'), e.get('reason')) for e in done])
        self.assertIn((11, 'blank_timeout'),
                      [(e.get('response_id'), e.get('reason')) for e in done])
        replies = [e for e in events if e.get('op') == 'stream_reply']
        self.assertEqual(replies[-1]['response_id'], 11)
        self.assertEqual(replies[-1]['text'], 'new reply')

    def test_cancel_during_feedback_encode_emits_no_pcm_or_feedback(self):
        import stream_worker as SW
        rt = SW.StreamRuntime.__new__(SW.StreamRuntime)
        rt.synth_gen = 1
        rt.gpu_lock = threading.RLock()
        rt.dropping = False
        rt._agent_pcm_rem = np.zeros((0,), dtype=np.float32)
        rt.agent_fb_q = deque()
        rt.seq = 0
        events = []
        rt.emit = events.append

        def encode_then_cancel(block):
            rt.synth_gen = 2
            rt.agent_fb_q.clear()
            return np.zeros((len(block), 8), dtype=np.int16)

        rt._encode_agent_block = encode_then_cancel
        rt._emit_audio_chunks([np.ones(1920, dtype=np.float32) * 0.1],
                              3, gen=1, response_id=10)
        self.assertEqual(events, [])
        self.assertEqual(len(rt.agent_fb_q), 0)

    def test_route_aborts_immediately_for_invalidated_stop_token(self):
        import stream_worker as SW
        rt = SW.StreamRuntime.__new__(SW.StreamRuntime)
        rt.stop_seq = 3
        res = rt.route('search this', cancel_token=2)
        self.assertTrue(res.get('aborted'))
        self.assertEqual(res['tool_calls'], [])
        self.assertEqual(rt.stop_seq, 3)


if __name__ == '__main__':
    unittest.main()
