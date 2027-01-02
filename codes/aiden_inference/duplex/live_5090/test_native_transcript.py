"""Native transcript transport and StreamLane backpressure tests (no GPU)."""
from collections import deque
from types import SimpleNamespace
import unittest

import native_stream as NS
from transcript_stream import TranscriptTracker


class NativeTranscriptTests(unittest.IsolatedAsyncioTestCase):
    def make_conn(self, responses=(), feed_partial=False, rev=5):
        c = NS.NativeConnection.__new__(NS.NativeConnection)
        c.closed = False
        c.epoch = 7
        c.in_utt = True
        c.asr_rev = rev
        c.feed_partial_asr = bool(feed_partial)
        c.speech_gen = 0
        c._init_transcript_state()
        c._begin_utterance(rev)
        c.partial_task = None
        c.user_texts = []
        c.sent = []
        c.stream_sent = []
        seq = list(responses)

        async def call(_payload):
            return seq.pop(0)

        async def send(kind, **payload):
            c.sent.append((kind, payload))

        async def user_text(text, **kwargs):
            c.user_texts.append((text, kwargs))

        c.demo = SimpleNamespace(
            input=SimpleNamespace(call=call),
            stream=SimpleNamespace(send=lambda msg: c.stream_sent.append(msg)))
        c.send = send
        c._user_text = user_text
        return c

    async def test_final_only_default_keeps_partials_in_ui_and_authoritative_final_to_thinker(self):
        c = self.make_conn([
            {'text': 'hello wor', 'ms': 10},
            {'text': 'hello world', 'ms': 12},
            {'text': 'hello world now', 'ms': 14},
            {'text': 'hello  world, now!\n', 'ms': 30},
        ])
        for _ in range(3):
            await c._partial_asr(b'', 5)
        partials = [p for k, p in c.sent if k == 'user_partial']
        self.assertEqual([p['text'] for p in partials],
                         ['hello wor', 'hello world', 'hello world now'])
        self.assertEqual([p['rev'] for p in partials], [5, 5, 5])
        self.assertEqual(c.stream_sent, [])

        await c._transcribe(b'', 5)
        self.assertEqual(c.stream_sent, [{
            'op': 'words_final', 'text': 'hello  world, now!',
            'words': ['hello', 'world,', 'now!'], 'start': True,
            'end': True, 'rev': 5,
        }])
        self.assertEqual(c.user_texts, [(
            'hello  world, now!', {'source': 'voice', 'asr_ms': 30, 'rev': 5})])

    async def test_partial_feed_is_opt_in_and_final_revision_is_explicit(self):
        c = self.make_conn([
            {'text': 'turn left now', 'ms': 10},
            {'text': 'turn left now', 'ms': 12},
            {'text': 'turn right now', 'ms': 30},
        ], feed_partial=True)
        await c._partial_asr(b'', 5)
        await c._partial_asr(b'', 5)
        self.assertEqual(c.stream_sent, [{
            'op': 'words', 'words': ['turn', 'left'],
            'start': True, 'end': False, 'rev': 5}])
        await c._transcribe(b'', 5)
        self.assertEqual(c.stream_sent[-1], {
            'op': 'words_final', 'text': 'turn right now',
            'words': ['turn', 'right', 'now'], 'start': False,
            'end': True, 'rev': 5})
        self.assertEqual(c.user_texts[-1][0], 'turn right now')

    async def test_late_final_for_previous_utterance_keeps_order(self):
        c = self.make_conn(rev=5)
        c._begin_utterance(6)
        c._resolve_utterance(6, text='second', words=['second'])
        await c._flush_ready_finals()
        self.assertEqual(c.stream_sent, [])
        self.assertEqual(c.user_texts, [])

        c._resolve_utterance(5, text='first', words=['first'])
        await c._flush_ready_finals()
        # The second part was spoken before any answer, so the question is asked again, complete.
        self.assertEqual([m['op'] for m in c.stream_sent], ['words_final', 'stop', 'words_final'])
        finals = [m for m in c.stream_sent if m['op'] == 'words_final']
        self.assertEqual([m['rev'] for m in finals], [5, 6])
        self.assertEqual([m['text'] for m in finals], ['first', 'first second'])
        self.assertEqual([t[1].get('shown', t[0]) for t in c.user_texts], ['first', 'second'])
        self.assertEqual([t[1]['rev'] for t in c.user_texts], [5, 6])
        self.assertEqual(c.utterances, {})

    async def test_switches_off_keep_two_finals_apart(self):
        c = self.make_conn(rev=5)
        c.join_s, c.replace_answers = 0, False
        c._begin_utterance(6)
        c._resolve_utterance(5, text='first', words=['first'])
        c._resolve_utterance(6, text='second', words=['second'])
        await c._flush_ready_finals()
        self.assertEqual([(m['op'], m['text']) for m in c.stream_sent],
                         [('words_final', 'first'), ('words_final', 'second')])

    async def test_empty_final_closes_open_partial_span_and_clears_ui(self):
        c = self.make_conn([
            {'text': 'hello world', 'ms': 10},
            {'text': 'hello world', 'ms': 12},
            {'text': '', 'ms': 30},
        ], feed_partial=True)
        await c._partial_asr(b'', 5)
        await c._partial_asr(b'', 5)
        self.assertEqual(c.stream_sent[-1]['op'], 'words')
        await c._transcribe(b'', 5)
        self.assertEqual(c.stream_sent[-1], {
            'op': 'words_final', 'text': '', 'words': [],
            'start': False, 'end': True, 'rev': 5})
        self.assertIn(('user_partial', {'epoch': 7, 'rev': 5, 'text': ''}), c.sent)
        self.assertEqual(c.user_texts, [])

    async def test_empty_final_without_fed_partial_emits_no_thinker_tokens(self):
        c = self.make_conn([
            {'text': 'hello world', 'ms': 10},
            {'text': '', 'ms': 30},
        ])
        await c._partial_asr(b'', 5)
        await c._transcribe(b'', 5)
        self.assertEqual(c.stream_sent, [])
        self.assertEqual(c.user_texts, [])
        self.assertIn(('user_partial', {'epoch': 7, 'rev': 5, 'text': ''}), c.sent)

    async def test_asr_exception_resolves_utterance_so_later_finals_flow(self):
        c = self.make_conn(rev=5)
        c._begin_utterance(6)

        async def failing(_payload):
            raise RuntimeError('asr down')

        c.demo.input.call = failing
        await c._transcribe(b'', 5)
        self.assertNotIn(5, c.utterances)
        c._resolve_utterance(6, text='next ok', words=['next', 'ok'])
        await c._flush_ready_finals()
        self.assertEqual([m['rev'] for m in c.stream_sent], [6])

    async def test_clear_transcripts_invalidates_stale_finals(self):
        c = self.make_conn(rev=5)
        c._clear_transcripts()
        self.assertGreater(c.speech_gen, 0)
        self.assertFalse(c._resolve_utterance(5, text='stale'))
        await c._flush_ready_finals()
        self.assertEqual(c.stream_sent, [])
        self.assertEqual(c.user_texts, [])


class StreamLaneBackpressureTests(unittest.TestCase):
    def make_lane(self, limit=3):
        lane = NS.StreamLane.__new__(NS.StreamLane)
        lane.dead = False
        lane.proc = object()
        lane.closing = False
        lane.out = deque()
        lane.out_event = __import__('asyncio').Event()
        lane.out_limit = limit
        lane.dropped_audio = 0
        lane.out_control_overflow = 0
        return lane

    def test_overflow_drops_audio_before_transcript_or_control(self):
        lane = self.make_lane(3)
        for i in range(3):
            lane.send({'op': 'audio', 'n': i})
        lane.send({'op': 'words_final', 'text': 'keep me', 'rev': 1})
        self.assertEqual([m.get('op') for m in lane.out],
                         ['audio', 'audio', 'words_final'])
        self.assertEqual(lane.dropped_audio, 1)

        lane.send({'op': 'audio', 'n': 3})
        self.assertEqual(lane.dropped_audio, 2)
        self.assertEqual([m.get('op') for m in lane.out],
                         ['audio', 'audio', 'words_final'])

        lane.send({'op': 'tool_result', 'tool': {'name': 'x'}})
        self.assertEqual([m.get('op') for m in lane.out],
                         ['audio', 'words_final', 'tool_result'])
        self.assertEqual(lane.dropped_audio, 3)

        lane.send({'op': 'words_final', 'text': 'second', 'rev': 2})
        self.assertEqual([m.get('op') for m in lane.out],
                         ['words_final', 'tool_result', 'words_final'])
        self.assertEqual([m.get('rev') for m in lane.out
                          if m.get('op') == 'words_final'], [1, 2])
        self.assertEqual(lane.out_control_overflow, 0)

    def test_control_messages_never_evicted_when_only_controls_are_queued(self):
        lane = self.make_lane(2)
        lane.send({'op': 'words_final', 'text': 'a', 'rev': 1})
        lane.send({'op': 'words_final', 'text': 'b', 'rev': 2})
        lane.send({'op': 'tool_result', 'tool': {'name': 'x'}})
        self.assertEqual([m.get('op') for m in lane.out],
                         ['words_final', 'words_final', 'tool_result'])
        self.assertEqual(lane.out_control_overflow, 1)
        self.assertEqual(lane.dropped_audio, 0)


class StreamEventTests(unittest.IsolatedAsyncioTestCase):
    async def test_stream_done_resets_speaking_state(self):
        c = NS.NativeConnection.__new__(NS.NativeConnection)
        c.streaming = True
        c.partial_text = 'hello'
        c.sent = []

        async def send(kind, **payload):
            c.sent.append((kind, payload))
        c.send = send
        await c.on_lane({'op': 'stream_done', 'reason': 'blank_timeout'})
        self.assertFalse(c.streaming)
        self.assertEqual(c.partial_text, '')
        self.assertEqual(c.sent, [('state', {'state': 'listening'})])
        # Duplicate late done is idempotent.
        await c.on_lane({'op': 'stream_done'})
        self.assertEqual(len(c.sent), 1)

    def test_tool_schema_validation(self):
        self.assertEqual(
            NS.validate_tool_call('get_weather', {'city': ' Milan ', 'date': 'Sunday'}),
            ('get_weather', {'city': 'Milan', 'date': 'Sunday'}))
        self.assertEqual(
            NS.validate_tool_call('calculate', {'expression': '14 * 6 + 9'}),
            ('calculate', {'expression': '14 * 6 + 9'}))
        self.assertIsNone(NS.validate_tool_call('get_weather', {'city': 'Milan'}))
        self.assertIsNone(NS.validate_tool_call('get_weather', {'city': '', 'date': 'Sunday'}))
        self.assertIsNone(NS.validate_tool_call('shell', {'cmd': 'id'}))
        self.assertIsNone(NS.validate_tool_call('calculate', {'expression': ['1', '2']}))

    def test_weather_date_is_grounded_to_user_phrase(self):
        self.assertEqual(NS.relative_date_from_text('Weather in Tokyo tomorrow?'), 'tomorrow')
        self.assertEqual(NS.relative_date_from_text('this weekend in Paris'), 'this weekend')
        self.assertEqual(NS.relative_date_from_text('Sunday in Milan'), 'sunday')
        self.assertIsNone(NS.relative_date_from_text('What is the weather in Berlin?'))


class BaseBackendRoutingTests(unittest.IsolatedAsyncioTestCase):
    """AIDEN_ANSWER_BACKEND=base: what the server tells the worker about tools."""
    WEB = {'status': 'ok', 'query': 'eiffel tower height', 'answer': 'It is 330 metres tall. ' * 9,
           'results': [{'title': f'Site {i}', 'url': f'https://{i}.fr', 'excerpt': 'e' * 400} for i in range(3)]}

    def conn(self, answers):
        c = NS.NativeConnection.__new__(NS.NativeConnection)
        c.closed, c.epoch, c.turn_seq, c.turn_tool_done, c.last_tool_at = False, 1, 1, False, 0.0
        c.flat_history, c.topic_subject, c.topic_aspect = [{'role': 'user', 'content': 'weather in Paris today'}], None, None
        c.pending_stop_ids, c.stale_events_ignored = set(), 0
        c.worker, c.routed, c.tasks = [], [], []

        async def send(kind, **payload):
            pass

        async def route(text):
            c.routed.append(text)
            return {}

        async def search(_q):
            return self.WEB
        c.send, c.spawn = send, c.tasks.append
        c.demo = SimpleNamespace(web_search=search, stream=SimpleNamespace(
            info={'answers': answers, 'native_tools': False}, send=c.worker.append, route=route))
        return c

    async def test_search_is_announced_and_the_whole_result_sent(self):
        c = self.conn('base')
        await c._route_and_run('Search the web for the height of the Eiffel Tower', 1, 1)
        self.assertEqual([m['op'] for m in c.worker], ['tool_pending', 'tool_result'])
        tool = c.worker[1]['tool']
        self.assertEqual(tool['full'], self.WEB)
        self.assertLess(len(tool['envelope']), 220, 'the thinker reads 2 tokens per step')
        self.assertEqual(c.routed, [])

    async def test_no_second_router_for_the_base_model_but_still_for_the_thinker(self):
        for answers, routed in (('base', []), ('thinker', ['How are you?'])):
            c = self.conn(answers)
            await c._route_and_run('How are you?', 1, 1)
            self.assertEqual((c.routed, c.worker), (routed, []))

    async def test_thinker_backend_gets_the_same_message_as_before(self):
        c = self.conn('thinker')
        await c._route_and_run('Search the web for the height of the Eiffel Tower', 1, 1)
        self.assertEqual([m['op'] for m in c.worker], ['tool_result'])
        self.assertEqual(set(c.worker[0]['tool']), {'name', 'args', 'result', 'envelope'})

    async def test_tool_call_of_the_base_model(self):
        c = self.conn('base')
        await c.on_lane({'op': 'stream_tool', 'name': 'get_weather', 'args': {'city': 'Paris', 'date': '2027-01-02'}})
        for task in c.tasks:
            await task
        self.assertEqual(c.worker[0]['tool']['args'], {'city': 'Paris', 'date': 'today'})
        self.assertEqual(c.worker[0]['tool']['full']['city'], 'Paris')

    async def test_an_invalid_call_gets_an_error_so_the_answer_does_not_hang(self):
        c = self.conn('base')
        await c.on_lane({'op': 'stream_tool', 'name': 'open_door', 'args': {}})
        self.assertEqual(c.worker[0]['tool']['full']['status'], 'error')


if __name__ == '__main__':
    unittest.main()
