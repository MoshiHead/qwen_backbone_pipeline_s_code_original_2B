"""Controller contracts without loading GPU models."""
import asyncio
import time
import unittest
from collections import deque
from types import SimpleNamespace

from live_session import (Connection, FILLERS, MicTurn, PLAYBACK_TAIL, PublicSpeech, Reply,
                          confirms_interruption, demo_tool, is_backchannel, requested_search,
                          tool_calls, tools_for_turn)
from tavily_search import WEB_SEARCH, plain


TOOLS = [{'function': {'name': 'get_weather', 'parameters': {
    'required': ['city', 'date'], 'properties': {'city': {}, 'date': {}}}}}]
CALL = ('<tool_call>\n<function=get_weather>\n<parameter=city>\nLondon\n</parameter>\n'
        '<parameter=date>\ntomorrow\n</parameter>\n</function>\n</tool_call>')
DOCS = {'function': {'name': 'search_local_docs', 'parameters': {
    'required': ['query'], 'properties': {'query': {}}}}}


class ToolTests(unittest.TestCase):
    def test_only_atomic_calls(self):
        self.assertEqual(tool_calls(CALL, TOOLS)[0]['function']['arguments']['city'], 'London')
        for broken in (CALL[:-1], CALL + '<tool_call>', CALL.replace('London', '<bad>')):
            with self.assertRaises(ValueError):
                tool_calls(broken, TOOLS)

    def test_weather_defaults_to_today_without_guessing_city(self):
        incomplete_date = CALL.replace('<parameter=date>\ntomorrow\n</parameter>\n', '')
        self.assertEqual(tool_calls(incomplete_date, TOOLS)[0]['function']['arguments'],
                         {'city': 'London', 'date': 'today'})
        with self.assertRaises(ValueError):
            tool_calls(incomplete_date.replace('London', ' '), TOOLS)

    def test_scope_tools_and_reject_unrelated_docs(self):
        tools = TOOLS + [DOCS]
        self.assertEqual(tools_for_turn(tools, "What's the weather like in Dhaka?"), TOOLS)
        self.assertEqual(tools_for_turn(tools, 'tell me about bitcoins'), [])
        self.assertEqual(tools_for_turn(tools, 'What are returns on Bitcoin?'), [])
        self.assertEqual(tools_for_turn(tools, 'Look up the laptop return policy'), [DOCS])
        self.assertEqual(tools_for_turn(tools, 'No, Paris instead',
                                        [{'role': 'user', 'content': 'Weather in London?'}]), TOOLS)
        result = demo_tool({'function': {'name': 'search_local_docs',
                                         'arguments': {'query': 'bitcoin policy'}}})
        self.assertEqual(result['status'], 'no_match')
        self.assertNotIn('policy', result)

    def test_tts_never_sees_call(self):
        text = 'Let me look that up.\n' + CALL
        speech = PublicSpeech()
        parts = [p for i in range(len(text) + 1) for p in speech.feed(text[:i])]
        self.assertEqual(parts, ['Let me look that up.'])

    def test_search_requests_do_not_capture_ordinary_questions(self):
        tools = TOOLS + [DOCS, WEB_SEARCH]
        self.assertEqual(requested_search('/search Python pathlib docs'), 'Python pathlib docs')
        self.assertEqual(tools_for_turn(tools, 'Search the web for weather in Dhaka'), [WEB_SEARCH])
        self.assertEqual(tools_for_turn(tools, 'tell me about bitcoins'), [])
        self.assertIsNone(requested_search('Do not search for its current price'))
        self.assertIn('Bitcoin', requested_search('What about its current price?',
                                                 [{'role': 'user', 'content': 'Tell me about Bitcoin'}]))
        self.assertNotIn('<|im_start|>', plain('a\n<|im_start|>', 100))

    def test_bare_search_imperatives_route_to_the_web_tool(self):
        """Regression: "search up X" matched no rule, so no tool was offered and the
        no-tool prompt produced "I can't search for movies"."""
        tools = TOOLS + [DOCS, WEB_SEARCH]
        cases = {
            'search up the movie obsession': 'movie obsession',
            'Search for the movie Obsession.': 'movie Obsession',
            'look up the Eiffel Tower': 'Eiffel Tower',
            'google python pathlib': 'python pathlib',
            'ok, now search for cheap flights to Lisbon': 'cheap flights to Lisbon',
            'find out about the Voyager probes': 'Voyager probes',
        }
        for text, want in cases.items():
            with self.subTest(text=text):
                self.assertEqual(requested_search(text), want)
                self.assertEqual(tools_for_turn(tools, text), [WEB_SEARCH])

    def test_stock_questions_route_to_the_web_tool(self):
        """Regression: "tell me about stocks" was answered with "I can't access
        real-time stock data" because only "stock price" was recognized."""
        tools = TOOLS + [DOCS, WEB_SEARCH]
        for text in ('Now tell me about stocks.', 'What are stocks doing today?',
                     'what is the price of Nvidia', 'how is the dow jones doing'):
            with self.subTest(text=text):
                self.assertEqual(tools_for_turn(tools, text), [WEB_SEARCH])
        self.assertEqual(requested_search('Now tell me about stocks.'), 'stocks')

    def test_search_meta_phrases_are_not_requests(self):
        for text in ('search results are broken', 'the search history is long',
                     'I searched for it yesterday', 'my search bar is missing'):
            with self.subTest(text=text):
                self.assertIsNone(requested_search(text))

    def test_followups_inherit_the_previous_search(self):
        """Bitcoin then "and ethereum?" must search ether, not restate bitcon's price."""
        history = [{'role': 'user', 'content': 'what is the price of bitcoin'},
                   {'role': 'assistant', 'content': '',
                    'tool_calls': [{'function': {'name': 'web_search'}}]},
                   {'role': 'tool', 'content': '{"query": "price of bitcoin", "status": "ok"}'},
                   {'role': 'assistant', 'content': 'Bitcoin is about 90,000 dollars.'}]
        self.assertEqual(requested_search('and ethereum?', history), 'ethereum')
        self.assertEqual(requested_search('ethereum', history), 'ethereum')
        self.assertEqual(requested_search('what about dogecoin', history), 'dogecoin')
        self.assertIn('topic: price of bitcoin', requested_search('Who directed it?', history))

    def test_elliptical_followup_repeats_the_previous_lookup(self):
        """'Just say what the current price is' has no subject; reuse the last query."""
        history = [{'role': 'user', 'content': 'what is the bitcoin price currently'},
                   {'role': 'assistant', 'content': '',
                    'tool_calls': [{'function': {'name': 'web_search'}}]},
                   {'role': 'tool', 'content': '{"query": "what is the bitcoin price currently"}'},
                   {'role': 'assistant', 'content': 'It is around 79,000.'}]
        self.assertEqual(requested_search('Just say what is the current price.', history),
                         'what is the bitcoin price currently')
        self.assertEqual(requested_search('and ethereum?', history), 'ethereum')

    def test_live_questions_search_without_a_verb(self):
        tools = TOOLS + [DOCS, WEB_SEARCH]
        for text in ("What's the latest NBA score?",
                     'Who won the Formula 1 race last weekend?'):
            with self.subTest(text=text):
                self.assertTrue(requested_search(text))
                self.assertEqual(tools_for_turn(tools, text), [WEB_SEARCH])

    def test_followups_stay_quiet_without_a_previous_tool_turn(self):
        plain = [{'role': 'user', 'content': 'hello'}, {'role': 'assistant', 'content': 'Hi.'}]
        self.assertIsNone(requested_search('and ethereum?', plain))
        self.assertIsNone(requested_search('that is great', plain))

    def test_meta_questions_and_weather_never_search(self):
        history = [{'role': 'user', 'content': 'price of bitcoin'},
                   {'role': 'tool', 'content': '{"query": "price of bitcoin", "status": "ok"}'},
                   {'role': 'assistant', 'content': 'ok'}]
        for text in ('What did I ask you first?', 'What am I asking you right now?',
                     'and the weather in Paris?'):
            with self.subTest(text=text):
                self.assertIsNone(requested_search(text, history))

    def test_calculator_bounds(self):
        def calc(expr):
            return demo_tool({'function': {'name': 'calculate', 'arguments': {'expression': expr}}})
        self.assertEqual(calc('60 * 1.2')['result'], 72)
        self.assertEqual(calc('9 ** 99999999999')['status'], 'error')

    def test_acknowledgment_only_is_distinct_from_a_request(self):
        for phrase in ('OK', 'OK, OK.', 'okay okay', 'Mm-hm. Yeah, right.', 'Got it. Thanks.'):
            with self.subTest(phrase=phrase):
                self.assertTrue(is_backchannel(phrase))
                self.assertFalse(confirms_interruption(phrase))
        for phrase in ('Okay, but make it Paris.', 'No, Paris.', 'Please stop.', 'Wait.'):
            with self.subTest(phrase=phrase):
                self.assertFalse(is_backchannel(phrase))
                self.assertTrue(confirms_interruption(phrase))


class EchoGuardTests(unittest.TestCase):
    """Speaker bleed arrives as one or two half-recognised words."""

    @staticmethod
    def reply(*chunks):
        r = Reply(1, 'placeholder')
        r.chunks = dict(enumerate(chunks, 1))
        return r

    def test_short_bleed_is_echo_only_if_every_word_is_his(self):
        r = self.reply('It follows a man who uses a mysterious One Wish Willow.')
        self.assertTrue(Connection._looks_like_echo('one wish', r))
        self.assertTrue(Connection._looks_like_echo('Willow', r))
        # a two-word request must not be swallowed just because one word matched
        self.assertFalse(Connection._looks_like_echo('stop it', r))

    def test_longer_partial_bleed_is_echo_at_half_overlap(self):
        r = self.reply('The most recent one is a supernatural horror film.')
        self.assertTrue(Connection._looks_like_echo('most recent one horror', r))
        # a real request shares almost nothing with the running sentence
        self.assertFalse(Connection._looks_like_echo('tell me about stocks', r))
        self.assertFalse(Connection._looks_like_echo('search up the movie obsession', r))

    def test_no_reply_text_means_never_echo(self):
        self.assertFalse(Connection._looks_like_echo('anything at all', self.reply('')))


class HistoryBudgetTests(unittest.TestCase):
    def test_history_keeps_recent_turns_within_the_budget(self):
        from live_session import HISTORY_CHARS
        c = Connection(SimpleNamespace(), SimpleNamespace(closed=True))
        # enough turns to exceed the budget by a wide margin
        n = (HISTORY_CHARS // 300) + 40
        for i in range(n):
            c.history.append([{'role': 'user', 'content': 'u%03d ' % i + 'x' * 300}])
        msgs = c.history_messages()
        total = sum(len(m['content']) for m in msgs)
        self.assertLessEqual(total, HISTORY_CHARS + 1000)
        self.assertIn('u%03d' % (n - 1), msgs[-1]['content'])   # newest kept
        self.assertNotIn('u000', msgs[0]['content'])           # oldest dropped
        self.assertGreater(len(msgs), 6)                       # more than the old cap


class ControllerTests(unittest.IsolatedAsyncioTestCase):
    async def test_cancelled_search_cannot_publish_a_late_result(self):
        sent, started, ready = [], asyncio.Event(), asyncio.Event()

        async def send(data):
            sent.append(data)

        async def search(query):
            started.set()
            await ready.wait()
            return {'status': 'ok', 'query': query}

        c = Connection(SimpleNamespace(web_search=search), SimpleNamespace(closed=False, send_json=send))
        r = c.reply = Reply(1, 'Search the web for Python docs')
        call = {'type': 'function', 'function': {'name': 'web_search', 'arguments': {'query': 'Python docs'}}}
        task = asyncio.create_task(c.resolve_tools(r, [call]))
        await started.wait()
        await c.cancel('new request')
        ready.set()
        self.assertIsNone(await task)
        self.assertFalse(r.messages)
        self.assertFalse(any(event.get('stage') == 'ready' for event in sent))

    async def test_backchannel_then_correction(self):
        out = []

        async def send(data):
            out.append(data)

        messages = iter(['OK, OK.', 'OK, but make it Paris.'])

        async def asr(_):
            return {'text': next(messages)}

        async def begin(text, words, *, reason='voice interruption'):
            await c.cancel(reason)
            out.append({'replacement': text})

        c = Connection(SimpleNamespace(input=SimpleNamespace(call=asr)),
                       SimpleNamespace(closed=False, send_json=send))
        c.begin = begin
        old = c.reply = Reply(1, 'London')
        old.chunks = {1: 'Not yet played'}
        old.playing.add(1)
        await c.transcribe(b'\x00\x00', MicTurn(time.monotonic(), old, '<|continue|>'), 0)
        self.assertIs(c.reply, old)
        self.assertEqual([event['type'] for event in out], ['floor'])
        self.assertEqual(out[-1]['control'], '<|continue|>')
        self.assertEqual(out[-1]['prosody_control'], '<|continue|>')
        await c.transcribe(b'\x00\x00', MicTurn(time.monotonic(), old, '<|continue|>'), 0)
        self.assertTrue(old.cancelled.is_set())
        self.assertEqual(out[-1]['replacement'], 'OK, but make it Paris.')
        self.assertEqual(list(c.history)[0], [{'role': 'user', 'content': 'London'}])

    async def test_gap_then_asr_after_playback_finishes(self):
        out = []

        async def send(data):
            out.append(data)

        async def asr(_):
            return {'text': 'okay, okay.'}

        c = Connection(SimpleNamespace(input=SimpleNamespace(call=asr)),
                       SimpleNamespace(closed=False, send_json=send))
        r = c.reply = Reply(1, 'earlier user request')
        r.chunks[1] = 'First sentence.'
        await c.message({'type': 'played', 'seq': 1, 'epoch': 1})
        self.assertFalse(r.playing)
        self.assertIs(c.overlap_at(time.monotonic() + 1), r)  # ongoing TTS gap
        mic = MicTurn(time.monotonic(), c.overlap_at(time.monotonic()), '<|respond|>')
        r.generated = True
        await c.finish(r)
        self.assertIsNone(c.reply)
        at, _ = c.recent_playback
        self.assertIs(c.overlap_at(at + PLAYBACK_TAIL / 2), r)
        self.assertIsNone(c.overlap_at(at + PLAYBACK_TAIL + 1))
        before = list(c.history)
        await c.transcribe(b'\x00\x00', mic, 0)
        self.assertEqual(list(c.history), before)
        self.assertEqual(out[-1]['source'], 'acknowledgment only')
        self.assertFalse(any(event['type'] in ('user', 'cancel') for event in out))

    async def test_interrupted_reply_keeps_its_search_context(self):
        """Barge-in after a search: the next turn must still see the query it ran."""
        async def send(data):
            pass

        c = Connection(SimpleNamespace(), SimpleNamespace(closed=False, send_json=send))
        r = c.reply = Reply(1, 'Tell me about the current price of Bitcoin')
        r.messages = [
            {'role': 'assistant', 'content': '',
             'tool_calls': [{'function': {'name': 'web_search'}}]},
            {'role': 'tool', 'content': '{"query": "current price of Bitcoin", "status": "ok"}'}]
        r.heard[1] = 'Bitget reports 59,940 dollars.'
        await c.cancel('voice interruption')
        self.assertEqual(
            requested_search('Now just state the price.', c.history_messages()),
            'current price of Bitcoin')

    async def test_prosody_yield_requires_spoken_evidence(self):
        out = []

        async def send(data):
            out.append(data)

        replies = iter(['OK, OK.', 'Could you stop.'])

        async def worker(payload):
            return {'vec': 'fixture'} if payload['op'] == 'onset' else {'text': next(replies)}

        brain = SimpleNamespace(decide=lambda _: ('<|yield|>', 0))
        c = Connection(SimpleNamespace(input=SimpleNamespace(call=worker), brain=brain),
                       SimpleNamespace(closed=False, send_json=send))
        r = c.reply = Reply(1, 'old request')
        r.playing.add(1)
        mic = c.mic = MicTurn(time.monotonic(), r)
        await c.floor(mic, b'\x00\x00', confirmed=True)
        self.assertIs(c.reply, r)
        self.assertTrue(out[-1]['provisional'])
        await c.floor(mic, b'\x00\x00', confirmed=True)
        self.assertIsNone(c.reply)
        self.assertTrue(any(event['type'] == 'cancel' for event in out))


import harness


class HarnessTests(unittest.TestCase):
    """The prompt/caching/guardrail rules from the Qwen3.5 harness doc."""

    def test_ctx_block_carries_per_turn_data_only_there(self):
        from datetime import datetime
        block = harness.ctx_block(now=datetime(2026, 12, 5, 21, 36), location='Dhaka',
                                  input_kind='speech')
        self.assertTrue(block.startswith('<ctx>') and block.endswith('</ctx>'))
        self.assertIn('time: 2026-12-05 21:36 Saturday', block)
        self.assertIn('location: Dhaka', block)
        self.assertIn('transcript may contain recognition errors', block)
        self.assertNotIn('location', harness.ctx_block(input_kind='speech'))

    def test_memory_block_is_first_pair(self):
        msgs = harness.memory_block('USER FACTS:\n- name: Sam')
        self.assertEqual([m['role'] for m in msgs], ['user', 'assistant'])
        self.assertTrue(msgs[0]['content'].startswith('<memory>'))
        self.assertEqual(harness.memory_block(None), [])

    def test_tool_envelope_shape(self):
        env = harness.tool_envelope('get_crypto_price', {'symbol': 'ETH'},
                                    {'price_usd': 3412.55, 'change_24h_pct': -1.8})
        head, *body = env.split('\n')
        self.assertIn('[get_crypto_price | symbol=ETH | fetched ', head)
        self.assertTrue(head.endswith('| fresh]'))
        self.assertIn('price_usd=3412.55', body)
        self.assertIn('change_24h_pct=-1.8', body)
        self.assertNotIn('{', env)

    def test_tool_envelope_error(self):
        env = harness.tool_envelope('get_crypto_price', {'symbol': 'XYZ'},
                                    {'error': 'unknown_symbol', 'valid_examples': ['BTC', 'ETH']})
        self.assertIn('error=unknown_symbol', env)
        self.assertIn('valid_examples=BTC, ETH', env)

    def test_search_envelope_is_a_digest(self):
        env = harness.tool_envelope('web_search', {'query': 'x'},
                                    {'status': 'ok', 'text': 'RAW PAYLOAD', 'summary': 'brief'})
        self.assertNotIn('RAW PAYLOAD', env)

    def test_finished_turn_compacts_to_stale(self):
        env = harness.tool_envelope('get_crypto_price', {'symbol': 'ETH'}, {'price_usd': 3412.55})
        st = harness.compact_envelope(env)
        self.assertIn('| STALE]', st.split('\n')[0])
        self.assertIn('3412.55 (past value, call again for current)', st)
        turn = [{'role': 'user', 'content': 'hi'}, {'role': 'tool', 'content': env}]
        out = harness.compact_turn(turn)
        self.assertEqual(out[0], turn[0])
        self.assertIn('STALE', out[1]['content'])

    def test_budget_and_compaction_keeps_last_turns(self):
        turns = []
        for i in range(9):
            turns.append([{'role': 'user', 'content': f'q{i}'},
                          {'role': 'assistant', 'content': f'a{i}'}])
        older, kept = harness.split_for_compaction(turns, keep_turns=6)
        self.assertEqual(len(kept), 6)
        self.assertEqual(kept[0][0]['content'], 'q3')
        self.assertEqual(len(older), 3)
        self.assertGreater(harness.estimate_tokens('x' * 100), 0)
        self.assertFalse(harness.should_compact('s', None, turns))
        self.assertTrue(harness.should_compact('s' * 70000, None, turns))

    def test_ungrounded_numbers(self):
        draft = 'It is 3,412 dollars now.'
        self.assertEqual(harness.ungrounded_numbers(draft, 'price_usd=3412.55'), [])
        # a different item's value with no fresh result for it is flagged
        self.assertEqual(harness.ungrounded_numbers('and gold is 2,650.', 'price_usd=3412.55'),
                         [2650.0])
        self.assertEqual(harness.ungrounded_numbers('It is 9,999 dollars.', 'price_usd=3412.55'),
                         [9999.0])
        # small counting words and ctx numbers never trip the guard
        self.assertEqual(harness.ungrounded_numbers('two options at 21:36', '',
                                                    ctx_text='time: 2026-12-05 21:36'), [])

    def test_refusal_guard(self):
        self.assertIsNotNone(harness.guard_refusal("I can't access live data for that."))
        self.assertIsNone(harness.guard_refusal('It is 3,412 dollars.'))

    def test_speech_normalisation_keeps_history_raw(self):
        self.assertEqual(harness.normalize_for_speech('BTC is $70,000'), 'bitcoin is 70,000 dollars')
        self.assertEqual(harness.normalize_for_speech('up 4%'), 'up 4 percent')

    def test_interrupt_marker_is_permanent_and_idempotent(self):
        once = harness.interrupted('It is 24 degrees and')
        self.assertTrue(once.endswith('[interrupted by user]'))
        self.assertEqual(harness.interrupted(once), once)

    def test_recall_ranks_archive(self):
        arch = [{'at': '21:30', 'text': 'User: price of bitcoin'},
                {'at': '21:40', 'text': 'User: weather in Dhaka'}]
        out = harness.recall('bitcoin price', arch)
        self.assertIn('STALE', out.split('\n')[0])
        self.assertIn('bitcoin', out)
        self.assertIn('results=none', harness.recall('zebra', arch))

    def test_summary_prompt_is_exact_shape(self):
        msgs = harness.summary_messages('old notes', 'User: hi')
        self.assertEqual([m['role'] for m in msgs], ['system', 'user'])
        self.assertIn('<previous_memory>\nold notes', msgs[1]['content'])
        self.assertIn('<conversation>\nUser: hi', msgs[1]['content'])
        self.assertIn('at HH:MM', msgs[1]['content'])


class FillerTests(unittest.TestCase):
    """Filler must not become part of the reply, the transcript, or history."""

    def test_filler_is_not_in_played(self):
        r = Reply(1, 'price of bitcoin')
        r.filler = 'One moment.'
        r.chunks = {1: 'One moment.', 2: 'Bitcoin is 61,183 dollars.'}
        r.heard = {1: 'One moment.', 2: 'Bitcoin is 61,183 dollars.'}
        r.filler_seqs = {1}
        self.assertEqual(r.played, 'Bitcoin is 61,183 dollars.')

    def test_filler_rotates_without_repeating(self):
        c = Connection(SimpleNamespace(), SimpleNamespace(closed=True))
        picks = [c.next_filler() for _ in range(6)]
        self.assertTrue(all(a != b for a, b in zip(picks, picks[1:])))
        self.assertEqual(set(picks), set(FILLERS))

    def test_no_scaffold_reaches_the_search_box(self):
        q = requested_search('No, what is the price of Ethereum?')
        self.assertIsNotNone(q)
        self.assertFalse(q.lower().startswith('no'))
        self.assertIn('ethereum', q.lower())


class MemoryTests(unittest.IsolatedAsyncioTestCase):
    """A five-minute conversation must keep its thread across turns and reconnects."""

    @staticmethod
    def conn(session=None):
        async def send(*a, **k):
            return None
        demo = SimpleNamespace()
        if session is not None:
            demo.session = session
        return Connection(demo, SimpleNamespace(closed=False, send_json=send))

    def test_followups_keep_subject_and_aspect(self):
        c = self.conn()
        self.assertIn('bitcoin',
                      c.search_query('What is the current price of Bitcoin?', []).lower())
        q2 = c.search_query('about ethereum', [])
        self.assertIn('ethereum', q2)
        self.assertIn('price', q2)
        q3 = c.search_query('towards its price', [])
        self.assertIn('ethereum', q3)
        self.assertIn('price', q3)
        # an unrelated question is not rewritten into a price lookup
        self.assertIsNone(c.search_query('who directed the matrix', []))

    def test_topic_survives_a_new_connection(self):
        session = {'history': deque(), 'memory': None, 'archive': [],
                   'subject': None, 'aspect': None}
        self.conn(session).search_query('What is the price of Bitcoin?', [])
        b = self.conn(session)          # same demo, new socket after a reconnect
        self.assertIn('bitcoin', b.search_query('and its price now?', []))
        self.assertIs(session['history'], b.history)

    async def test_interrupted_turn_keeps_the_draft(self):
        session = {'history': deque(), 'memory': None, 'archive': [],
                   'subject': None, 'aspect': None}
        c = self.conn(session)
        r = c.reply = Reply(1, 'price of bitcoin')
        r.ctx = '<ctx>\ntime: now\n</ctx>'
        r.draft = 'Bitcoin is 61,183 dollars right now.'
        await c.cancel('interrupted')
        turn = session['history'][-1]
        self.assertIn('time: now', turn[0]['content'])
        self.assertIn('61,183', turn[-1]['content'])
        self.assertIn('[interrupted by user]', turn[-1]['content'])


if __name__ == '__main__':
    unittest.main()