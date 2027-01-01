"""Tests for the real-time fixes. No GPU and no model weights needed:

    python -m unittest test_realtime_fixes -v
"""
import base64
import threading
import time
import unittest
from collections import deque

import numpy as np
import torch

import speech_worker as W
import stream_worker_2b as SW
from rt_sync import FairLock
from speech_client import TextChunker

PAST_BASE = SW.SPECIAL_TOK_START


class FakeSpeech:
    def __init__(self, alive=True):
        self.sent, self.alive = [], alive

    def send(self, msg):
        self.sent.append(msg)
        return self.alive

    def ops(self):
        return [m['op'] for m in self.sent]


class FakeTok:
    words = {1: 'Rain', 2: ' is', 3: ' likely', 4: ' today', 5: '.'}

    def decode(self, ids, **_k):
        return ''.join(self.words.get(int(i), '?') for i in ids)


def runtime(backend='qwen3tts'):
    rt = SW.StreamRuntime.__new__(SW.StreamRuntime)
    rt.gpu_lock, rt.sp_lock = FairLock(), threading.RLock()
    rt.speech, rt.speech_backend, rt.synth_gen = FakeSpeech(), backend, 0
    rt.outstanding, rt.deferred, rt.talker_started = {}, deque(), {}
    rt.agent_fb_q, rt._agent_pcm_rem = deque(), np.zeros(0, np.float32)
    rt.reply_s_pending, rt.speech_failed, rt.seq, rt.tick_index = 0.0, None, 0, 7
    rt.agent_rms_hist, rt.feedback_policy, rt.prev_rc = deque(maxlen=125), 'sound', 0
    rt.talker_running = rt.dropping = False
    rt.talker_response_id = rt.public_response_id = None
    rt.response_seq, rt.reply_tokens, rt.silent_run, rt.last_head_text = 0, [], 0, ''
    rt.tok, rt.chunker, rt.bridge, rt.blank_id = FakeTok(), TextChunker(), None, SW.TOK_TEXT_BLANK
    rt.silence_id, rt.prev_u, rt.no_adjacent_repeats = SW.TOK_SILENCE, SW.TOK_TEXT_BLANK, True
    rt.max_ahead_s, rt.stop_loops, rt.turn_words = 2.5, True, []
    rt.loop_hold = rt.paced = False
    rt.silence_user_codes = np.zeros(8, np.int16)
    rt.events = []
    rt.emit = rt.events.append
    return rt


def audio(rt, rid, pcm, gen=None):
    rt._on_speech({'op': 'audio', 'gen': rt.synth_gen if gen is None else gen, 'rid': rid, 'tick': 1,
                   'b64': base64.b64encode(np.asarray(pcm, '<i2').tobytes()).decode()})


class FairLockTest(unittest.TestCase):
    def test_waiting_thread_is_served_although_the_ticker_never_sleeps(self):
        lock, stop, waits = FairLock(), threading.Event(), []

        def ticker():
            while not stop.is_set():
                with lock:
                    time.sleep(0.01)          # late ticker: asks again immediately

        t = threading.Thread(target=ticker)
        t.start()
        for _ in range(20):
            t0 = time.perf_counter()
            with lock:
                waits.append(time.perf_counter() - t0)
        stop.set()
        t.join()
        self.assertLess(max(waits), 0.1)

    def test_reentrant_and_exclusive(self):
        lock, n, peak = FairLock(), [0], [0]

        def work():
            for _ in range(200):
                with lock, lock:
                    n[0] += 1
                    peak[0] = max(peak[0], n[0])
                    n[0] -= 1

        ts = [threading.Thread(target=work) for _ in range(6)]
        [t.start() for t in ts]
        [t.join(10) for t in ts]
        self.assertFalse(any(t.is_alive() for t in ts))
        self.assertEqual(peak[0], 1)


class ChunkerTest(unittest.TestCase):
    def speak(self, text, buffered=0.0, **kw):
        """Feed the text word by word, as the thinker writes it; return the pieces."""
        c, out, seen = TextChunker(**kw), [], ''
        for w in text.split(' '):
            seen = (seen + ' ' + w).strip()
            c.update(seen)
            while (p := c.take(buffered)) is not None:
                out.append(p)
        while (p := c.take(buffered, final=True)) is not None:
            out.append(p)
        return out

    def test_nothing_lost_or_repeated(self):
        text = 'Trains move freight far more efficiently than trucks, and it costs 3.5 times less. Want details?'
        for buffered in (0.0, 5.0):
            self.assertEqual(' '.join(self.speak(text, buffered)), text)

    def test_starts_early_then_waits_for_natural_breaks(self):
        text = 'Trains move freight far more efficiently than most trucks do, which saves fuel.'
        pieces = self.speak(text, buffered=5.0)
        self.assertEqual(len(pieces[0].split()), 3)
        self.assertEqual(pieces[1], 'far more efficiently than most trucks do,')

    def test_does_not_split_a_growing_word_or_number(self):
        c = TextChunker()
        for t in ('It', 'It costs', 'It costs 3', 'It costs 3.', 'It costs 3.5', 'It costs 3.5 per ton'):
            c.update(t)
            p = c.take()
            if p:
                break
        self.assertEqual(p, 'It costs 3.5')

    def test_last_word_counts_once_it_stopped_growing(self):
        c = TextChunker()
        c.update('Paris is lovely')
        self.assertIsNone(c.take())
        for _ in range(3):
            c.update('Paris is lovely')
        self.assertEqual(c.take(), 'Paris is lovely')

    def test_pause_flushes_the_rest(self):
        c = TextChunker(idle_ticks=3)
        c.update('Sure')
        self.assertIsNone(c.take())
        for _ in range(3):
            c.update('Sure')
        self.assertEqual(c.take(), 'Sure')


class SpeechWorkerTest(unittest.TestCase):
    class Backend(W.Qwen3Backend):
        class Cancelled(Exception):
            pass

        def __init__(self, is_cancelled):
            self.is_cancelled, self.info, self.hook = is_cancelled, {}, lambda: None

        def text(self, text, last):
            self.hook()
            if self.is_cancelled():
                raise self.Cancelled()
            if text == 'boom':
                raise ValueError('boom')
            yield np.ones(2400, np.float32) * 0.1

    def setUp(self):
        self.out = []
        self.w = W.SpeechWorker(self.Backend, self.out.append)

    def ops(self):
        return [(m['op'], m['rid']) for m in self.out]

    def test_audio_then_done(self):
        for op in ({'op': 'start'}, {'op': 'text', 'text': 'hi'}, {'op': 'finish'}):
            self.w.handle({'gen': 1, 'rid': 5, **op})
        self.assertEqual(self.ops(), [('audio', 5), ('done', 5)])

    def test_cancel_during_generation_emits_nothing(self):
        self.w.backend.hook = lambda: self.w.put({'op': 'cancel', 'gen': 2})
        self.w.handle({'op': 'text', 'gen': 1, 'rid': 5, 'text': 'hi'})
        self.w.handle({'op': 'finish', 'gen': 1, 'rid': 5})
        self.assertEqual(self.out, [])

    def test_error_fails_only_that_response(self):
        self.w.handle({'op': 'text', 'gen': 1, 'rid': 5, 'text': 'boom'})
        self.w.handle({'op': 'finish', 'gen': 1, 'rid': 5})
        self.w.handle({'op': 'start', 'gen': 1, 'rid': 6})
        self.w.handle({'op': 'text', 'gen': 1, 'rid': 6, 'text': 'ok'})
        self.assertEqual(self.ops(), [('error', 5), ('audio', 6)])

    def test_trim_keeps_speech(self):
        x = np.concatenate([np.zeros(12000), 0.3 * np.ones(24000), np.zeros(24000)]).astype(np.float32)
        y = W.trim_silence(x)
        self.assertAlmostEqual(len(y) / 24000, 1.09, places=2)
        self.assertEqual(len(W.trim_silence(np.zeros(4800, np.float32))), 0)


class SpeechEventsTest(unittest.TestCase):
    def test_thinker_hears_exactly_what_is_sent_to_the_browser(self):
        rt = runtime()
        rt.reply_tokens = [1, 2]
        rt._start_talker()
        rng = np.random.default_rng(0)
        pcm = rng.integers(-9000, 9000, 2 * 1920 + 700).astype('<i2')
        audio(rt, 1, pcm[:3000])
        audio(rt, 1, pcm[3000:])
        rt._finish_talker(20)
        rt._on_speech({'op': 'done', 'gen': 0, 'rid': 1})
        sent = b''.join(base64.b64decode(e['b64']) for e in rt.events if e['op'] == 'stream_audio')
        self.assertEqual(sent, pcm.tobytes())
        heard = np.concatenate(list(rt.agent_fb_q))
        self.assertEqual(len(rt.agent_fb_q), 3)          # the unfinished frame is padded, not lost
        np.testing.assert_allclose(heard[:len(pcm)] * 32768, pcm, atol=1e-2)
        self.assertEqual([e['op'] for e in rt.events][-2:], ['stream_reply', 'stream_done'])

    def test_next_reply_waits_until_the_previous_audio_is_complete(self):
        rt = runtime()
        rt._start_talker()
        rt._finish_talker(3)
        rt._start_talker()
        rt._emit_response(2, {'op': 'stream_text', 'response_id': 2})
        audio(rt, 1, np.ones(1920))
        self.assertEqual([(e['op'], e['response_id']) for e in rt.events], [('stream_audio', 1)])
        rt._on_speech({'op': 'done', 'gen': 0, 'rid': 1})
        self.assertEqual([(e['op'], e['response_id']) for e in rt.events][1:],
                         [('stream_done', 1), ('stream_text', 2)])

    def test_cancel_discards_late_audio_and_unheard_audio(self):
        rt = runtime()
        rt._start_talker()
        audio(rt, 1, np.ones(1920 * 4))
        rt._cancel_synth()
        self.assertEqual(len(rt.agent_fb_q), 0)
        n = len(rt.events)
        audio(rt, 1, np.ones(1920), gen=0)
        self.assertEqual(len(rt.events), n)
        self.assertEqual(rt.speech.sent[-1], {'op': 'cancel', 'gen': 1})

    def test_speech_process_death_ends_the_reply_with_an_error(self):
        rt = runtime()
        rt._start_talker()
        rt._on_speech({'op': 'dead'})
        self.assertEqual([e['op'] for e in rt.events], ['stream_error', 'stream_done'])
        self.assertEqual((rt.speech_failed, rt.outstanding), (1, {}))


class FeedbackTest(unittest.TestCase):
    codes = np.arange(8, dtype=np.int16)

    def test_decision_policy_marks_missing_audio(self):
        rt = runtime()
        rt.feedback_policy, rt.prev_rc = 'decision', int(SW.SC.RESP_SPEAK)
        codes, valid, active = rt._agent_inputs(5, self.codes, 0.0, False, True)
        self.assertEqual((valid, active, int(codes.sum())), (False, 1, 0))

    def test_activity_policy_tells_only_that_aiden_is_audible(self):
        rt = runtime()
        rt.feedback_policy = 'activity'
        self.assertEqual(rt._agent_inputs(5, self.codes, 0.2, True, True)[1:], (False, 1))
        self.assertEqual(rt._agent_inputs(6, self.codes, 0.0, False, False)[1:], (False, 0))

    def test_idle_is_real_silence(self):
        codes, valid, active = runtime()._agent_inputs(5, self.codes, 0.0, False, False)
        self.assertEqual((valid, active), (True, 0))
        np.testing.assert_array_equal(codes, self.codes)

    def test_heard_audio_is_passed_on(self):
        codes, valid, active = runtime()._agent_inputs(5, self.codes, 0.2, True, True)
        self.assertEqual((valid, active), (True, 1))

    def test_by_default_the_signal_follows_the_speaker(self):
        rt = runtime()
        rt.prev_rc = int(SW.SC.RESP_SPEAK)
        self.assertEqual(rt._agent_inputs(5, self.codes, 0.0, False, True)[1:], (True, 0))


class StopTest(unittest.TestCase):
    def test_stop_mutes_a_sentence_in_progress_until_the_next_answer(self):
        rt = runtime()
        rt.asr_queue = deque([1, 2])
        rt.prev_rc, rt.talker_running, rt.reply_tokens = int(SW.SC.RESP_SPEAK), True, [1, 2]
        rt.talker_response_id = rt.public_response_id = 4
        rt.stop_reply(stop_id=9)
        self.assertTrue(rt.dropping)
        self.assertFalse(rt.talker_running)
        self.assertEqual(rt.events[-1], {'op': 'stop_ok', 'response_id': 4, 'stop_id': 9})
        self.assertEqual(rt.speech.ops()[-1], 'cancel')

    def test_a_complete_new_message_ends_the_mute(self):
        rt = runtime()
        rt.user_end_id, rt.dropping = 77, True
        rt._unmute_for_new_message([5, 6])
        self.assertTrue(rt.dropping)
        rt._unmute_for_new_message([7, 77])
        self.assertFalse(rt.dropping)

    def test_stop_while_idle_does_not_mute_the_next_answer(self):
        rt = runtime()
        rt.asr_queue = deque()
        rt.stop_reply()
        self.assertFalse(rt.dropping)


class TokenChoiceTest(unittest.TestCase):
    def pick(self, prev, block=True):
        rt = runtime()
        rt.prev_u, rt.no_adjacent_repeats = prev, block
        logits = torch.zeros(PAST_BASE + 4)
        logits[7], logits[9] = 5.0, 3.0
        return rt._pick_token(logits)

    def test_same_word_never_on_two_adjacent_ticks(self):
        self.assertEqual(self.pick(7), 9)
        self.assertEqual(self.pick(PAST_BASE + 1), 7)      # after a blank the word may come again
        self.assertEqual(self.pick(7, block=False), 7)


def likes(token):
    """Scores of a thinker that wants to say `token`, with blank as its second choice."""
    logits = torch.zeros(SW.TOK_SILENCE + 1)
    logits[token], logits[SW.TOK_TEXT_BLANK] = 5.0, 3.0
    return logits


class PacingTest(unittest.TestCase):
    def speaking(self, heard_later_s, backend='qwen3tts'):
        rt = runtime(backend)
        rt.talker_running = True
        rt.agent_fb_q.extend([np.zeros(SW.FRAME, np.float32)] * round(heard_later_s / SW.TICK_S))
        return rt

    def test_words_wait_while_speech_is_queued_and_continue_afterwards(self):
        rt = self.speaking(3.2)
        self.assertEqual(rt._pick_token(likes(7)), SW.TOK_TEXT_BLANK)
        self.assertTrue(rt.paced)
        while len(rt.agent_fb_q) > 12:
            rt.agent_fb_q.popleft()
        self.assertEqual(rt._pick_token(likes(7)), 7)
        self.assertFalse(rt.paced)

    def test_requested_and_unsent_speech_count_too(self):
        rt = self.speaking(0.0)
        rt.reply_s_pending = 1.6
        rt.chunker.update('one two three four')
        self.assertAlmostEqual(rt._ahead_s(), 1.6 + 4 * rt.chunker.word_s)
        self.assertEqual(rt._pick_token(likes(7)), SW.TOK_TEXT_BLANK)

    def test_off_switch_and_bridge_backend(self):
        rt = self.speaking(30.0)
        rt.max_ahead_s = 0.0
        self.assertEqual(rt._pick_token(likes(7)), 7)
        self.assertEqual(self.speaking(30.0, 'cosyvoice2')._pick_token(likes(7)), 7)

    def test_waiting_does_not_split_a_sentence(self):
        c = TextChunker(idle_ticks=3)
        for _ in range(20):
            c.update('Sure', waiting=True)
        self.assertIsNone(c.take())


class LoopTest(unittest.TestCase):
    class Tok:
        def decode(self, ids, **_k):
            return ''.join(f' w{int(i)}' for i in ids)

    def write(self, tokens, **settings):
        """Let the thinker want `tokens` one after the other, as step_tick does."""
        rt = runtime()
        SW._PIECES.clear()
        self.addCleanup(SW._PIECES.clear)
        rt.tok, rt.max_ahead_s = self.Tok(), 0.0
        for k, v in settings.items():
            setattr(rt, k, v)
        rt._start_talker()
        said = []
        for token in tokens:
            tu = rt.prev_u = rt._pick_token(likes(token))
            if tu < PAST_BASE:
                said.append(tu)
                rt.reply_tokens.append(tu)
                rt.chunker.update(SW.dedup_text(rt.reply_tokens, rt.tok))
        return rt, said

    def test_reply_ends_when_a_phrase_returns(self):
        once = list(range(10, 30))
        rt, said = self.write(once * 4)
        self.assertEqual(said, once + once[:SW.LOOP_TOKENS - 1])
        end = next(iter(rt.outstanding.values()))
        self.assertEqual((end['reason'], end['text'].split()), ('loop', [f'w{i}' for i in once]))
        spoken = ' '.join(m['text'] for m in rt.speech.sent if m['op'] == 'text')
        self.assertEqual(spoken.split(), [f'w{i}' for i in once])
        self.assertFalse(rt.talker_running)

    def test_a_new_message_lets_it_speak_again(self):
        once = list(range(10, 30))
        rt, _ = self.write(once * 2)
        self.assertEqual(rt._pick_token(likes(50)), SW.TOK_TEXT_BLANK)
        rt._new_input([])
        self.assertTrue(rt.loop_hold)
        rt._new_input([3])
        self.assertEqual(rt._pick_token(likes(10)), 10)

    def test_short_repeats_are_normal_speech(self):
        tokens = [1, 2, 3, 4, 5, 9, 1, 2, 3, 4, 5, 8, 1, 2, 3, 4, 5, 7]
        self.assertEqual(self.write(tokens)[1], tokens)

    def test_off_switch(self):
        once = list(range(10, 30))
        self.assertEqual(self.write(once * 3, stop_loops=False)[1], once * 3)


class TextTest(unittest.TestCase):
    class Tok:
        words = dict(enumerate(['at', '1', '5', ' degrees', ' per', ' hour', 'It', ' is', ' i', 'ce', '3', '.', 'I']))

        def decode(self, ids, **_k):
            return ''.join(self.words[int(i)] for i in ids)

    def test_numbers_and_sentences_get_their_space_back(self):
        SW._PIECES.clear()
        say = lambda *ids: SW.dedup_text(list(ids), self.Tok())
        self.assertEqual(say(0, 1, 2, 3, 4, 5, 6, 7), 'at 15 degrees per hour It is')
        self.assertEqual(say(8, 9, 12), 'ice I')
        self.assertEqual(say(0, 10, 11, 2), 'at 3.5')
        SW._PIECES.clear()


class BridgePairingTest(unittest.TestCase):
    class Bridge:
        bos_cv2_idx = 9

        def __init__(self):
            self.calls = []

        def user_codes_to_lat(self, x):
            return x.float()

        def macro_forward(self, h, tid, *_a, **_k):
            self.calls.append((int(tid), float(h[0, 0, 0])))
            return torch.zeros(1, 1, 4), None

        def sample_tick_tokens(self, *_a, **_k):
            return torch.zeros(1, 4, dtype=torch.long)

    def test_word_keeps_its_hidden_state_and_none_is_lost(self):
        rt = runtime('cosyvoice2')
        rt.bridge, rt.d_model = self.Bridge(), 2
        cuda = torch.Tensor.cuda
        torch_full, torch_tensor = torch.full, torch.tensor
        cpu = lambda f: (lambda *a, **k: f(*a, **{**k, 'device': 'cpu'}))
        torch.Tensor.cuda, torch.full, torch.tensor = (lambda t: t), cpu(torch_full), cpu(torch_tensor)
        try:
            rt._start_talker()
            h = lambda v: torch.full((1, 2), float(v))
            frames = [np.zeros(8, np.int16)] * 2
            rt.bridge_words.extend([(1, h(10)), (2, h(20))])     # two words within one step
            rt.bridge_last = (2, h(20))
            rt._bridge_step(1, frames)
            rt.bridge_last = (SW.TOK_TEXT_BLANK, h(40))
            rt._bridge_step(3, frames)
            rt._bridge_step(5, frames)
        finally:
            torch.Tensor.cuda, torch.full, torch.tensor = cuda, torch_full, torch_tensor
        self.assertEqual(rt.bridge.calls, [(1, 10.0), (2, 20.0), (-1, 40.0)])
        self.assertEqual(rt.speech.ops(), ['start', 'tokens', 'tokens', 'tokens'])


if __name__ == '__main__':
    unittest.main()
