"""Tests for the real-time fixes. No GPU and no model weights needed:

    python -m unittest test_realtime_fixes -v
"""
import base64
import os
import re
import sys
import threading
import time
import unittest
from collections import deque
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch

import answer_check as AC
import base_answer as BA
import speech_worker as W
import stream_worker_2b as SW
import rt_sync
from base_answer import BaseAnswer
from rt_sync import FairLock, Gaps
from speech_client import SpeechClient, TextChunker, VoicePace, speech_seconds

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


class Memory:
    """Shaped like a transformers cache. `heard` is what the thinker remembers, in order."""
    class Layer:
        def __init__(self, heard):
            self.state = {0: torch.tensor([len(heard)])}
            self.heard = heard

    def __init__(self, heard=()):
        self.layers = [self.Layer(list(heard))]

    def add(self, item):
        layer = self.layers[0]
        layer.heard = layer.heard + [item]             # a new object, like torch.cat
        layer.state[0].add_(1)                         # in place, like the recurrent state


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
    rt.stop_rewind, rt.cut_short, rt.unfinished, rt.before_question = True, False, False, None
    rt.past, rt.user_start_id = Memory(), 76
    rt.loop_hold = rt.paced = rt.armed = rt.wait_for_question = False
    rt.user_end_id, rt.tool_end_id, rt.tool_tokens, rt.reply_pause = 77, 78, deque(), 0
    rt.writer, rt.go, rt.next_question, rt.armed_tick = None, False, None, 0
    rt.silence_user_codes = np.zeros(8, np.int16)
    rt.pace, rt.verbose, rt.voice_ticks = None, False, {'speech': 0, 'silent': 0, 'pauses': 0, 'holes': 0}
    rt.piece_open = False
    rt.voice_speed, rt.events = deque(maxlen=200), []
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


class SpeechStreamTest(unittest.TestCase):
    """AIDEN_SPEECH_STREAM=1: a piece is played while the rest of it is made."""
    FRAME = 1920

    class Engine:
        """Makes one 80 ms frame after the other, like Qwen3-TTS. `wrong` is added to early audio."""
        def __init__(self, wav, clock, frame_s=0.039, decode_s=0.015, wrong=0.0):
            self.wav, self.clock, self.frame_s, self.decode_s, self.wrong = wav, clock, frame_s, decode_s, wrong
            self.decoded, self.at_frame, self.decode_fails, self.exact, self.rounding = [], lambda n: None, False, False, 0.0

        def synthesize(self, text, on_frame=None):
            n = len(self.wav) // SpeechStreamTest.FRAME
            for i in range(1, n + 1):
                self.clock[0] += self.frame_s
                self.at_frame(i)
                if on_frame:
                    on_frame(list(range(i)))
            self.clock[0] += self.decode_s
            return [self.wav], W.RATE

        def decode(self, frames):
            if self.decode_fails:
                raise RuntimeError('no memory')
            self.clock[0] += self.decode_s
            self.decoded.append(len(frames))
            return self.wav[:len(frames) * SpeechStreamTest.FRAME] + self.wrong + self.rounding

        def make_exact(self):
            self.exact, self.rounding = True, 0.0

    @staticmethod
    def speech(*parts, seed=0):
        """Noise and silence, in seconds: speech(0.1, -0.3) is 0.1 s of sound, then 0.3 s of silence."""
        rng = np.random.default_rng(seed)
        x = np.concatenate([(0.15 if s > 0 else 0.0005) * rng.standard_normal(round(abs(s) * W.RATE)) for s in parts])
        return x[:len(x) // 1920 * 1920].astype(np.float32)

    def worker(self, wav, **settings):
        clock, out = [100.0], []
        test = self

        class Backend(W.Qwen3Backend):
            class Cancelled(Exception):
                pass

            def __init__(self, is_cancelled):
                self.is_cancelled, self.info, self.stream, self.stream_note = is_cancelled, {}, True, 'on'
                self.engine = test.Engine(wav, clock, **settings)
        w = W.SpeechWorker(Backend, lambda m: out.append({**m, 'at': clock[0]}))
        patch = mock.patch.object(W.time, 'perf_counter', lambda: clock[0])
        patch.start()
        self.addCleanup(patch.stop)
        return w, out, clock

    @staticmethod
    def pcm(out):
        return np.concatenate([np.frombuffer(base64.b64decode(m['b64']), '<i2') for m in out if m['op'] == 'audio'])

    def say(self, w, text='Rain is likely.', last=False, n=1):
        w.handle({'op': 'text', 'gen': 1, 'rid': 5, 'n': n, 'text': text, 'last': last})

    SHAPES = [(-0.16, 2.0, -0.3), (1.4,), (-0.3, 0.5, -0.12, 0.6, -0.5, 1.2, -0.4), (0.3, -0.9, 0.8, -0.05),
              (-0.08, 0.2, -0.1), (-0.5, 4.5, -0.2), (-1.0,), (0.02, -0.4, 1.0, -0.002)]

    def test_the_parts_are_the_same_audio_as_the_whole_piece(self):
        for seed, shape in enumerate(self.SHAPES):
            for text, last in (('of France is Paris.', False), ('of France is Paris.', True), ('usually because', False)):
                wav = self.speech(*shape, seed=seed)
                w, out, _ = self.worker(wav)
                self.say(w, text, last)
                w.backend.stream = False
                whole, old = len(out), []
                w.emit = old.append
                self.say(w, text, last)
                with self.subTest(shape=shape, text=text, last=last):
                    self.assertEqual(bool(whole), bool(old))
                    if whole:
                        np.testing.assert_array_equal(self.pcm(out), self.pcm(old))
                        self.assertEqual([m['part'] for m in out], list(range(1, whole + 1)))
                        self.assertEqual([bool(m.get('end')) for m in out], [False] * (whole - 1) + [True])
                        self.assertAlmostEqual(out[-1]['total'], len(self.pcm(old)) / W.RATE, places=3)

    def play(self, out):
        """(when the first sound came, seconds of silence because the next part was late)"""
        sounds = [m for m in out if m['op'] == 'audio']
        end = first = sounds[0]['at']
        late = 0.0
        for m in sounds:
            late += max(0.0, m['at'] - end)
            end = max(end, m['at']) + m['dur']
        return first - 100.0, late

    def test_it_is_heard_much_earlier_and_without_a_hole(self):
        for shape in ((-0.16, 2.0, -0.3), (-0.3, 0.5, -0.12, 0.6, -0.3, 1.2, -0.4), (-0.1, 6.0, -0.2)):
            w, out, clock = self.worker(self.speech(*shape))
            self.say(w)
            first, late = self.play(out)
            with self.subTest(shape=shape):
                self.assertLess(first, 0.5)
                self.assertGreater(clock[0] - 100.0, 2 * first)
                self.assertEqual(late, 0.0)
                self.assertLessEqual(len(w.backend.engine.decoded), 9)        # each one costs GPU time

    def test_a_slower_voice_waits_longer_and_a_too_slow_one_is_not_streamed(self):
        wav = self.speech(-0.16, 3.0, -0.3)
        firsts = []
        for frame_s in (0.039, 0.055, 0.065):
            w, out, _ = self.worker(wav, frame_s=frame_s)
            self.say(w)
            first, late = self.play(out)
            firsts.append(first)
            self.assertEqual(late, 0.0, frame_s)
        self.assertEqual(firsts, sorted(firsts))
        w, out, _ = self.worker(wav, frame_s=0.09)
        self.say(w)
        self.assertEqual([m['part'] for m in out], [1])
        self.assertTrue(out[0]['end'])

    def test_stop_in_the_middle_of_a_piece(self):
        w, out, clock = self.worker(self.speech(3.0))
        w.backend.engine.at_frame = lambda n: n == 20 and w.put({'op': 'cancel', 'gen': 2})
        self.say(w)
        w.handle({'op': 'finish', 'gen': 1, 'rid': 5})
        self.assertTrue(out)                                 # it had begun
        self.assertTrue(all(m['at'] < 100.0 + 20 * 0.039 + 0.2 and not m.get('end') for m in out))

    def test_a_failing_decoder_does_not_cost_the_piece(self):
        wav = self.speech(-0.1, 2.0, -0.2)
        w, out, _ = self.worker(wav)
        w.backend.engine.decode_fails = True
        self.say(w)
        np.testing.assert_array_equal(self.pcm(out), np.rint(W.trim_silence(wav, keep_end_s=0.2) * 32767))
        self.assertIn('no memory', w.backend.stream_note)
        self.assertFalse(w.backend.stream)

    def test_audio_that_differs_switches_it_off(self):
        w, out, _ = self.worker(self.speech(-0.1, 2.0, -0.2), wrong=0.05)
        w.backend._check_stream()                            # at start-up, before anyone listens
        self.assertFalse(w.backend.stream)
        self.assertEqual(out, [])
        self.say(w)
        self.assertNotIn('part', out[0])                     # the old way

    def test_rounding_is_cured_and_not_tolerated(self):
        w, out, _ = self.worker(self.speech(-0.1, 2.0, -0.2))
        engine = w.backend.engine
        for at_start, rounding in ((True, 0.01), (True, 0.03), (False, 0.03)):
            engine.exact, engine.rounding, w.backend.stream = False, rounding, True
            if at_start:
                w.backend._check_stream()
                self.assertEqual(w.backend.stream_note, 'on (diff 0.0000, float32)')
            else:
                self.say(w)
            self.assertTrue(engine.exact and w.backend.stream)
            self.say(w)
            self.assertEqual(out[-1]['diff'], 0.0)
        engine.exact, engine.rounding = False, 0.001         # too small to matter
        w.backend._check_stream()
        self.assertEqual((engine.exact, w.backend.stream_note), (False, 'on (diff 0.0010)'))

    def test_the_real_start_up_and_a_piece(self):
        """The constructor as it is, only the model is replaced."""
        for broken in (False, True):
            clock, out = [100.0], []
            engine = self.Engine(self.speech(-0.16, 2.0, -0.3), clock)
            engine.load, engine.Cancelled = lambda: {'tts_model': 'x'}, KeyError
            if broken:
                engine.synthesize, whole = mock.Mock(side_effect=AttributeError('another version')), engine.synthesize
            fake = SimpleNamespace(candidates_from_env=lambda: ['x'], TTSEngine=lambda *a, **k: engine)
            with mock.patch.dict(sys.modules, tts_engine=fake), mock.patch.dict(os.environ, AIDEN_SPEECH_STREAM='1'), \
                    mock.patch.object(W.time, 'perf_counter', lambda: clock[0]):
                w = W.SpeechWorker(W.Qwen3Backend, lambda m: out.append({**m, 'at': clock[0]}))
                self.assertEqual(w.backend.info['stream'][:3], 'off' if broken else 'on ')
                if broken:
                    engine.synthesize = whole
                self.say(w)
            self.assertEqual(len(out) > 1, not broken)
            self.assertEqual({m['op'] for m in out}, {'audio'})

    def test_the_switch(self):
        engine = SimpleNamespace(load=lambda: {}, Cancelled=ValueError)
        fake = SimpleNamespace(candidates_from_env=lambda: ['x'], TTSEngine=lambda *a, **k: engine)
        with mock.patch.dict(sys.modules, tts_engine=fake), mock.patch.object(W.Qwen3Backend, '_check_stream') as check:
            for value, on in (('0', False), ('1', True), ('', False)):
                with mock.patch.dict(os.environ, AIDEN_SPEECH_STREAM=value):
                    self.assertEqual(W.Qwen3Backend(lambda: False).stream, on)
        check.assert_called_once()
        for set_to, default, want in ((None, '1', '1'), ('', '1', '1'), ('0', '1', '0'), ('1', '0', '1')):
            with mock.patch('speech_client.subprocess.Popen') as popen, \
                    mock.patch.dict(os.environ, {} if set_to is None else {'AIDEN_SPEECH_STREAM': set_to}):
                popen.return_value.stdout = []
                client = SpeechClient('qwen3tts', 'python', lambda m: None, settings={'AIDEN_SPEECH_STREAM': default})
                client.closing = True
            self.assertEqual(popen.call_args.kwargs['env']['AIDEN_SPEECH_STREAM'], want)

    def test_the_thinker_hears_the_parts_in_order_and_counts_them(self):
        wav = self.speech(-0.16, 3.0, -0.3)
        w, out, _ = self.worker(wav)
        self.say(w)
        rt = runtime()
        rt.pace = VoicePace()
        rt.outstanding, rt.talker_started = {5: {}}, {5: 0.0}
        rt.pace.asked((5, 1), 2.5, 0.0)
        rt.pace.asked((5, 2), 1.0, 0.0)
        heard = 0.0
        for m in out:
            rt._on_speech({**m, 'gen': rt.synth_gen})
            heard += m['dur']
            self.assertAlmostEqual(rt.reply_s_pending, 1.0 + (0 if m.get('end') else max(0.0, 2.5 - heard)), places=2)
            self.assertEqual(rt.talker_started, {})
        self.assertEqual(len(rt.voice_speed), 1)             # one piece, not one per part
        self.assertAlmostEqual(rt.voice_speed[0][1], heard, places=2)
        got = np.concatenate([*rt.agent_fb_q, rt._agent_pcm_rem]) * 32768
        np.testing.assert_array_equal(np.rint(got), self.pcm(out))
        shown = np.concatenate([np.frombuffer(base64.b64decode(e['b64']), '<i2') for e in rt.events])
        np.testing.assert_array_equal(shown, self.pcm(out))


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


class StopLeakTest(unittest.TestCase):
    """Seen with the real thinker: stopped after "Rain forms when", then asked for the
    capital of France, Aiden answered "when droplets grow too heavy to stay suspended".
    This stand-in does the same: it first completes the sentence its memory ends with."""
    RAIN, FRANCE = [10, 11, 12, 13, 14, 15], [30, 31, 32]

    def tick(self, rt, *ids):
        rt._unmute_for_new_message(list(ids))
        rt._new_input(list(ids))
        rt._remember(list(ids))
        for i in ids:
            rt.past.add(('user', i))
        memory = rt.past.layers[0].heard
        said = [w for who, w in memory if who == 'aiden']
        asked = [w for who, w in memory if who == 'user' and w in (1, 2)]
        script = self.RAIN if 1 in asked and len(said) < len(self.RAIN) else self.FRANCE if 2 in asked else []
        done = len(said) if script is self.RAIN else len([w for w in said if w in self.FRANCE])
        tu = rt._pick_token(likes(script[done]) if done < len(script) else likes(SW.TOK_SILENCE))
        rt.past.add(('aiden', tu) if tu < PAST_BASE else ('blank', 0))
        if tu < PAST_BASE and not rt.dropping:
            rt.reply_tokens.append(tu)
            if not rt.talker_running:
                rt._start_talker()
            self.heard.append(tu)

    def conversation(self, **settings):
        rt, self.heard = runtime(), []
        rt.wait_for_question, rt.max_ahead_s, rt.asr_queue = True, 0.0, deque()
        for k, v in settings.items():
            setattr(rt, k, v)
        self.tick(rt, 76, 1, 77)
        self.tick(rt)
        self.tick(rt)
        self.assertEqual(self.heard, self.RAIN[:3])
        rt.prev_rc = int(SW.SC.RESP_SPEAK)
        rt.stop_reply()
        self.heard = []
        self.tick(rt, 76, 2, 77)
        for _ in range(8):
            self.tick(rt)
        return rt, self.heard

    def test_the_stopped_sentence_does_not_come_back(self):
        self.assertEqual(self.conversation()[1], self.FRANCE)

    def test_this_test_detects_the_old_behaviour(self):
        self.assertEqual(self.conversation(stop_rewind=False)[1][:3], self.RAIN[3:])

    def test_everything_a_stop_must_clear(self):
        rt = runtime()
        rt.asr_queue, rt.wait_for_question = deque([5]), True
        rt._new_input([77])
        rt._start_talker()
        rt.reply_tokens, rt.reply_s_pending = [1, 2], 3.0
        rt.agent_fb_q.append(np.zeros(SW.FRAME))
        rt.stop_reply()
        self.assertFalse(rt.reply_tokens or rt.asr_queue or rt.agent_fb_q or rt.talker_running
                         or rt.armed or rt.reply_pause or rt.reply_s_pending or rt.outstanding)
        self.assertEqual(rt.speech.sent[-1]['gen'], rt.synth_gen)
        audio(rt, 1, np.ones(SW.FRAME * 2), gen=rt.synth_gen - 1)        # late audio of the old reply
        self.assertFalse(rt.agent_fb_q)

    def test_restore_point_is_not_taken_inside_a_reply(self):
        rt = runtime()
        rt._remember([76])
        point = rt.before_question
        rt.talker_running = True
        rt._remember([76])
        rt.talker_running, rt.unfinished = False, True
        rt._remember([76])
        self.assertIs(rt.before_question, point)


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


class QuestionGateTest(unittest.TestCase):
    """Nothing is said unless something was asked, and not before it has been read."""
    def setUp(self):
        self.rt = runtime()
        self.rt.wait_for_question = True

    def says(self):
        return self.rt._pick_token(likes(7)) == 7

    def test_silent_without_a_question(self):
        self.assertFalse(any(self.says() for _ in range(125)))

    def test_opens_at_the_end_of_the_question_and_not_before(self):
        for ids in ([76, 1, 2], [3, 4], [5]):
            self.rt._new_input(ids)
            self.assertFalse(self.says())
        self.rt._new_input([6, 77])
        self.assertTrue(self.says())

    def test_one_question_allows_one_reply(self):
        self.rt._new_input([77])
        self.rt._start_talker()
        self.assertTrue(self.says())
        self.rt._finish_talker(9)
        self.assertTrue(self.says())                       # a pause between two sentences
        self.rt.reply_pause = 0
        self.assertFalse(self.says())

    def test_a_question_during_a_reply_is_answered_next(self):
        self.rt._new_input([77])
        self.rt._start_talker()
        self.rt._new_input([5, 77])
        self.rt._finish_talker(9)
        self.assertTrue(self.says())

    def test_a_tool_result_opens_it_once_read_completely(self):
        self.rt.tool_tokens.extend([78])
        self.rt._new_input([5, 6])
        self.assertFalse(self.says())
        self.rt.tool_tokens.clear()
        self.rt._new_input([78])
        self.assertTrue(self.says())

    def test_stop_withdraws_the_question(self):
        self.rt.asr_queue = deque()
        self.rt._new_input([77])
        self.rt.stop_reply()
        self.assertFalse(self.says())

    def test_off_switch(self):
        self.rt.wait_for_question = False
        self.assertTrue(self.says())


class AnswerCheckTest(unittest.TestCase):
    """Replies from the GPU run of 2 January 2027 that the old tests let through."""
    def fails(self, name, text, **kw):
        _, topic, nums = AC.QUESTIONS[name]
        return AC.problems(text, topic, nums, **kw)

    def test_bad_answers_of_the_gpu_run_fail(self):
        early = self.fails('trains', "It's funny how the same atmosphere can change completely", started_s=-3.4)
        self.assertEqual(len(early), 2, early)                       # too early and off topic
        self.assertTrue(self.fails('trains', 'Trains run on rails.', started_s=-0.1))
        self.assertTrue(self.fails('moon', 'The effect is strongest when the air is and'))
        self.assertTrue(self.fails('rainy days', 'is the ocean The ocean covers about seventy percent of planet'))
        web = self.fails('eiffel tower', 'of Paris is the / The The most 0 feet from the to 9848 the the')
        self.assertGreaterEqual(len(web), 4, web)

    def test_speech_without_a_question_fails(self):
        self.assertTrue(AC.problems("It's funny how the same", asked=False))
        self.assertFalse(AC.problems('', asked=False))

    def test_wrong_number_or_no_answer_fails(self):
        self.assertTrue(self.fails('eiffel tower', 'The Eiffel Tower is 9848 feet tall.'))
        self.assertTrue(self.fails('moon', ''))

    def test_good_answers_pass(self):
        good = {'trains': 'Trains move freight far more efficiently than trucks per tonne-kilometre',
                'moon': 'The moon is slowly moving away from the Earth, about 3.8 centimetres each year.',
                'rainy days': 'I really enjoy rainy days because they bring a cozy atmosphere.',
                'eiffel tower': 'The Eiffel Tower is 1,083 feet tall, which is 330 metres.'}
        for name, text in good.items():
            self.assertEqual(self.fails(name, text, started_s=0.4), [], name)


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


class MeasuredPaceTest(unittest.TestCase):
    """AIDEN_SPEECH_PACING=measured. Lengths and times are from the RTX 5090."""
    REAL = {'I know that trains': 1.34, 'Rain forms when': 1.50, 'water vapor in the air': 1.28,
            'into liquid water droplets.': 1.83, 'a very old': 1.01, 'is approximately 330 meters': 2.28,
            'tall, including its antennas.': 2.54, 'and the sound': 0.85, 'at around 300 meters': 1.77}

    def test_length_of_numbers_and_long_words(self):
        new = [abs(speech_seconds(t) - s) for t, s in self.REAL.items()]
        old = [abs(TextChunker().estimate_s(t) - s) for t, s in self.REAL.items()]
        self.assertLess(max(new), 0.6)                       # the same words vary by this much
        self.assertLess(sum(new), sum(old) / 2)
        self.assertGreater(speech_seconds('1,083 feet'), speech_seconds('ten feet') + 0.5)
        self.assertEqual(speech_seconds(' ... '), 0.0)

    def test_a_wrong_guess_does_not_stay_in_the_count(self):
        pace = VoicePace()
        for n, guess in ((1, 2.0), (2, 1.0), (3, 1.5)):
            pace.asked((7, n), guess, 0.0)
        pace.arrived((7, 1), 1.2, 0.84, 0.9)                 # 0.8 s shorter than expected
        self.assertEqual(pace.pending_s(), 2.5)
        pace.arrived((7, 3), 1.5, 0.98, 2.0)                 # piece 2 was silent, nothing came
        self.assertEqual(pace.pending_s(), 0.0)
        self.assertEqual(pace.busy_s(2.0), 0.0)
        pace.asked((7, 4), 1.0, 3.0)
        pace.asked((8, 1), 1.5, 3.0)                         # the next answer
        pace.forget(7)
        self.assertEqual(pace.pending_s(), 1.5)

    def test_it_learns_the_speed_of_the_voice(self):
        pace = VoicePace()
        for n in range(10):
            pace.asked((1, n), 1.0, n)
            pace.arrived((1, n), 1.0, 1.48, n + 1)           # twice as slow as the RTX 5090
        self.assertAlmostEqual(pace.work_s(1.0), 1.48, places=2)

    def test_long_pieces_are_asked_for_earlier(self):
        def asked_at(words):
            c = TextChunker(pace=VoicePace())
            c.pieces = 1
            c.update(words + ' next')
            left = 4.0
            while c.take(left) is None:
                left -= 0.08
                self.assertGreater(left, 0)
            return left
        short, long = asked_at('the old red sun'), asked_at('approximately seventeen thousand passengers')
        self.assertGreater(long, short + 0.5)
        for words, left in (('the old red sun', short), ('approximately seventeen thousand passengers', long)):
            self.assertGreater(left, VoicePace().work_s(speech_seconds(words)) + 0.2)

    class Words:
        """A decoder for words that are numbered in order."""
        def __init__(self, text):
            self.words = text.split(' ')

        def decode(self, ids, **_k):
            return ' '.join(self.words[int(i)] for i in ids)

    def speak(self, text, measured, limit, word_s=0.33):
        """The worker's own pacing code, step by step, with a voice that takes as long as the real one."""
        rt = runtime()
        rt.tok, rt.writer, clock, job = self.Words(text), mock.MagicMock(), [100.0], None
        if measured:
            rt.pace = VoicePace()
            rt.chunker = TextChunker(pace=rt.pace)
        rt.max_ahead_s, done, silent, begun, seen = limit, False, 0.0, False, 0
        rt._ask_next = lambda: None
        with mock.patch.object(time, 'monotonic', lambda: clock[0]), \
                mock.patch.object(SW, 'clean', lambda t: t):
            rt._start_talker()
            for tick in range(1500):
                clock[0] += 0.08
                jobs = [m for m in rt.speech.sent if m['op'] == 'text']
                if job is None and len(jobs) > seen:
                    job, seen = jobs[seen], seen + 1
                    job['s'] = 1.15 * speech_seconds(job['text'])       # longer than expected
                    job['at'] = clock[0] + 0.25 + 0.49 * job['s']
                if job and clock[0] >= job['at']:
                    rt._on_speech({'op': 'audio', 'gen': rt.synth_gen, 'rid': 1, 'tick': 1, 'n': job['n'],
                                   'ms': 1000 * (0.25 + 0.49 * job['s']), 'dur': job['s'], 'b64': base64.b64encode(
                                       np.ones(round(job['s'] * SW.RATE), '<i2').tobytes()).decode()})
                    job, begun = None, True
                if rt.agent_fb_q:
                    rt.agent_fb_q.popleft()
                elif begun and (job or not done):
                    silent += 0.08
                elif begun and done and len(jobs) == seen:
                    break
                held = rt._ahead_s() > rt.max_ahead_s > 0
                n = len(rt.reply_tokens)
                if not done and not held and n < min(len(rt.tok.words), tick * 0.08 / word_s):
                    rt.reply_tokens.append(n)
                if rt.talker_running:
                    rt.chunker.update(rt._reply_text(), waiting=True)
                    rt._speak_text(tick)
                    if len(rt.reply_tokens) == len(rt.tok.words):
                        rt._finish_talker(tick)
                        done = True
            else:
                self.fail('the answer never ended')
        pieces = [m['text'] for m in rt.speech.sent if m['op'] == 'text']
        self.assertEqual(' '.join(pieces), text)             # nothing lost, nothing twice
        return silent, pieces

    TEXT = ('Rain forms when water vapor in the air cools down, usually because it rises and hits a cold surface like '
            'a mountain or a warm ocean. As it cools, the water vapor turns into tiny liquid droplets that stick '
            'together to make up clouds. When these droplets get heavy enough, they fall to the ground as rain.')

    def test_fewer_pauses_in_a_whole_answer(self):
        old, old_pieces = self.speak(self.TEXT, False, 2.5)
        new, pieces = self.speak(self.TEXT, True, 4.5)
        self.assertGreater(old, 1.0)                         # the simulation shows the problem
        self.assertLess(new, old / 2)
        self.assertLessEqual(len(pieces), len(old_pieces))   # and not by cutting it into bits

    def test_a_low_limit_and_long_words_do_not_stop_the_answer(self):
        text = 'Internationalization, institutionalization, telecommunications infrastructure notwithstanding.'
        self.speak(text, True, 1.0)

    def test_the_worker_counts_the_pauses_that_are_heard(self):
        rt = runtime()
        rt.user_q, rt.silence_frame, rt.in_pause = deque(), np.zeros(SW.FRAME, np.float32), False
        rt.mimi = SimpleNamespace(encode=lambda x: torch.zeros(2, 8, 1))
        frame = np.ones(SW.FRAME, np.float32)

        def steps(n, frames=()):
            rt.agent_fb_q.extend(frames)
            for _ in range(n):
                rt._next_audio_frames()
        with mock.patch.object(torch.Tensor, 'cuda', lambda x: x):
            steps(3)                                         # nothing was asked
            rt.outstanding, rt.talker_started = {1: {}}, {1: 0.0}
            steps(4)                                         # waiting for the first sound is no pause
            rt.talker_started = {}
            steps(8, [frame] * 5)                            # 5 heard, 3 silent
            steps(6, [frame] * 4)                            # 4 heard, 2 silent
            rt.outstanding = {}
            steps(5)                                         # the answer is over
            self.assertEqual(rt.voice_ticks, {'speech': 9, 'silent': 5, 'pauses': 2, 'holes': 0})
            rt.outstanding, sound = {2: {}}, np.ones(SW.FRAME * 2, '<i2')
            part = {'op': 'audio', 'gen': 0, 'rid': 2, 'n': 1, 'b64': base64.b64encode(sound.tobytes()).decode()}
            rt._on_speech({**part, 'part': 1})
            steps(5)                                         # 2 heard, then the next part is 3 steps late
            rt._on_speech({**part, 'part': 2, 'end': True, 'total': 0.32})
            steps(4)                                         # 2 heard, and 2 before the next piece
            self.assertEqual(rt.voice_ticks, {'speech': 13, 'silent': 10, 'pauses': 4, 'holes': 3})

    def test_what_was_heard_of_a_cut_answer(self):
        c = TextChunker(pace=VoicePace())
        words = 'I know that trains are a common way to travel between cities'.split()
        tail = speech_seconds('travel between cities')
        self.assertEqual(c.unheard_words(words, tail), 3)
        self.assertEqual(c.unheard_words(words, 0.0), 0)
        self.assertEqual(c.unheard_words(words, 99.0), len(words))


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


class FakeWriterModel:
    """Writes `script[question]`, one character per token, and records what it was given."""
    class Out:
        def __init__(self, cache):
            self.last_hidden_state, self.past_key_values = self, cache

        def __getitem__(self, _key):
            return self.past_key_values

    def __init__(self, script):
        self.script, self.model, self.calls = script, self, 0

    def embed_tokens(self, x):
        return x

    def __call__(self, inputs_embeds, past_key_values=None, use_cache=True):
        self.calls += 1
        cache = past_key_values if past_key_values is not None else Memory()
        for i in inputs_embeds[0].tolist():
            cache.add(i)
        return self.Out(cache)

    def lm_head(self, cache):
        seen = CharTok().decode(cache.layers[0].heard)
        prompt, _, written = seen.rpartition('</think>\n\n')
        key = max((k for k in self.script if k in prompt), key=prompt.rfind, default=None)
        answer, at = CharTok()(self.script.get(key, ''))['input_ids'], len(CharTok()(written)['input_ids'])
        nxt = answer[at] if at < len(answer) else CharTok.END
        return torch.nn.functional.one_hot(torch.tensor([[nxt]]), 70000)


class CharTok:
    """One token per character; the markers are single tokens, as in the real tokenizer."""
    END, CALL = 60001, 60002
    marks = {'<|im_end|>': END, '<tool_call>': CALL}

    def convert_tokens_to_ids(self, mark):
        return self.marks[mark]

    def __call__(self, text, **_k):
        for mark, i in self.marks.items():
            text = text.replace(mark, chr(i))
        return {'input_ids': [ord(c) for c in text]}

    def decode(self, ids, **_k):
        text = ''.join(chr(int(i)) for i in ids)
        for mark, i in self.marks.items():
            text = text.replace(chr(i), mark)
        return text


class BaseAnswerTest(unittest.TestCase):
    """AIDEN_ANSWER_BACKEND=base, with a scripted model in place of Qwen."""
    WEB = {'status': 'ok', 'answer': 'The Eiffel Tower is 330 metres tall.',
           'results': [{'title': 'Official site', 'url': 'https://x.fr', 'excerpt': 'Height 330 m, built in 1889.'}]}

    def setUp(self):
        self.script = {'trains': 'Trains save fuel. They carry a lot.', 'moon': 'The Moon pulls on the sea.',
                       '<tool_response>': 'It is 330 metres tall.'}
        self.make()

    def make(self):
        self.rt = rt = runtime()
        rt.tok, rt.events = CharTok(), []
        rt.emit = rt.events.append
        self.model, self.lora = FakeWriterModel(self.script), [True]
        rt.writer = BaseAnswer(self.model, rt.tok, self.lora, [ord('P')], rt.emit, device='cpu')
        rt.writer.prepare()
        rt.wait_for_question, rt.respond_thr, rt.answer_timeout_s, rt.tick_s = True, 0.28, 1.5, 0.08
        rt.starts, rt.uact_hist, rt.asr_queue = {'thinker': 0, 'timeout': 0}, [0], SimpleNamespace(
            pending_count=0, clear=lambda: None)
        rt.max_ahead_s = 0                       # the voice is not simulated here

    def write(self):
        for _ in range(400):
            if not self.rt.writer.has_work() or self.rt.writer.waiting_tool:
                return
            self.rt.writer.step()

    def tick(self, respond=False, own_word=None):
        """The text and voice part of one step; returns the word token or None."""
        rt = self.rt
        rt.tick_index += 1
        logits = torch.zeros(SW.TOK_SILENCE + 1)
        logits[SW.TOK_TEXT_BLANK] = 1
        if own_word is not None:
            logits[own_word] = 2
        tu = rt._base_word(logits, 1 if respond else 0, 0.0)
        word = tu < PAST_BASE
        if word:
            rt.reply_tokens.append(tu)
            if not rt.talker_running:
                rt._start_talker()
        elif rt.talker_running and not rt.writer.busy():
            rt._finish_talker(rt.tick_index)
        return tu if word else None

    def ask(self, text):
        self.rt.ask_writer(text)
        self.rt._new_input([self.rt.user_end_id])

    def reply(self, **kw):
        out = ''
        for i in range(200):
            self.write()
            tu = self.tick(**kw)
            out += chr(tu) if tu is not None else ''
            if out and tu is None and not self.rt.talker_running:
                break
        return out

    def test_the_base_model_answers_and_the_thinkers_own_words_are_not_used(self):
        self.ask('trains')
        self.assertEqual(self.reply(own_word=ord('Z')), self.script['trains'])
        self.assertTrue(self.lora[0], 'the LoRA must be on again for the thinker')
        self.assertEqual(self.rt.starts, {'thinker': 1, 'timeout': 0})

    def test_silent_until_the_question_is_complete_and_the_thinker_agrees(self):
        for _ in range(30):
            self.assertIsNone(self.tick(respond=True))
        self.rt.ask_writer('trains')
        self.write()
        self.assertIsNone(self.tick(respond=True), 'the thinker has not read the question yet')
        self.rt._new_input([self.rt.user_end_id])
        self.assertIsNone(self.tick(respond=False))
        self.assertIsNotNone(self.tick(respond=True))

    def test_answers_after_the_timeout_if_the_thinker_never_agrees(self):
        self.ask('trains')
        self.write()
        waited = 0
        while self.tick() is None:
            waited += 1
        self.assertEqual(waited, 18)             # 1.5 s
        self.assertEqual(self.rt.starts, {'thinker': 0, 'timeout': 1})
        self.make()
        self.rt.answer_timeout_s = 0
        self.ask('trains')
        self.write()
        self.assertTrue(all(self.tick() is None for _ in range(100)))

    def test_one_question_gets_one_answer_and_the_next_one_keeps_the_conversation(self):
        self.ask('trains')
        self.reply(respond=True)
        self.assertTrue(all(self.tick(respond=True) is None for _ in range(30)))
        before = self.model.calls
        self.ask('moon')
        self.assertEqual(self.reply(respond=True), self.script['moon'])
        prompt = self.rt.tok.decode(self.rt.writer.points[-1][0])
        self.assertIn(self.script['trains'], prompt)
        self.assertEqual(self.model.calls - before, 1 + len(self.script['moon']), 'only the new turn is read')

    def test_stop_cancels_between_two_tokens_and_nothing_leaks(self):
        self.ask('trains')
        for _ in range(8):                       # still writing
            self.rt.writer.step()
            self.tick(respond=True)
        self.assertTrue(self.rt.writer.has_work() and self.rt.talker_running)
        self.rt.stop_reply(1)
        calls = self.model.calls
        self.assertFalse(self.rt.writer.has_work())
        self.rt.writer.step()
        self.assertEqual(self.model.calls, calls, 'no model work after Stop')
        self.assertTrue(all(self.tick(respond=True) is None for _ in range(30)))
        self.rt.dropping = False                 # a complete new message does this
        self.ask('moon')
        self.assertEqual(self.reply(respond=True), self.script['moon'])
        prompt = self.rt.tok.decode(self.rt.writer.points[-1][0])
        self.assertNotIn('[interrupted', prompt, 'the model would say it aloud')
        self.assertIn('note: the user interrupted your answer to "trains"', prompt)

    def test_only_whole_sentences_of_a_cut_answer_stay(self):
        """On the GPU, Base copied the marker and unfinished sentences into 8 of 10 later answers."""
        w = self.rt.writer
        for heard, kept in (('Trains run on rails. They are', 'Trains run on rails.'), ('Trains are a', None), ('', None)):
            w.reset()
            w.question('trains')
            w.cancel(heard)
            self.assertEqual([m['text'] for m in w.messages], ['trains', kept] if kept else [])
            w.question('moon')
            self.assertEqual(w._turn()[0]['text'], 'moon', 'the note is not part of the question')
            asked = self.rt.tok.decode(w.messages[-1]['ids'])
            self.assertIn(f'after you said "{heard}"' if heard else 'before you said anything', asked)
            w.withdraw()                         # the user had not finished: the note comes again
            w.question('moon and sea')
            self.assertIn('interrupted', self.rt.tok.decode(w.messages[-1]['ids']))
            w.finished()
            w.question('rain')
            self.assertNotIn('interrupted', self.rt.tok.decode(w.messages[-1]['ids']), 'told once')

    def test_found_facts_survive_an_interruption(self):
        w = self.rt.writer
        w.question('How tall is the Eiffel Tower?')
        w.tool_pending('web_search')
        w.tool_result('web_search', {'query': 'x'}, {'status': 'ok', 'answer': 'It is 330 meters tall.'})
        w.cancel('The Eiffel Tower is')
        self.assertIn('330 meters', w.messages[-1]['text'])

    def test_the_old_marker_is_still_there_with_the_switch_off(self):
        w = self.rt.writer
        w.note_interruptions = False
        w.question('trains')
        w.cancel('Trains are a')
        self.assertEqual(w.messages[-1]['text'], 'Trains are a [interrupted by user]')

    def test_an_unfinished_question_is_withdrawn_from_both_memories(self):
        self.script['how rain forms'] = 'Rain forms when water vapor cools.'
        self.script['Can you explain'] = 'Explain what?'
        self.ask('trains')
        self.reply(respond=True)
        kept = list(self.rt.writer.messages)
        for read in (True, False):               # has the thinker read the first part already?
            self.rt.before_question, self.rt.past = 'before', 'after'
            self.rt.asr_queue.tokens = [] if read else [self.rt.user_start_id, 1, 2]
            self.ask('Can you explain')
            for _ in range(4):                   # already writing, and even speaking
                self.rt.writer.step()
                self.tick(respond=read)
            with mock.patch('stream_worker_2b.fork', lambda past: past):
                self.rt.stop_reply(1, withdraw=True)
            self.assertEqual(self.rt.past, 'before')
            self.assertEqual(self.rt.writer.messages, kept)
            self.assertFalse(self.rt.go or self.rt.armed or self.rt.talker_running or self.rt.writer.has_work())
        self.rt.dropping = False                 # the complete message does this
        self.ask('Can you explain how rain forms')
        self.assertEqual(self.reply(respond=True), 'Rain forms when water vapor cools.')
        self.assertNotIn('interrupted', self.rt.tok.decode(self.rt.writer.points[-1][0]))

    def test_a_token_computed_while_stop_arrives_is_dropped(self):
        self.ask('trains')
        for _ in range(3):
            self.rt.writer.step()
        inner = self.rt.writer._forward

        def late(ids, cache):
            result = inner(ids, cache)
            self.rt.writer.cancel()
            return result
        self.rt.writer._forward = late
        self.rt.writer.step()
        self.assertIsNone(self.rt.writer.next_token())
        self.assertFalse(self.rt.writer.busy())

    def test_a_question_during_an_answer_waits_for_its_end(self):
        self.ask('trains')
        self.write()
        self.tick(respond=True)
        self.ask('moon')
        self.assertEqual(self.reply(), self.script['trains'][1:])
        self.assertEqual(self.reply(respond=True), self.script['moon'])

    def search(self, result=None):
        self.ask('How tall is the Eiffel Tower')
        self.rt.writer.tool_pending('web_search')
        for _ in range(40):
            self.write()
            self.assertIsNone(self.tick(respond=True), 'no word before the result')
        self.rt.writer.tool_result('web_search', {'query': 'eiffel tower'}, result or self.WEB)
        return self.reply(respond=True)

    def test_web_answer_waits_for_the_result_and_gets_all_of_it(self):
        self.assertEqual(self.search(), self.script['<tool_response>'])
        given = self.rt.writer.messages[2]['text']
        for part in ('330 metres', 'Official site', 'Height 330 m, built in 1889.', '| fresh]'):
            self.assertIn(part, given)

    def test_wrong_number_is_written_again_then_replaced_by_the_search_answer(self):
        self.script['<tool_response>'] = 'It is 12345 metres tall.'
        self.script['<harness>'] = 'It is 330 metres tall.'
        self.assertEqual(self.search(), 'It is 330 metres tall.')
        self.assertEqual(self.rt.writer.stats['guard_retries'], 1)
        self.script['<harness>'] = 'It is 777 metres tall.'
        self.make()
        self.assertEqual(self.search(), self.WEB['answer'])
        self.assertEqual(self.rt.writer.stats['guard_fallbacks'], 1)

    def test_facts_are_spoken_soon_but_never_before_they_are_checked(self):
        text = 'The tower in Paris is 330 metres tall and it has 99999 steps today.'
        for hold, before in (('needed', 'The tower in Paris is 330 metres tall and it has'),
                             ('words', 'The tower in Paris is 330 metres tall')):
            with self.subTest(hold):
                rows = self.spoken(text, AIDEN_WEB_HOLD=hold)
                first = next(len(written) for written, out in rows if out)
                self.assertLess(first, 25, 'the first words must not wait for the whole sentence')
                self.assertNotIn('99999', rows[-1][1])
                self.assertEqual(rows[-1][1], before + BA.UNSURE)

    def test_refusal_although_the_result_is_there_is_replaced(self):
        self.script['<tool_response>'] = self.script['<harness>'] = 'I cannot access live data.'
        self.assertEqual(self.search(), self.WEB['answer'])

    # ---------------------------------------------------------------- web answers, rows 36 and 37
    LONG = {'status': 'ok', 'answer': 'The Eiffel Tower is 330 metres tall.', 'results': [
        {'title': f'Site {i}', 'url': 'https://x.fr', 'excerpt': f'Source {i}. ' + 'The iron tower was built for a fair. ' * 9
         + f'It has {1660 + i} steps.'} for i in range(1, 4)]}

    def spoken(self, text, result=None, **env):
        """What may be spoken after each token of this answer: a list of (written, released)."""
        self.script['<tool_response>'] = text
        with mock.patch.dict(os.environ, env):
            self.make()
        w, out, rows = self.rt.writer, '', []
        self.rt.writer.question('How tall')
        w.tool_pending('web_search')
        w.tool_result('web_search', {'query': 'x'}, result or self.WEB)
        draft = w.draft
        while w.has_work() and w.draft is draft:
            w.step()
            while w.draft is draft and (t := w.next_token()) is not None:
                out += chr(t)
            rows.append((''.join(map(chr, draft.tokens)), out))
        return rows

    def test_checked_words_are_spoken_without_waiting_for_three_more(self):
        text = 'The Eiffel Tower is about 330 metres tall today.'
        def written(rows, words):                # how much was written when these words were free
            return next(len(w) for w, out in rows if out.startswith(words))
        new, old = self.spoken(text), self.spoken(text, AIDEN_WEB_HOLD='words')
        for words in ('The', 'The Eiffel Tower is', 'The Eiffel Tower is about 330'):
            self.assertLess(written(new, words), written(old, words), words)
        self.assertEqual(written(new, 'The Eiffel Tower is about 330'), len('The Eiffel Tower is about 330 m'))
        self.assertEqual((new[-1][1], old[-1][1]), (text, text))

    def test_a_number_or_a_refusal_is_never_spoken_half(self):
        """Every beginning that is released must be free of the word that fails a check later."""
        for hold in ('needed', 'words'):
            for text, never in (
                    ('The tower in Paris is 1 083 feet tall.', '083'),
                    ('The tower in Paris is 9 848 feet tall.', '9'),
                    ('The tower in Paris is 777 metres tall.', '777'),
                    ('Well, the tower is nice but I cannot access live data today.', 'cannot'),
                    ("Well, the tower is nice. Sorry, I can't check the current height.", "can't"),
                    ("Well, the tower is nice. I am unable to get that from the internet.", 'unable'),
                    ("Well, that one is easy, but I don't have access to it. I don't have get real-time data.", 'get')):
                with self.subTest(text, hold=hold):
                    rows = self.spoken(text, AIDEN_WEB_HOLD=hold)
                    if hold == 'needed':
                        self.assertNotIn(never, rows[-1][1])
                    if hold == 'needed' and 'access to it' not in text and '083' not in text:
                        self.assertTrue(rows[-1][1].endswith(BA.UNSURE), rows[-1][1])

    def test_a_mistake_in_the_first_three_words_is_written_again_as_before(self):
        for text in ('It is 777 metres tall.', 'I cannot access live data.', "I can't check current heights."):
            for hold in ('needed', 'words'):
                with self.subTest(text, hold=hold):
                    self.assertEqual(self.spoken(text, AIDEN_WEB_HOLD=hold)[-1][1], '')
                    self.assertEqual(self.rt.writer.stats['guard_retries'], 1)

    def test_harmless_words_like_i_and_cannot_are_spoken_once_it_is_clear(self):
        for text in ('The tower is tall and I think it cannot fall over.', "Visitors can't climb it and I don't mind."):
            self.assertEqual(self.spoken(text)[-1][1], text)

    def test_the_answer_and_one_short_source_are_read(self):
        self.search(self.LONG)
        short = self.rt.writer.messages[2]['text']
        self.make()
        with mock.patch.dict(os.environ, {'AIDEN_WEB_READ': 'full'}):
            self.make()
        self.search(self.LONG)
        full = self.rt.writer.messages[2]['text']
        for given in (short, full):
            self.assertIn(self.LONG['answer'], given)
            self.assertIn('Site 1: Source 1.', given)
        self.assertIn('Source 3.', full)
        self.assertNotIn('Source 2.', short)
        self.assertLess(len(short), len(full) / 3)

    def test_numbers_are_still_checked_against_everything_that_was_found(self):
        self.script['<tool_response>'] = 'It has exactly 1663 steps.'       # only in the third source, not read
        self.assertEqual(self.search(self.LONG), 'It has exactly 1663 steps.')
        self.script['<tool_response>'] = self.script['<harness>'] = 'It has exactly 1999 steps.'
        self.make()
        self.assertNotIn('1999', self.search(self.LONG))

    def test_all_sources_are_read_when_the_search_gave_no_answer(self):
        for answer in ('', 'The sources do not provide the height.', 'No information was found.', 'The height is unknown.',
                       "The page doesn't provide the height."):
            self.assertEqual(BA.brief({**self.LONG, 'answer': answer})['results'], self.LONG['results'], answer)
        self.assertEqual(len(BA.brief(self.LONG)['results']), 1)
        error = {'status': 'error', 'reason': 'x'}
        self.assertEqual(BA.brief(error), error)

    def test_an_excerpt_is_not_cut_inside_a_number(self):
        for length in range(1, 30):
            kept = BA.cut('It is 330 metres or 1,083 feet', length)
            self.assertTrue(set(kept.split()) <= set('It is 330 metres or 1,083 feet'.split()), kept)
            self.assertLessEqual(len(kept), length if ' ' in kept else 30)

    def test_the_time_to_the_first_word_is_recorded(self):
        self.search(self.LONG)
        row = self.rt.writer.times[-1]
        self.assertGreater(row['read_tokens'], 50)
        self.assertGreaterEqual(row['parts'], 1)
        self.assertTrue(0 <= row['started_s'] <= row['read_s'] <= row['released_s'] <= row['taken_s'], row)
        self.ask('trains')
        self.reply(respond=True)
        self.assertEqual(len(self.rt.writer.times), 1, 'only answers with found facts')

    def test_old_results_are_marked_as_not_current(self):
        self.search()
        w = self.rt.writer
        old = re.sub(r'fetched [\d-]+', 'fetched 2001-01-01', w.messages[2]['envelope'])
        w.messages[2] = dict(w.messages[2], envelope=old)
        w.question('moon')
        self.assertIn('| STALE]', w.messages[2]['text'])
        self.assertIn('not current', w.messages[2]['text'])

    def test_a_tool_call_is_sent_not_spoken(self):
        self.script['umbrella'] = ('<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n'
                                  '<parameter=date>\ntoday\n</parameter>\n</function>\n</tool_call>')
        self.script['<tool_response>'] = 'It is 15 degrees.'
        self.ask('umbrella')
        for _ in range(200):
            self.write()
            self.assertIsNone(self.tick(respond=True))
        calls = [e for e in self.rt.events if e['op'] == 'stream_tool']
        self.assertEqual(calls, [{'op': 'stream_tool', 'name': 'get_weather',
                                  'args': {'city': 'Paris', 'date': 'today'}}])
        self.rt.writer.tool_result('get_weather', calls[0]['args'], {'status': 'ok', 'temperature_c': 15})
        self.assertEqual(self.reply(), 'It is 15 degrees.')

    def test_no_result_is_admitted(self):
        self.ask('How tall')
        self.rt.writer.tool_pending('web_search')
        self.rt.writer.waiting_tool = ('web_search', time.monotonic() - 60)
        self.rt.writer.step()
        self.assertEqual(self.reply(respond=True), BA.harness.FALLBACK)
        self.rt.writer.tool_result('web_search', {}, self.WEB)     # too late: not spoken
        self.assertTrue(all(self.tick(respond=True) is None for _ in range(30)))

    def test_text_is_cleaned_and_grows_only_at_its_end(self):
        full, seen = '**Trains** use\n\n- less fuel: 50% of it.', ''
        for n in range(len(full) + 1):
            now = BA.clean(full[:n])
            self.assertTrue(now.startswith(seen), (seen, now))
            seen = now
        self.assertEqual(seen, 'Trains use - less fuel: 50% of it.')


class GapsTest(unittest.TestCase):
    """The base model may use the GPU only between two ticks."""
    def setUp(self):
        self.clock = mock.patch.object(rt_sync.time, 'monotonic', time.perf_counter)   # Windows: 16 ms steps
        self.clock.start()
        self.addCleanup(self.clock.stop)

    def run_both(self, word_ms, seconds=2.0, layers=24, tick_ms=55):
        lock, late, words, stop = FairLock(), [], [0], threading.Event()
        gaps = Gaps(lock, 0.08)
        gaps.stopped = stop.is_set

        def busy(ms):
            end = time.perf_counter() + ms / 1000
            while time.perf_counter() < end:
                time.sleep(0)

        def writer():
            while not stop.is_set():
                gaps.enter()
                for _ in range(layers):
                    busy(word_ms / layers)
                    gaps.between()
                words[0] += 1
                gaps.leave()
        t = threading.Thread(target=writer)
        t.start()
        due = time.perf_counter()
        for _ in range(int(seconds / 0.08)):
            time.sleep(max(0.0, due - time.perf_counter()))
            with lock:
                time.sleep(tick_ms / 1000)
            late.append((time.perf_counter() - due) * 1000)
            due += 0.08
            gaps.next_tick_at = due
        stop.set()
        t.join(5)
        self.assertFalse(t.is_alive())
        return sorted(late), words[0], gaps

    def test_a_word_longer_than_the_gap_does_not_delay_the_ticks(self):
        late, words, _ = self.run_both(word_ms=45)          # the gap is 25 ms
        self.assertLess(late[int(len(late) * 0.9)], 80)
        self.assertGreaterEqual(words, 5)

    def test_without_any_gap_it_still_moves_and_counts_it(self):
        _, words, gaps = self.run_both(word_ms=20, tick_ms=79)
        self.assertGreater(gaps.forced, 0)
        self.assertGreaterEqual(words, 1)

    def test_the_tickers_own_layers_are_not_paused(self):
        gaps = Gaps(FairLock(), 0.08)
        self.assertFalse(gaps.between(pause=lambda: self.fail('paused')))

    def test_stop_in_the_middle_of_a_word(self):
        """The rest of the word is not computed, the lock is free and the LoRA on for the thinker."""
        lock, lora, seen = FairLock(), [True], []
        model = FakeWriterModel({'trains': 'Trains save fuel.'})
        writer = BaseAnswer(model, CharTok(), lora, [ord('P')], seen.append, device='cpu')
        writer.prepare()
        writer.question('trains')
        gaps = writer.gaps = Gaps(lock, 0.08)
        layers = []

        def forward(inputs_embeds, past_key_values=None, use_cache=True):
            for n in range(24):
                if n == 5:
                    gaps.until = 0.0                          # the next tick is due
                    gaps.next_tick_at = 0.0
                writer._between()
                layers.append((n, lora[0]))
        model.__class__ = type('Layered', (FakeWriterModel,), {'__call__': lambda _s, **kw: forward(**kw)})
        gaps.next_tick_at = time.perf_counter() + 1
        enter = gaps.enter

        def tick_with_stop():
            seen.append(('thinker may run', lora[0], lock._owner))
            writer.cancel()
            gaps.next_tick_at = time.perf_counter() + 1
            enter()
        gaps.enter()
        gaps.enter = tick_with_stop
        writer.step()
        gaps.leave()
        self.assertEqual(seen, [('thinker may run', True, None)])
        self.assertEqual(layers, [(n, False) for n in range(5)])
        self.assertTrue(lora[0])
        self.assertIsNone(lock._owner)
        self.assertFalse(writer.busy())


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
