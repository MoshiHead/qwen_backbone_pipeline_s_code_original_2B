"""Stop, interruptions and pauses: the real connection code with timed speech (no GPU, no models).

The microphone, the transcripts and the worker are simulated in real time. The worker follows
the protocol of stream_worker_2b.py: a question is answered 0.9 s later in pieces of 0.6 s,
which are made faster than they are heard; a question that arrives during an answer waits for
its end, as with AIDEN_INTERRUPT=queue. What is checked is what the user would hear.

Every scenario also runs with the new switches off. It must fail there, or it tests nothing.
"""
import asyncio
import base64
import io
import time
import unittest
import wave
from types import SimpleNamespace
from unittest import mock

import numpy as np

import answer_check as AC
import native_stream as NS
import turn_control as TC

OFF = {'AIDEN_SPOKEN_STOP': '0', 'AIDEN_INTERRUPT': 'queue', 'AIDEN_BARGE_IN_WORDS': '0',
       'AIDEN_JOIN_SPEECH_S': '0', 'AIDEN_HOLD_WHILE_TALKING': '0'}
RAIN = 'Can you explain how rain forms?'
TRAINS = 'Tell me what you know about trains.'
FRAME = 512
PIECE_S = 0.6


class Worker:
    """Answers "<question>" with eight pieces of audio; `yields`: it also reacts to voice itself.
    `words_first_s`: the first words come this long after the question, before their audio."""
    def __init__(self, yields=False, first_s=0.9, pieces=8, words_first_s=None, broken_voice=False):
        self.words_first_s, self.broken_voice = words_first_s, broken_voice
        self.first_s, self.pieces, self.yields = first_s, pieces, yields
        self.queue, self.info = asyncio.Queue(), {'answers': 'base', 'native_tools': False}
        self.gen, self.rid, self.busy, self.waiting, self.log = 0, 0, False, None, []
        self.speaking = False
        self.tasks, self.inbox = set(), asyncio.Queue()
        self._later(self._read())

    def feed_user(self, pcm):
        pass

    def send(self, msg):
        self.log.append(msg)
        self.inbox.put_nowait(msg)

    async def _read(self):
        while True:                              # one message after the other, like stdin
            msg = await self.inbox.get()
            await asyncio.sleep(0.03)            # the step in progress
            if msg['op'] == 'stop':
                self.gen, self.busy, self.waiting = self.gen + 1, False, None
                self.queue.put_nowait({'op': 'stop_ok', 'stop_id': msg['stop_id'], 'response_id': self.rid})
            elif msg['op'] in ('words_final', 'text') and msg['text']:
                if self.busy:
                    self.waiting = msg['text']
                else:
                    self.busy, self.gen = True, self.gen + 1
                    self._later(self._answer(msg['text'], self.gen))

    def _later(self, coro):
        t = asyncio.ensure_future(coro)
        self.tasks.add(t)
        t.add_done_callback(self.tasks.discard)

    async def _answer(self, text, gen):
        self.busy, self.speaking, done = True, False, ''
        await asyncio.sleep(self.words_first_s or self.first_s)
        if gen != self.gen:
            return
        self.rid, self.speaking = self.rid + 1, True
        rid, pcm = self.rid, base64.b64encode(b'\1\0' * 100).decode()
        if self.words_first_s:
            self.queue.put_nowait({'op': 'stream_text', 'response_id': rid, 'text': f'<{text}>'})
            await asyncio.sleep(self.first_s - self.words_first_s)
            if gen != self.gen:
                return
        if self.broken_voice:
            self.queue.put_nowait({'op': 'stream_error', 'response_id': rid, 'reason': 'synth_error'})
            self.queue.put_nowait({'op': 'stream_done', 'response_id': rid, 'reason': 'synth_error'})
            self.busy = self.speaking = False
            return
        for i in range(self.pieces):
            done = f'<{text}> part {i}'
            self.queue.put_nowait({'op': 'stream_text', 'response_id': rid, 'text': done})
            self.queue.put_nowait({'op': 'stream_audio', 'response_id': rid, 'dur': PIECE_S, 'b64': pcm})
            await asyncio.sleep(0.4)
            if gen != self.gen:
                return
        self.queue.put_nowait({'op': 'stream_reply', 'response_id': rid, 'text': done})
        self.queue.put_nowait({'op': 'stream_done', 'response_id': rid, 'reason': 'done'})
        self.busy, self.speaking, waiting, self.waiting = False, False, self.waiting, None
        if waiting:
            await self._answer(waiting, gen)

    def voice_yield(self):
        """The thinker heard the user talk over the answer. In silence it does not react."""
        if self.busy and self.speaking:
            self.gen, self.busy = self.gen + 1, False
            self.queue.put_nowait({'op': 'stream_cancel', 'reason': 'yield', 'response_id': self.rid})


class Scene:
    """One conversation in real time, with everything that the user would hear."""
    def __init__(self, script, env=None, **worker):
        self.script, self.env, self.worker_args = script, env or {}, worker

    async def run(self, tail_s=0.5):
        self.t0 = time.monotonic()
        self.worker = Worker(**self.worker_args)
        self.events, self.play, self.spoken = [], [], []
        ws = SimpleNamespace(closed=False, send_json=self._receive)
        demo = SimpleNamespace(stream=self.worker, input=SimpleNamespace(call=self._recognise), web_search=None)
        with mock.patch.dict('os.environ', self.env):
            self.conn = NS.NativeConnection(demo, ws)
        for step in self.script:
            await getattr(self, '_' + step[0])(*step[1:])
        await self._quiet(tail_s)
        self.sent = [m['op'] for m in self.worker.log]
        await self.conn.close()
        for t in list(self.worker.tasks):
            t.cancel()
        return self

    now = property(lambda self: time.monotonic() - self.t0)

    # ---- the page
    async def _receive(self, d):
        d = {**d, 't': self.now}
        self.events.append(d)
        if d['type'] == 'stream_audio':
            a = max(self.now, self.play[-1][1] if self.play else 0)
            self.play.append([a, a + d['dur'], d['response_id'], self._text(d['response_id'])])
        elif d['type'] == 'cancel':
            self.play = [[a, min(b, self.now), r, x] for a, b, r, x in self.play if a < self.now]
        elif d['type'] == 'generation_done':
            end, rid, epoch = (self.play[-1][1] if self.play else 0), d['response_id'], d['epoch']

            async def drained():
                await asyncio.sleep(max(0, end - self.now))
                await self.conn.message({'type': 'playback_drained', 'response_id': rid, 'epoch': epoch})
            self.worker._later(drained())

    def _text(self, rid):
        return next((e['text'] for e in reversed(self.events)
                     if e['type'] == 'partial' and e['response_id'] == rid), '')

    # ---- the microphone: the loudness of a clip says which of `spoken` it is
    async def _mic(self, seconds, level):
        start = time.monotonic()
        for i in range(round(seconds * NS.RATE / FRAME)):
            self.conn.pcm_frame(np.full(FRAME, level, dtype='<i2').tobytes())
            await asyncio.sleep(max(0, start + (i + 1) * FRAME / NS.RATE - time.monotonic()))

    async def _say(self, text, seconds=None):
        seconds = seconds or max(0.45, 0.3 * len(text.split()))
        self.spoken.append([text, round(seconds * NS.RATE / FRAME) * FRAME, self.now, None])
        if self.worker.yields:
            self.worker._later(self._yield_after(0.6, seconds))
        await self._mic(seconds, 1000 + 10 * len(self.spoken))
        self.spoken[-1][3] = self.now

    async def _yield_after(self, s, seconds):
        await asyncio.sleep(s)
        if seconds > s:
            self.worker.voice_yield()

    async def _quiet(self, seconds):
        await self._mic(seconds, 0)

    async def _until_heard(self, seconds=0.5):
        """Wait until Aiden has been audible for that long."""
        end = time.monotonic() + 6
        while time.monotonic() < end and not (self.play and self.now >= self.play[-1][0] + 0.02):
            await self._mic(0.064, 0)
        await self._quiet(seconds)

    async def _noise(self, seconds):
        self.spoken.append(['', round(seconds * NS.RATE / FRAME) * FRAME, self.now, self.now + seconds])
        await self._mic(seconds, 1000 + 10 * len(self.spoken))

    async def _type(self, text):
        await self.conn.message({'type': 'text', 'text': text})

    async def _button(self):
        await self.conn.message({'type': 'stop'})

    async def _recognise(self, payload):
        await asyncio.sleep(0.06)
        with wave.open(io.BytesIO(base64.b64decode(payload['wav_b64']))) as w:
            x = np.frombuffer(w.readframes(w.getnframes()), '<i2')
        out = []
        for k, (text, n, *_rest) in enumerate(self.spoken, 1):
            part = (x == 1000 + 10 * k).sum() / n
            words = text.split()
            out += words[:len(words) if part > 0.95 else int(part * len(words))]
        return {'text': ' '.join(out), 'ms': 60}

    # ---- what was heard
    def heard(self, since=0.0):
        """Questions whose answers were audible, in order, without repeats."""
        out = []
        for a, b, _r, text in self.play:
            q = text[1:].split('>')[0]
            if b > max(a, since) + 0.01 and (not out or out[-1] != q):
                out.append(q)
        return out

    def talked_over(self, longest=0.05, reaction=0.0):
        """Seconds during which Aiden was audible while the user talked, `reaction` s after the start."""
        bad = 0.0
        for _text, _n, a, b in self.spoken:
            for p, q, *_ in self.play:
                bad += max(0, min(b, q) - max(a + reaction, p))
        return 0.0 if bad <= longest else round(bad, 2)

    def said_by(self, k=-1):
        return self.spoken[k][3]

    def began(self):
        return [round(a, 2) for a, _b, _r, _t in self.play]


def scenarios():
    """name -> (script, what the user must hear afterwards, worker settings)."""
    ask = [('quiet', 0.3), ('say', TRAINS), ('until_heard',)]
    return {
        '1 stop': (ask + [('say', 'Stop.'), ('quiet', 5)], lambda s: [TRAINS]),
        '2 actually stop': (ask + [('say', 'Actually, stop!'), ('quiet', 5)], lambda s: [TRAINS]),
        '3 how do trains stop': ([('quiet', 0.3), ('say', 'How do trains stop?'), ('quiet', 3)],
                                 lambda s: ['How do trains stop?']),
        # as long as in the recording of the GPU run (1.16 s, then 0.58 s of silence)
        '4 stop and ask': (ask + [('say', 'Actually, stop!', 1.16), ('quiet', 0.6), ('say', RAIN), ('quiet', 4)],
                           lambda s: [TRAINS, RAIN]),
        '5 new question': (ask + [('say', 'What is the capital of France?'), ('quiet', 4)],
                           lambda s: [TRAINS, 'What is the capital of France?']),
        '6 stop, then ask': (ask + [('say', 'Stop.'), ('quiet', 2), ('say', RAIN), ('quiet', 4)],
                             lambda s: [TRAINS, RAIN]),
        '7 pause in a question': ([('quiet', 0.3), ('say', 'Can you explain'), ('quiet', 0.8),
                                   ('say', 'how rain forms?'), ('quiet', 4)], lambda s: [RAIN]),
    }


def faults(name, scene, expected):
    """What a user would complain about. Empty = the scenario is fine."""
    bad = []
    if scene.heard() != expected:
        bad.append(f'heard answers to {scene.heard()}, expected {expected}')
    over = scene.talked_over(reaction=1.1 if scene.spoken[-1][2] > 2 else 0)
    if over:
        bad.append(f'Aiden talked over the user for {over} s')
    last = scene.said_by(-1)
    if name[0] in '12':
        late = [p for p in scene.play if p[1] > last + 0.5]
        if late:
            bad.append(f'audio {late[-1][1] - last:.1f} s after "stop"')
    elif name[0] in '4567':
        new = [a for a, _b, _r, t in scene.play if t.startswith(f'<{expected[-1]}>')]
        if not new or not 0 <= new[0] - last < 2.2:
            bad.append(f'the new answer began {new[0] - last if new else -1:.1f} s after the question')
    return bad


class TurnTest(unittest.IsolatedAsyncioTestCase):
    async def play(self, env, names=None, **worker):
        todo = {n: v for n, v in scenarios().items() if names is None or n[0] in names}
        scenes = await asyncio.gather(*(Scene(script, env, **worker).run() for script, _ in todo.values()))
        return {n: (s, faults(n, s, want(s))) for (n, (_, want)), s in zip(todo.items(), scenes)}

    async def test_all_scenarios(self):
        both = await asyncio.gather(self.play({}), self.play({}, yields=True))
        for yields, result in zip((False, True), both):     # without and with the thinker's own reaction
            for name, (scene, bad) in result.items():
                with self.subTest(name, thinker_yields=yields):
                    self.assertEqual(bad, [], f'began {scene.began()}')

    async def test_the_scenarios_fail_with_the_old_behaviour(self):
        """Only "How do trains stop?" was right before, and 5 if the thinker stopped by itself."""
        both = await asyncio.gather(self.play(OFF), self.play(OFF, yields=True))
        for result, fine in zip(both, (['3'], ['3', '5'])):
            self.assertEqual([n[0] for n, (_s, bad) in result.items() if not bad], fine,
                             {n: bad for n, (_s, bad) in result.items()})

    async def test_each_switch_alone(self):
        """Every switch is needed for the scenario that it was made for."""
        cases = [('AIDEN_SPOKEN_STOP', '0', '2'), ('AIDEN_INTERRUPT', 'queue', '5'),
                 ('AIDEN_JOIN_SPEECH_S', '0', '7')]
        out = await asyncio.gather(*(self.play({k: v}, n) for k, v, n in cases))
        for (key, _v, _n), result in zip(cases, out):
            for name, (_scene, bad) in result.items():
                self.assertTrue(bad, f'{key}=off did not change "{name}"')

    async def more(self, *scripts, env=None, **worker):
        return await asyncio.gather(*(Scene(s, env, **worker).run() for s in scripts))

    async def test_pauses(self):
        three, slow, after, filler, take_back = await self.more(
            [('say', 'Tell me'), ('quiet', 0.7), ('say', 'about the moon'), ('quiet', 0.9),
             ('say', 'and the sea.'), ('quiet', 3)],
            [('say', 'Can you explain'), ('quiet', 1.35), ('say', 'how rain forms in the desert?'), ('quiet', 3)],
            [('say', TRAINS), ('until_heard', 1.5), ('say', RAIN), ('quiet', 3)],
            [('say', 'Actually,'), ('quiet', 1.5), ('say', RAIN), ('quiet', 3)],
            [('say', TRAINS), ('quiet', 0.7), ('say', 'Actually, never mind.'), ('quiet', 4)])
        self.assertEqual(three.heard(), ['Tell me about the moon and the sea.'])
        self.assertEqual(three.talked_over(), 0)
        # the answer was ready while the user was speaking again: it must not start
        self.assertEqual(slow.heard(), ['Can you explain how rain forms in the desert?'])
        self.assertEqual(slow.talked_over(), 0)
        self.assertEqual(after.heard(), [TRAINS, RAIN], 'a question after the answer has begun is a new one')
        self.assertEqual(filler.heard(), ['Actually, ' + RAIN])
        self.assertEqual(take_back.heard(), [])

    async def test_no_words_of_an_answer_that_is_taken_back(self):
        """GPU run v4: the first words were on the page 0.2 s before the user went on."""
        script = [('say', 'Can you explain'), ('quiet', 1.0), ('say', 'how rain forms?'), ('quiet', 4)]
        on, off = await asyncio.gather(*(Scene(script, {'AIDEN_TEXT_WITH_VOICE': v}, words_first_s=0.15).run()
                                         for v in '10'))
        shown = lambda s: {e['response_id'] for e in s.events if e['type'] == 'partial'}
        for s in (on, off):
            self.assertEqual(s.heard(), ['Can you explain how rain forms?'])
        self.assertEqual(len(shown(off)), 2, 'without the switch the page shows the answer that is taken back')
        self.assertEqual(len(shown(on)), 1)
        kinds = [e['type'] for e in on.events if e['type'] in ('partial', 'stream_audio', 'reply')]
        self.assertEqual(kinds[:2], ['partial', 'stream_audio'])
        first = next(e for e in on.events if e['type'] == 'partial')
        self.assertGreater(first['waited_s'], 0.5)       # the tests need the time of the first word

    async def test_words_without_a_voice_are_still_shown(self):
        scene, = await self.more([('say', TRAINS), ('quiet', 3)], words_first_s=0.15, broken_voice=True)
        self.assertEqual(scene.heard(), [])
        self.assertTrue([e for e in scene.events if e['type'] == 'partial'])

    async def test_without_the_hold_it_talks_over_the_user(self):
        script = [('say', 'Can you explain'), ('quiet', 1.35), ('say', 'how rain forms in the desert?'), ('quiet', 2)]
        scene, = await self.more(script, env={'AIDEN_HOLD_WHILE_TALKING': '0', 'AIDEN_BARGE_IN_WORDS': '0'})
        self.assertGreater(scene.talked_over(), 0.5)

    async def test_what_is_not_an_interruption(self):
        yeah, echo, noise, idle = await self.more(
            [('say', TRAINS), ('until_heard',), ('say', 'Yeah, okay.'), ('quiet', 6)],
            [('say', TRAINS), ('until_heard',), ('say', 'you know about trains part'), ('quiet', 6)],
            [('say', TRAINS), ('quiet', 1.3), ('noise', 0.4), ('quiet', 6)],
            [('say', 'Stop.'), ('quiet', 3)])
        whole = [TRAINS], 8
        for s in (yeah, echo, noise):
            self.assertEqual((s.heard(), len(s.play)), whole)
            self.assertEqual(s.sent, ['words_final'])
        self.assertEqual(idle.heard(), [])
        self.assertEqual(idle.sent, ['stop'])

    async def test_yeah_as_aiden_finishes(self):
        """GPU run: the transcript came 0.4 s after Aiden's last word, and Aiden answered it."""
        topic = 'Describe trains.'
        script = [('say', topic), ('until_heard', 0.3), ('say', 'Yeah, okay.'), ('quiet', 3)]
        new, old, long = await asyncio.gather(
            Scene(script, pieces=2).run(), Scene(script, {'AIDEN_IGNORE_NODS': '0'}, pieces=2).run(),
            Scene(script, pieces=8).run())
        self.assertLess(new.play[-1][1], new.said_by() + 0.6, 'Aiden must be silent when the transcript comes')
        self.assertEqual(new.heard(), [topic])
        self.assertEqual(new.sent, ['words_final'])
        self.assertEqual(old.heard(), [topic, 'Yeah, okay.'])
        self.assertEqual((long.heard(), len(long.play)), ([topic], 8))

    async def test_a_breath_heard_as_yeah_is_not_part_of_the_question(self):
        new, old = await asyncio.gather(
            *(Scene([('say', 'Yeah.'), ('quiet', 0.7), ('say', TRAINS), ('quiet', 3)], env).run()
              for env in ({}, {'AIDEN_IGNORE_NODS': '0'})))
        self.assertEqual(new.heard(), [TRAINS])
        self.assertEqual(new.sent, ['words_final'])
        self.assertEqual(old.heard(), ['Yeah. ' + TRAINS])

    async def test_the_words_are_checked_twice_as_often_over_aidens_voice(self):
        async def reaction(env):
            scene = await Scene([('say', TRAINS), ('until_heard',), ('say', 'Stop it now', 0.9), ('quiet', 1)], env).run()
            return next(e['t'] for e in scene.events if e['type'] == 'cancel') - scene.spoken[-1][2]
        # "Stop" can be heard after 0.3 s. Checks: 0.13, 0.32, 0.51 s and 0.13, 0.51 s, plus 0.06 s of work
        new, old = await asyncio.gather(reaction({}), reaction({'AIDEN_BARGE_IN_CHECK_S': '0.38'}))
        self.assertLess(new, 0.5)
        self.assertGreater(old, new + 0.1)

    async def test_a_noise_does_not_lose_the_question(self):
        """The thinker takes a cough for speech and cancels an answer nobody has heard yet."""
        scene = Scene([('say', TRAINS), ('quiet', 1.45), ('noise', 0.45), ('quiet', 4)])
        run = asyncio.ensure_future(scene.run())
        await asyncio.sleep(0.3 * 7 + 1.45 + 0.3)
        scene.worker.voice_yield()
        await run
        self.assertEqual(scene.heard(), [TRAINS])

    async def test_button_and_typed_messages(self):
        button, typed, typed_stop, pending = await self.more(
            [('type', TRAINS), ('until_heard',), ('button',), ('quiet', 2), ('type', RAIN), ('quiet', 3)],
            [('type', TRAINS), ('until_heard',), ('type', RAIN), ('quiet', 3)],
            [('type', TRAINS), ('until_heard',), ('type', 'Actually, stop.'), ('quiet', 3)],
            [('type', TRAINS), ('quiet', 0.4), ('type', RAIN), ('quiet', 3)])
        self.assertEqual(button.heard(), [TRAINS, RAIN])
        self.assertEqual(typed.heard(), [TRAINS, RAIN])
        self.assertEqual(typed_stop.heard(), [TRAINS])
        self.assertEqual(pending.heard(), [RAIN])
        for s in (button, typed, typed_stop):    # nothing of the old answer after the cancel
            c = next(e['t'] for e in s.events if e['type'] == 'cancel')
            self.assertFalse([e for e in s.events if e['type'] in ('stream_audio', 'partial', 'reply')
                              and e['t'] > c and e['response_id'] == 1])


class PhraseTest(unittest.TestCase):
    def test_commands(self):
        for s in ('Stop.', 'Actually, stop.', 'Actually, stop!', 'Be quiet.', 'Stop talking.', 'Cancel that.',
                  'stop', 'Stop, stop, stop!', 'Okay Aiden, please stop now.', 'Could you please stop talking?',
                  'Never mind.', 'Wait.', 'Shut up!', "That's enough, thank you.", 'No. Stop it.',
                  'Tell me about trains. Actually, stop.'):
            self.assertEqual(TC.split_stop(s), (True, ''), s)

    def test_command_with_a_question(self):
        for s, rest in (('Actually, stop! ' + RAIN, RAIN), ('Actually, stop. ' + RAIN, RAIN),
                        ('actually stop can you explain how rain forms', 'Can you explain how rain forms'),
                        ('Stop, tell me about trains', 'Tell me about trains'),
                        ('Wait, what is the capital of France?', 'What is the capital of France?'),
                        ('Cancel that. How do trains stop?', 'How do trains stop?')):
            self.assertEqual(TC.split_stop(s), (True, rest))

    def test_who_wants_to_speak(self):
        said = 'Trains are a wonderful way to travel'
        for s in ('Actually,', 'Wait', 'What is', 'No', 'But why', 'My favourite is'):
            self.assertTrue(TC.wants_floor(s, said), s)
        for s in ('Yeah', 'Oh', 'Okay, great', 'I see', 'a wonderful way', 'What', 'Yet, oh.', ''):
            self.assertFalse(TC.wants_floor(s, said), s)

    def test_yeah_is_an_answer_only_to_a_question(self):
        fact, offer = 'Trains run on rails.', 'I can look that up. Would you like me to?'
        for s, over, said, nothing in (('Yeah, okay.', True, fact, True), ('Yeah, okay.', True, offer, False),
                                       ('Yes.', False, offer, False), ('Yes.', False, 'Let me know if you need more.', False),
                                       ('Yeah.', False, '', True), ('Yeah.', False, fact, True),
                                       ('Great, thanks.', False, fact, False), ('Really?', False, fact, False),
                                       ('No.', False, fact, False), ('Okay, why?', True, fact, False)):
            self.assertEqual(TC.asks_nothing(s, over, said), nothing, (s, said))

    def test_an_internal_note_fails_the_answer_check(self):
        for s in ('I know that [interrupted by user]', 'I know that trains are [interrupted by', '<ctx> Trains run.'):
            self.assertTrue(AC.problems(s, 'trains', complete=False), s)

    def test_ordinary_sentences(self):
        for s in ('How do trains stop?', 'Why did the train stop?', 'What does a stop sign look like?',
                  'Stop signs are red, right?', 'Where is the next bus stop?', "Don't stop.",
                  'Do not stop talking.', 'How do I cancel my subscription?', 'Cancel my meeting tomorrow.',
                  'Is it quiet in space?', 'Can you stop a train with one hand?', 'When will the rain stop?',
                  'How can I stop talking so much?', 'Why should I be quiet in a library?', 'Wait what?',
                  'Tell me about the Stop button.', 'Stop when the light is red, is that the law?'):
            self.assertEqual(TC.split_stop(s), (False, s))


if __name__ == '__main__':
    unittest.main()
