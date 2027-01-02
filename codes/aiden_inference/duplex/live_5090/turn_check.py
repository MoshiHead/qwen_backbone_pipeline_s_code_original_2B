"""Stop, interruptions and pauses, spoken to the running server like a user would.

    python turn_check.py '{"url": "ws://127.0.0.1:8998/ws", "origin": "http://127.0.0.1:8998",
                           "clips": {"stop": {"path": "stop.wav", "text": "Stop."}, ...}}'
    python turn_check.py --record OUT_DIR PYTHON_OF_THE_VOICE     records those clips

It plays recordings (16 kHz mono) into the microphone channel and keeps a clock of what the
user hears. A scenario fails if Aiden speaks without being asked, goes on after "stop", lets
old audio or text through, speaks while the user speaks, or answers the wrong question.
"""
import asyncio
import base64
import hmac
import json
import re
import sys
import time
import traceback
import wave
from pathlib import Path

import aiohttp
import numpy as np

import answer_check as AC

FRAME = 512                          # samples per microphone packet
STOP_S = 1.0                         # silent this long after the user began to say "stop"
SWITCH_S = 1.2                       # the same when the user asks something else
SLOW_S, LATE_S = 3.0, 8.0            # first audio after the question: a remark, a failure
GAP_S = 0.5                          # silence inside an answer: a remark
TRAINS, RAIN = AC.QUESTIONS['trains'], AC.RAIN_QUESTION
FRANCE = ('What is the capital city of France?', 'paris', None)
BRAKES = ('How do trains stop?', 'brake brakes braking friction slow slows slowing speed wheels energy', None)
SENTENCES = {
    'trains': 'Tell me what you know about trains.', 'stop': 'Stop.', 'actually_stop': 'Actually, stop!',
    'be_quiet': 'Be quiet.', 'stop_talking': 'Stop talking.', 'cancel_that': 'Cancel that.',
    'trains_stop': 'How do trains stop?', 'rain': 'Can you explain how rain forms?', 'part1': 'Can you explain',
    'part2': 'how rain forms?', 'france': 'What is the capital city of France?', 'yeah': 'Yeah, okay.'}
STOPS = ('stop', 'actually_stop', 'be_quiet', 'stop_talking', 'cancel_that')
results = []


def read_clip(path):
    """(samples, start and end of the speech in seconds)"""
    with wave.open(str(path)) as f:
        assert f.getframerate() == 16000 and f.getnchannels() == 1, path
        x = np.frombuffer(f.readframes(f.getnframes()), '<i2')
    n = len(x) // 160
    loud = np.flatnonzero(np.sqrt((x[:n * 160].reshape(n, 160).astype(float) ** 2).mean(1)) > 200)
    a, b = int(loud[0]) * 160, int(loud[-1] + 1) * 160
    return x[max(0, a - 800):b + 800], min(a, 800) / 16000, (min(a, 800) + b - a) / 16000


def record(out, python, speaker='Ryan'):
    """Speak all sentences with the Qwen3-TTS voice, but not with Aiden's speaker."""
    import os
    import threading
    from scipy.signal import resample_poly
    from speech_client import SpeechClient
    os.environ['AIDEN_TTS_SPEAKER'] = speaker
    audio, done, errors = {}, threading.Event(), []

    def on_event(m):
        if m['op'] == 'audio':
            audio.setdefault(m['rid'], bytearray()).extend(base64.b64decode(m['b64']))
        elif m['op'] in ('error', 'dead'):
            errors.append(m)
            done.set()
        elif m['op'] == 'done' and m['rid'] == len(SENTENCES):
            done.set()
    voice, clips = SpeechClient('qwen3tts', python, on_event), {}
    voice.wait_ready(600)
    for i, text in enumerate(SENTENCES.values(), 1):
        for msg in ({'op': 'start'}, {'op': 'text', 'text': text, 'last': True}, {'op': 'finish'}):
            voice.send({**msg, 'gen': 1, 'rid': i, 'tick': 0})
    done.wait(180)
    voice.close()
    if errors or len(audio) < len(SENTENCES):
        raise SystemExit(f'the voice did not record every sentence: {errors}')
    Path(out).mkdir(parents=True, exist_ok=True)
    for i, (name, text) in enumerate(SENTENCES.items(), 1):
        x = resample_poly(np.frombuffer(bytes(audio[i]), '<i2').astype(float), 2, 3)
        x = np.clip(x * 9000 / max(1, np.abs(x).max()), -32767, 32767).astype('<i2')
        clips[name] = {'path': str(Path(out) / f'turn_{name}.wav'), 'text': text}
        with wave.open(clips[name]['path'], 'wb') as f:
            f.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
            f.writeframes(x.tobytes())
    print('CLIPS ' + json.dumps(clips), flush=True)


def noise():
    """Half a second of a dull thump: loud, but not speech."""
    t = np.arange(8000) / 16000
    return (np.random.default_rng(1).normal(0, 7000, 8000) * np.exp(-7 * t)).clip(-32000, 32000).astype('<i2')


class Client:
    def __init__(self, ws):
        self.ws, self.events, self.mic, self.play = ws, [], bytearray(), []
        self.on, self.told = True, set()

    async def receive(self):
        async for m in self.ws:
            if m.type != aiohttp.WSMsgType.TEXT:
                continue
            d = json.loads(m.data)
            d['t'] = now = time.monotonic()
            if d['type'] == 'stream_audio':
                s = len(base64.b64decode(d.pop('b64'))) / 48000
                a = max(now, self.play[-1][1] if self.play else 0)
                self.play.append([a, a + s, d.get('response_id')])
            elif d['type'] == 'cancel':
                self.play = [[a, min(b, now), r] for a, b, r in self.play if a < now]
            elif d['type'] == 'generation_done':
                asyncio.ensure_future(self._drained(d))
            self.events.append(d)

    async def _drained(self, d):
        await asyncio.sleep(max(0, (self.play[-1][1] if self.play else 0) - time.monotonic()))
        if not self.ws.closed:
            await self.ws.send_json({'type': 'playback_drained', 'response_id': d['response_id'], 'epoch': d['epoch']})

    async def microphone(self):
        t0, i, size = time.monotonic(), 0, FRAME * 2
        while self.on and not self.ws.closed:
            part = bytes(self.mic[:size])
            del self.mic[:size]
            await self.ws.send_bytes(part + b'\0' * (size - len(part)))
            i += 1
            await asyncio.sleep(max(0, t0 + i * FRAME / 16000 - time.monotonic()))

    async def say(self, clip):
        """Speak a clip; returns when its words began and ended."""
        x, a, b = (clip['samples'], 0, len(clip['samples']) / 16000) if 'samples' in clip else read_clip(clip['path'])
        t = time.monotonic()
        self.mic.extend(x.tobytes())
        await asyncio.sleep(len(x) / 16000)
        return t + a, t + b

    async def until(self, test, timeout):
        end = time.monotonic() + timeout
        while time.monotonic() < end and not self.ws.closed:
            if test():
                return True
            await asyncio.sleep(0.03)
        return False

    def audible(self, now=None):
        now = now or time.monotonic()
        return any(a <= now < b for a, b, _ in self.play)

    def overlap(self, spans, reaction=0.0):
        """Seconds of Aiden's voice while the user speaks, from `reaction` s after the start."""
        return sum(max(0, min(b, q) - max(a + reaction, p)) for a, b in spans for p, q, _ in self.play)

    def text(self, since, old=()):
        rows = {}
        for d in self.events:
            if d['t'] > since and d['type'] in ('partial', 'reply') and d.get('response_id') not in old:
                rows[d.get('response_id')] = d.get('text', '')
        return [v for v in rows.values() if v]

    def ids(self):
        return {r for _a, _b, r in self.play} | {d.get('response_id') for d in self.events if d['type'] in ('partial', 'reply')}

    def heard(self, since):
        return ' | '.join(d['text'] for d in self.events if d['t'] > since and d['type'] == 'user')

    def gap(self, old=()):
        """The longest silence inside an answer."""
        p = [x for x in self.play if x[2] not in old]
        return max([b[0] - a[1] for a, b in zip(p, p[1:]) if a[2] == b[2]] or [0])

    def leaks(self):
        """Text or sound of an answer after it was cancelled."""
        gone, bad, last = set(), [], None
        for d in self.events:
            r = d.get('response_id')
            if d['type'] in ('partial', 'reply', 'stream_audio'):
                if r in gone:
                    bad.append(f'{d["type"]} of the cancelled answer {r}')
                last = r
            elif d['type'] == 'cancel' and last is not None:
                gone.add(last)
        new = sorted(set(bad) - self.told)
        self.told |= set(new)
        return new

    def reaction(self, began):
        """Seconds from the user's first sound to the server's cancel."""
        return next((d['t'] - began for d in self.events if d['type'] == 'cancel' and d['t'] > began), None)

    async def finished(self, timeout=40):
        """Until the current answer has been written and played, plus a second of silence."""
        last = lambda: max([d['t'] for d in self.events if d['type'] in ('partial', 'stream_audio', 'tool')] or [0])
        await self.until(lambda: not self.audible() and time.monotonic() - max(
            last(), self.play[-1][1] if self.play else 0) > 2.0, timeout)


async def start_answer(c, clips, least_s=1.0, left_s=0.8):
    """Ask about trains and wait until Aiden has been audible for a second and has more to say.

    With less than `left_s` of sound left, it would fall silent by itself and prove nothing."""
    for _ in range(2):
        t, n = time.monotonic(), len(c.play)
        await c.say(clips['trains'])
        ready = lambda: (c.play[n:] and time.monotonic() > c.play[n][0] + least_s
                         and c.play[-1][1] - time.monotonic() > left_s)
        over = lambda: any(d['type'] == 'generation_done' and d['t'] > t for d in c.events) and not c.audible()
        await c.until(lambda: ready() or over(), 25)
        bad = [p for x in c.text(t) for p in AC.problems(x, TRAINS[1], complete=False)]
        if bad and not bad == ['off topic']:     # the first words need not name the subject
            return f'the answer to be interrupted was wrong: {c.text(t)}: {"; ".join(bad)}'
        if ready():
            return None
    return f'Aiden never spoke long enough about trains ({c.text(t)}), so nothing could be interrupted'


async def silent_after(c, began, ended, old, wait_s=6.0):
    """After "stop": quiet soon, and nothing new at all."""
    await asyncio.sleep(max(0, ended + wait_s - time.monotonic()))
    bad = ['the command did not stop anything'] if c.reaction(began) is None else []
    last = max([b for _a, b, _r in c.play] or [0])
    if last > began + STOP_S:
        bad.append(f'still audible {last - began:.1f} s after the command began')
    new = c.text(began, old)
    if new or c.ids() - old:
        bad.append(f'answered the command: {new}')
    return bad


async def answer(c, ended, question, spans, old, reaction=0.0):
    """Exactly one answer, to this question, not before the user has finished."""
    _, topic, numbers = question
    bad = []
    first = lambda: next((a for a, _b, r in c.play if r not in old), None)
    await c.until(lambda: first() is not None, 20)
    await c.finished()
    texts = c.text(spans[0][0], old)
    delay = None if first() is None else first() - ended
    if delay is None:
        return ['no answer'], delay, texts
    if delay < 0:
        bad.append(f'began {-delay:.1f} s before the question was complete')
    elif delay > LATE_S:
        bad.append(f'the answer came {delay:.1f} s after the question')
    if len(texts) != 1:
        bad.append(f'{len(texts)} replies instead of one')
    bad += AC.problems(' '.join(texts), topic, numbers)
    if re.search(r"\b(apologi[sz]e|sorry|i can't stop|i'll stop|stop myself)\b", ' '.join(texts), re.I):
        bad.append('talks about the command')
    over = c.overlap(spans[:1], reaction) + c.overlap(spans[1:])
    if over > 0.1:
        bad.append(f'talked over the user for {over:.1f} s')
    return bad, delay, texts


async def scenarios(c, clips, only=None):
    def report(name, bad, detail, delay=None, began=None, old=()):
        react = None if began is None else c.reaction(began)
        bad = bad + c.leaks()
        gap = c.gap(old) if delay is not None else 0
        if gap > GAP_S:
            detail += f', silence of {gap:.2f} s inside the answer'
        status = 'FAIL' if bad else 'WARN' if delay is not None and (delay > SLOW_S or gap > GAP_S) else 'PASS'
        results.append({'name': name, 'status': status, 'problems': bad, 'detail': detail,
                        'first_audio_s': None if delay is None else round(delay, 2), 'longest_gap_s': round(gap, 2),
                        'reaction_s': None if react is None else round(react, 2)})
        print(f'[{status}] {name}: {"; ".join(bad) + " | " if bad else ""}{detail}', flush=True)

    def quiet_after(t):
        return max([b for _a, b, _r in c.play] or [0]) - t

    async def command(name):
        bad = await start_answer(c, clips)
        if bad:
            return report(f'"{clips[name]["text"]}"', [bad], '')
        old = c.ids()
        began, ended = await c.say(clips[name])
        bad = await silent_after(c, began, ended, old)
        report(f'"{clips[name]["text"]}"', bad,
               f'heard as "{c.heard(began)}", silent {max(0, quiet_after(began)):.2f} s after the command began', began=began)

    async def question(name, clip_names, pauses, wanted, interrupt, reaction=SWITCH_S):
        bad = await start_answer(c, clips) if interrupt else ''
        if bad:
            return report(name, [bad], '')
        old, spans = c.ids(), []
        for k, pause in zip(clip_names, [*pauses, 0]):
            spans.append(await c.say(clips[k]))
            await asyncio.sleep(pause)
        stopped = [b for a, b, r in c.play if r in old]
        bad, delay, texts = await answer(c, spans[-1][1], wanted, spans, old, reaction if interrupt else 0)
        late = [b for a, b, r in c.play if r in old]
        if interrupt and (not late or max(late) > spans[0][0] + reaction or len(late) > len(stopped)):
            bad.append(f'the old answer went on for {max(late or [0]) - spans[0][0]:.1f} s')
        report(name, bad, f'heard as "{c.heard(spans[0][0])}", answer {texts}, first audio '
               f'{"never" if delay is None else f"{delay:.2f} s"} after the question', delay,
               spans[0][0] if interrupt else None, old)

    async def after_stop():
        bad = await start_answer(c, clips)
        if bad:
            return report('Stop, then a question', [bad], '')
        await c.say(clips['stop'])
        await asyncio.sleep(2.5)
        await question('Stop, then a question', ['rain'], [], RAIN, False)

    async def ignored(name, clip, at_end=False):
        bad = await start_answer(c, clips)
        if bad:
            return report(name, [bad], '')
        old = c.ids()
        if at_end:                               # the transcript comes when Aiden has just finished
            n = len(c.events)
            await c.until(lambda: any(d['type'] == 'generation_done' for d in c.events[n - 3:]), 30)
            await asyncio.sleep(max(0, c.play[-1][1] - 0.6 - time.monotonic()))
        began, ended = await c.say(clip)
        await asyncio.sleep(3.0)
        await c.finished()
        new = c.text(began, old)
        whole = next((d['text'] for d in reversed(c.events) if d['type'] == 'reply'), '')
        bad = ['Aiden stopped'] if c.reaction(began) is not None else []
        bad += [f'answered it: {new}'] if new else AC.problems(whole, TRAINS[1])
        report(name, bad, f'heard as "{c.heard(began)}", the answer went on: {whole!r}')

    plan = [(f'"{k}"', lambda k=k: command(k)) for k in STOPS if k in clips] + [
        ('"How do trains stop?"', lambda: question('"How do trains stop?"', ['trains_stop'], [], BRAKES, False)),
        ('Stop and a question', lambda: question('"Actually, stop!" + rain question', ['actually_stop', 'rain'], [0.6], RAIN, True)),
        ('New question', lambda: question('Interrupted with a new question', ['france'], [], FRANCE, True)),
        ('Stop, then a question', after_stop),
        ('Pause inside a question', lambda: question('Pause inside a question', ['part1', 'part2'], [0.8], RAIN, False)),
        ('Yeah', lambda: ignored('"Yeah, okay." is no interruption', clips['yeah'])),
        ('Yeah at the end', lambda: ignored('"Yeah, okay." as Aiden finishes', clips['yeah'], True)),
        ('Noise', lambda: ignored('A noise is no interruption', {'samples': noise()}))]
    plan = [(k, run) for k, run in plan if only is None or k in only]
    for name, run in plan:
        if c.ws.closed:
            report(name, ['the server closed the connection'], '')
            break
        try:
            await run()
        except Exception as e:                   # a mistake here says nothing about Aiden
            traceback.print_exc()
            report(name, [f'the test itself failed: {type(e).__name__}: {e}'], '')
        c.events.append({'type': 'scenario_end', 'text': name, 't': time.monotonic()})
        await c.ws.send_json({'type': 'stop'})
        await asyncio.sleep(1.5)


async def main(cfg):
    headers = {'Origin': cfg['origin']}
    if cfg.get('access_code_file'):
        code = Path(cfg['access_code_file']).read_text().strip()
        headers['Cookie'] = '__Host-aiden_access=' + hmac.new(code.encode(), b'aiden-demo-cookie-v1', 'sha256').hexdigest()
    async with aiohttp.ClientSession() as session:
        ws = await session.ws_connect(cfg['url'], headers=headers, heartbeat=20, max_msg_size=0)
        c = Client(ws)
        tasks = [asyncio.ensure_future(c.receive()), asyncio.ensure_future(c.microphone())]
        await asyncio.sleep(1.0)
        c.events.append({'type': 'clock', 't': time.monotonic()})
        await scenarios(c, cfg['clips'], cfg.get('only'))
        c.on = False
        await ws.close()
        for t in tasks:
            t.cancel()
    if cfg.get('raw') and c.events:
        t0 = c.events[0]['t']
        Path(cfg['raw']).write_text(json.dumps([{**d, 't': round(d['t'] - t0, 3)} for d in c.events], indent=0))


if __name__ == '__main__':
    if sys.argv[1] == '--record':
        sys.exit(record(*sys.argv[2:]))
    asyncio.run(main(json.loads(sys.argv[1])))
    print('RESULTS ' + json.dumps(results), flush=True)
    sys.exit(any(r['status'] == 'FAIL' for r in results))
