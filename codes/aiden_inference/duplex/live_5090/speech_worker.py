"""Aiden's voice in its own process: text or speech tokens in, 24 kHz audio out.

The thinker must finish one step every 80 ms. When speech was generated in the same
process it shared one lock (and Python's GIL) with the thinker, so either the thinker
missed its deadline or the voice never got a turn. Here the operating system and the GPU
schedule the two independently.

Backends (--backend, or AIDEN_SPEECH_BACKEND in the parent):
  qwen3tts    text pieces  -> Qwen3-TTS CustomVoice "Aiden" (the old repository's voice)
  cosyvoice2  bridge tokens -> CosyVoice2 flow + HiFT (this repository's original voice)

JSON lines on stdin:
  {"op":"start","gen":G,"rid":R}
  {"op":"text","gen":G,"rid":R,"tick":T,"text":"...","last":false}     qwen3tts
  {"op":"tokens","gen":G,"rid":R,"tick":T,"toks":[...]}                cosyvoice2
  {"op":"finish","gen":G,"rid":R,"tick":T}
  {"op":"cancel","gen":G}      every job of an older generation is abandoned
  {"op":"bye"}
JSON lines on stdout:
  {"op":"ready", ...}
  {"op":"audio","gen":G,"rid":R,"tick":T,"b64":"<int16 24 kHz>","ms":..,"dur":..,"n":..}
      With AIDEN_SPEECH_STREAM=1 (qwen3tts) a piece comes in parts as it is made: "part" counts
      them, "ms" is the time since the piece was begun. The last part has "end":true, the
      length of the whole piece ("total") and how exact the early parts were ("diff").
  {"op":"done","gen":G,"rid":R}
  {"op":"error","gen":G,"rid":R,"message":"..."}
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import queue
import sys
import threading
import time
import traceback

import numpy as np

RATE = 24000
SENTENCE_END = ('.', '!', '?')


def loud_part(x, floor=0.006, window_s=0.01):
    """(first, last) sample of `x` that is not silence, or None."""
    w = max(1, int(window_s * RATE))
    n = len(x) // w
    rms = np.sqrt((x[:n * w].reshape(n, w) ** 2).mean(axis=1))
    loud = np.flatnonzero(rms > max(floor, 0.02 * float(rms.max()))) if n else ()
    return (int(loud[0] * w), int((loud[-1] + 1) * w)) if len(loud) else None


def trim_silence(wav, keep_start_s=0.03, keep_end_s=0.06):
    """Cut the silence Qwen3-TTS puts around each piece; pieces are played back to back."""
    x = np.asarray(wav, dtype=np.float32).reshape(-1)
    if len(x) < 2 * int(0.01 * RATE):
        return x
    loud = loud_part(x)
    if loud is None:
        return x[:0]
    a = max(0, int(loud[0] - keep_start_s * RATE))
    b = min(len(x), int(loud[1] + keep_end_s * RATE))
    y = x[a:b].copy()
    f = min(len(y) // 2, int(0.005 * RATE))          # 5 ms fades: no clicks at the joins
    if f:
        y[:f] *= np.linspace(0, 1, f, dtype=np.float32)
        y[-f:] *= np.linspace(1, 0, f, dtype=np.float32)
    return y


class PieceStream:
    """Hands out a piece while it is being made.

    `more(wav)` takes the audio so far, from its beginning, and returns what can be played now.
    `finish(wav)` takes the whole piece and returns the rest. All parts together are what
    `trim_silence` makes of the whole piece, so nothing is missing, doubled or cut short.
    """
    FADE = int(0.005 * RATE)

    def __init__(self, keep_end_s=0.06, keep_start_s=0.03):
        self.keep_end_s, self.keep_start_s = keep_end_s, keep_start_s
        self.start, self.sent = None, 0          # samples of the untrimmed audio
        self.raw = np.zeros(0, np.float32)       # exactly what was sent, without the fade
        self.diff = 0.0

    def _span(self, x):
        """(begin, end) of what can be sent. Longer silence waits: it may be the end."""
        loud = loud_part(x)
        if loud is None:
            return self.sent, self.sent
        begin = self.sent if self.start is not None else max(0, int(loud[0] - self.keep_start_s * RATE))
        end = min(len(x), int(loud[1] + self.keep_end_s * RATE)) - self.FADE
        return begin, max(begin, end)

    def ready(self, x):
        """Seconds that could be sent now."""
        begin, end = self._span(x)
        return (end - begin) / RATE

    def more(self, x):
        begin, self.sent = self._span(x)
        y = x[begin:self.sent].copy()
        self.raw = np.concatenate([self.raw, y])
        if self.start is None:
            self.start = begin
            y[:self.FADE] *= np.linspace(0, 1, self.FADE, dtype=np.float32)
        return y

    def finish(self, x):
        if self.start is None:
            return trim_silence(x, self.keep_start_s, self.keep_end_s)
        whole = x[self.start:self.sent]
        self.diff = float(np.abs(whole - self.raw).max()) if len(whole) == len(self.raw) else 2.0
        loud = loud_part(x) or (0, 0)
        b = min(len(x), max(int(loud[1] + self.keep_end_s * RATE), self.sent + self.FADE))
        y = x[self.sent:b].copy()
        f = min(len(y), self.FADE)
        if f:
            y[-f:] *= np.linspace(1, 0, f, dtype=np.float32)
        return y


class Qwen3Backend:
    """Speaks short pieces of text with the old repository's Qwen3-TTS engine."""
    kind = 'text'

    def __init__(self, is_cancelled):
        import tts_engine
        self.is_cancelled = is_cancelled
        cands = tts_engine.candidates_from_env()
        if not cands:
            raise RuntimeError('AIDEN_TTS_MODEL is not set')
        self.engine = tts_engine.TTSEngine(
            cands, speaker=os.environ.get('AIDEN_TTS_SPEAKER', 'Aiden'),
            use_instruct=os.environ.get('AIDEN_TTS_INSTRUCT', '1') != '0',
            fast_mode=os.environ.get('AIDEN_TTS_FAST', 'graph'),
            is_cancelled=is_cancelled,
            log=lambda m: print('[speech]', m, file=sys.stderr, flush=True))
        rep = self.engine.load()
        self.Cancelled = self.engine.Cancelled
        self.info = {k: rep.get(k) for k in ('tts_model', 'tts_fast', 'fallback_used',
                                             'rejected', 'instruct', 'speaker', 'load_s')}
        self.stream = os.environ.get('AIDEN_SPEECH_STREAM', '0') == '1'
        self.stream_note = 'on' if self.stream else 'off (AIDEN_SPEECH_STREAM)'
        if self.stream:
            self._check_stream()
        self.info['stream'] = self.stream_note

    # A part must last until the next one is there. Twice the time that this needs is kept.
    FIRST_S, STEP, FRAME_S = 0.32, 4, 0.08
    # Between the early audio and the finished piece, 1 = full volume: at the start, and later.
    START_DIFF, MAX_DIFF = 0.005, 0.02

    def _check_stream(self):
        """Only audio that is the same as without streaming is good enough."""
        texts = ('Hello there, how are you today?', 'Trains are a wonderful way to travel.')
        for _attempt in range(2):
            exact = self.engine.exact
            try:
                worst = max(info['diff'] for text in texts for _rest, info in self._speak(text, 0.06))
            except Exception as exc:             # the voice still works without it
                self._stream_off(repr(exc)[:200])
            if not self.stream:
                return
            if worst <= self.START_DIFF:
                self.stream_note = f'on (diff {worst:.4f}{", float32" if exact else ""})'
                return
            if exact:
                break
            self._make_exact(worst)
        self._stream_off(f'early audio differs by {worst:.4f}')

    def _make_exact(self, diff):
        print(f'[speech] early audio differs by {diff:.4f}: the audio decoder now runs in float32', file=sys.stderr, flush=True)
        self.engine.make_exact()
        self.stream_note = 'on (float32)'

    def _stream_off(self, why):
        self.stream, self.stream_note = False, f'off: {why}'
        print('[speech] streaming is switched off:', why, file=sys.stderr, flush=True)

    def start(self):
        pass

    def text(self, text, last, send=None):
        """Yields the piece. With `send` its first parts go there while the rest is made."""
        end = text.rstrip().endswith(SENTENCE_END)
        keep_end_s = 0.20 if (end and not last) else 0.06
        if self.stream and send is not None:
            yield from self._speak(text, keep_end_s, send)
            return
        wavs, sr = self.engine.synthesize(text)
        if int(sr) != RATE:
            raise RuntimeError(f'Qwen3-TTS returned {sr} Hz, expected {RATE}')
        yield trim_silence(wavs[0], keep_end_s=keep_end_s)

    def _speak(self, text, keep_end_s, send=lambda wav: None):
        """Yields (rest of the piece, {'diff': ...}); `send` got everything before it."""
        piece = PieceStream(keep_end_s)
        due, begun, heard_from, sent_s = self.STEP + 1, None, None, 0.0

        def on_frame(frames):
            nonlocal due, begun, heard_from, sent_s
            now, n = time.perf_counter(), len(frames)
            if begun is None:
                begun = now
            if n < due or not self.stream or self.is_cancelled():
                return
            try:
                x = np.asarray(self.engine.decode(frames), dtype=np.float32).reshape(-1)
                ready = piece.ready(x)
            except Exception as exc:             # the piece itself is still fine
                self._stream_off(repr(exc)[:200])
                return
            frame_s = (now - begun) / (n - 1)
            decode_s = time.perf_counter() - now
            per_part = self.STEP * frame_s + decode_s
            if per_part > 0.9 * self.STEP * self.FRAME_S:
                due = n + self.STEP              # slower than speech: better whole than with holes
                return
            if heard_from is None:
                missing = max(self.FIRST_S, 2 * per_part) - ready
                if missing > 0:
                    due = n + max(1, int(np.ceil(missing / self.FRAME_S)))
                    return
                heard_from = time.perf_counter()
            if ready > 0:
                send(piece.more(x))
                sent_s += ready
            left = sent_s - (time.perf_counter() - heard_from)
            # With more in reserve the parts get longer: each costs one run of the decoder.
            due = n + min(12, max(self.STEP, int((left / 2 - decode_s) / frame_s)))

        wavs, sr = self.engine.synthesize(text, on_frame=on_frame)
        if int(sr) != RATE:
            raise RuntimeError(f'Qwen3-TTS returned {sr} Hz, expected {RATE}')
        rest = piece.finish(np.asarray(wavs[0], dtype=np.float32).reshape(-1))
        if piece.diff > self.MAX_DIFF:
            if self.engine.exact:
                self._stream_off(f'early audio differs by {piece.diff:.4f}')
            else:
                self._make_exact(piece.diff)
        yield rest, {'diff': round(piece.diff, 5)}

    def finish(self):
        return ()


class CosyVoice2Backend:
    """Turns bridge tokens into audio; identical synthesis to the original worker."""
    kind = 'tokens'

    class Cancelled(Exception):
        pass

    def __init__(self, is_cancelled):
        from cv2_streamer import CV2Streamer
        from talker_cv2_stream_audit_5090 import load_cosy2
        self.is_cancelled = is_cancelled
        t0 = time.time()
        parts = load_cosy2()
        self.streamer = CV2Streamer(
            *parts, hop_tok=int(os.environ.get('AIDEN_CV2_HOP', '12')),
            n_timesteps=int(os.environ.get('AIDEN_CV2_STEPS', '4')),
            ctx_toks=int(os.environ.get('AIDEN_CV2_CTX', '50')))
        self.info = {'tts_model': 'cosyvoice2', 'load_s': round(time.time() - t0, 2)}
        self.streamer.feed([0] * 20)                 # first call compiles kernels
        self.streamer.reset()

    def start(self):
        self.streamer.reset()

    def tokens(self, toks):
        for chunk in self.streamer.feed(toks):
            yield chunk

    def finish(self):
        return self.streamer.flush()


BACKENDS = {'qwen3tts': Qwen3Backend, 'cosyvoice2': CosyVoice2Backend}


class SpeechWorker:
    """Runs jobs in order; `cancel` is seen at once because stdin has its own thread."""

    def __init__(self, make_backend, emit):
        self.emit = emit
        self.gen = 0
        self.job_gen = 0
        self.jobs: queue.Queue = queue.Queue()
        self.failed = set()
        self.backend = make_backend(lambda: self.job_gen < self.gen)

    def put(self, msg):
        if msg.get('op') == 'cancel':
            self.gen = max(self.gen, int(msg.get('gen') or 0))
            return
        self.jobs.put(msg)

    def read(self, stream):
        for line in stream:
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except ValueError:
                continue
            if msg.get('op') == 'bye':
                break
            self.put(msg)
        self.gen = 1 << 60                           # abandon whatever is running
        self.jobs.put(None)

    def _send_parts(self, msg, t0):
        """One piece in parts; the last one says so."""
        part, total = 0, 0

        def send(wav, **more):
            nonlocal part, total
            if self.job_gen < self.gen or not len(wav):
                return
            pcm = np.clip(np.rint(wav * 32767.0), -32768, 32767).astype('<i2')
            part, total = part + 1, total + len(pcm)
            if more:
                more.update(end=True, total=round(total / RATE, 3))
            self.emit({'op': 'audio', 'gen': msg['gen'], 'rid': msg['rid'], 'tick': msg.get('tick'),
                       'b64': base64.b64encode(pcm.tobytes()).decode('ascii'),
                       'dur': round(len(pcm) / RATE, 3), 'n': msg.get('n'), 'part': part,
                       'ms': round((time.perf_counter() - t0) * 1000, 1), **more})
        for rest, info in self.backend.text(str(msg['text']), bool(msg.get('last')), send=send):
            send(rest, **info)

    def _send(self, msg, chunks, t0):
        for wav in chunks:
            wav = np.asarray(wav, dtype=np.float32).reshape(-1)
            if self.job_gen < self.gen:
                return
            if not len(wav):
                continue
            pcm = np.clip(np.rint(wav * 32767.0), -32768, 32767).astype('<i2')
            self.emit({'op': 'audio', 'gen': msg['gen'], 'rid': msg['rid'], 'tick': msg.get('tick'),
                       'b64': base64.b64encode(pcm.tobytes()).decode('ascii'),
                       'dur': round(len(pcm) / RATE, 3), 'n': msg.get('n'),
                       'ms': round((time.perf_counter() - t0) * 1000, 1)})
            t0 = time.perf_counter()

    def handle(self, msg):
        op, gen, rid = msg.get('op'), int(msg.get('gen') or 0), msg.get('rid')
        if gen < self.gen:
            return
        self.job_gen = gen
        if (gen, rid) in self.failed and op != 'start':
            return
        t0 = time.perf_counter()
        try:
            if op == 'start':
                self.backend.start()
            elif op == 'text' and getattr(self.backend, 'stream', False):
                self._send_parts(msg, t0)
            elif op == 'text':
                self._send(msg, self.backend.text(str(msg['text']), bool(msg.get('last'))), t0)
            elif op == 'tokens':
                self._send(msg, self.backend.tokens(msg['toks']), t0)
            elif op == 'finish':
                self._send(msg, self.backend.finish(), t0)
                if gen >= self.gen:
                    self.emit({'op': 'done', 'gen': gen, 'rid': rid})
        except self.backend.Cancelled:
            return
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            self.failed.add((gen, rid))
            self.emit({'op': 'error', 'gen': gen, 'rid': rid, 'message': repr(exc)[:240]})

    def run(self):
        while (msg := self.jobs.get()) is not None:
            self.handle(msg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--backend', choices=sorted(BACKENDS), required=True)
    args = ap.parse_args()
    real, sys.stdout = sys.stdout, sys.stderr        # libraries may print; stdout is JSON only
    lock = threading.Lock()

    def emit(obj):
        with lock:
            real.write(json.dumps(obj) + '\n')
            real.flush()

    t0 = time.time()
    worker = SpeechWorker(BACKENDS[args.backend], emit)
    emit({'op': 'ready', 'backend': args.backend, 'warm_s': round(time.time() - t0, 1),
          **worker.backend.info})
    threading.Thread(target=worker.read, args=(sys.stdin,), daemon=True).start()
    worker.run()


if __name__ == '__main__':
    main()
