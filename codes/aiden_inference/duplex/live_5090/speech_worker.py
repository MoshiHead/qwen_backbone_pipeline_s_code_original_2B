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


def trim_silence(wav, keep_start_s=0.03, keep_end_s=0.06, floor=0.006, window_s=0.01):
    """Cut the silence Qwen3-TTS puts around each piece; pieces are played back to back."""
    x = np.asarray(wav, dtype=np.float32).reshape(-1)
    w = max(1, int(window_s * RATE))
    n = len(x) // w
    if n < 2:
        return x
    rms = np.sqrt((x[:n * w].reshape(n, w) ** 2).mean(axis=1))
    loud = np.flatnonzero(rms > max(floor, 0.02 * float(rms.max())))
    if not len(loud):
        return x[:0]
    a = max(0, int(loud[0] * w - keep_start_s * RATE))
    b = min(len(x), int((loud[-1] + 1) * w + keep_end_s * RATE))
    y = x[a:b].copy()
    f = min(len(y) // 2, int(0.005 * RATE))          # 5 ms fades: no clicks at the joins
    if f:
        y[:f] *= np.linspace(0, 1, f, dtype=np.float32)
        y[-f:] *= np.linspace(1, 0, f, dtype=np.float32)
    return y


class Qwen3Backend:
    """Speaks short pieces of text with the old repository's Qwen3-TTS engine."""
    kind = 'text'

    def __init__(self, is_cancelled):
        import tts_engine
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

    def start(self):
        pass

    def text(self, text, last):
        wavs, sr = self.engine.synthesize(text)
        if int(sr) != RATE:
            raise RuntimeError(f'Qwen3-TTS returned {sr} Hz, expected {RATE}')
        end = text.rstrip().endswith(SENTENCE_END)
        yield trim_silence(wavs[0], keep_end_s=0.20 if (end and not last) else 0.06)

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
