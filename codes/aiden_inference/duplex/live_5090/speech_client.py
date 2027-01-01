"""The thinker's side of speech_worker.py: process handling and text chunking."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path


class SpeechClient:
    """Starts the speech process and forwards its events to `on_event` (reader thread)."""

    def __init__(self, backend, python, on_event, max_restarts=3):
        self.backend, self.python, self.on_event = backend, python, on_event
        self.max_restarts, self.restarts = max_restarts, 0
        self.ready = threading.Event()
        self.info, self.proc, self.closing = {}, None, False
        self.lock = threading.Lock()
        self._spawn()

    def _spawn(self):
        self.ready.clear()
        env = os.environ.copy()
        gpu = env.get('AIDEN_SPEECH_GPU', '').strip()
        if gpu:                                       # optional second GPU for the voice
            env['CUDA_VISIBLE_DEVICES'] = gpu
        script = str(Path(__file__).resolve().parent / 'speech_worker.py')
        proc = subprocess.Popen(
            [self.python, '-u', script, '--backend', self.backend], env=env, text=True,
            encoding='utf-8', stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=1)
        self.proc = proc
        threading.Thread(target=self._read, args=(proc,), daemon=True).start()

    def _read(self, proc):
        for line in proc.stdout:
            try:
                msg = json.loads(line)
            except ValueError:
                print('[speech] non-JSON output:', line[:160], file=sys.stderr, flush=True)
                continue
            if msg.get('op') == 'ready':
                self.info = msg
                self.ready.set()
                print('[speech] READY', json.dumps(msg), file=sys.stderr, flush=True)
            else:
                self.on_event(msg)
        if self.closing:
            return
        was_ready = self.ready.is_set()
        self.ready.clear()
        print(f'[speech] process ended (exit {proc.poll()})', file=sys.stderr, flush=True)
        self.on_event({'op': 'dead'})
        if was_ready and self.restarts < self.max_restarts:
            self.restarts += 1
            print(f'[speech] restart {self.restarts}/{self.max_restarts}', file=sys.stderr, flush=True)
            self._spawn()

    def wait_ready(self, timeout):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if self.ready.wait(0.2):
                return self.info
            if self.proc.poll() is not None:
                break
        raise RuntimeError(f'the speech process ({self.backend}) did not start; see the log above')

    def send(self, msg):
        """False when the process is not available; the caller then fails the response."""
        if not self.ready.is_set():
            return False
        try:
            with self.lock:
                self.proc.stdin.write(json.dumps(msg, ensure_ascii=False) + '\n')
                self.proc.stdin.flush()
            return True
        except (OSError, ValueError):
            return False

    def close(self):
        self.closing = True
        try:
            self.send({'op': 'bye'})
            self.proc.stdin.close()
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()


SENTENCE = re.compile(r'[.!?]["\')\]]*(?=\s|$)')
CLAUSE = re.compile(r'[,;:\u2014]["\')\]]*(?=\s|$)')
# A piece ending on one of these sounds cut off, so it waits for the next word.
WEAK_END = frozenset('a an the of to in on at for from with and or but so as by is are was were '
                     'be my your his her its our their this that i you we they it than if per into about'.split())


class TextChunker:
    """Decides when the thinker's growing text is worth speaking.

    The thinker writes at speaking speed, so waiting for whole sentences would add seconds
    of delay. The first piece goes out after a few words; later pieces wait for a natural
    break as long as enough audio is still queued to cover the wait.
    """

    def __init__(self, first_words=3, min_words=4, max_words=14, low_water_s=1.0,
                 idle_ticks=6, word_s=0.32):
        self.first_words, self.min_words, self.max_words = first_words, min_words, max_words
        self.low_water_s, self.idle_ticks, self.word_s = low_water_s, idle_ticks, word_s
        self.reset()

    def reset(self):
        self.text, self.sent, self.idle, self.pieces = '', 0, 0, 0

    def update(self, full_text, waiting=False):
        """Call once per tick with the whole reply so far. `waiting`: the writer is being
        held back, so a tick without new text is not a pause in the sentence."""
        if full_text != self.text:
            self.text, self.idle = full_text, 0
        elif not waiting:
            self.idle += 1

    def _cut(self, buffered_s, final):
        rest = self.text[self.sent:]
        if not rest.strip():
            return 0
        if final or self.idle >= self.idle_ticks:
            return len(rest)
        # A period may still grow into "3.5": trust it once something follows it.
        ends = [m.end() for m in SENTENCE.finditer(rest) if m.end() < len(rest)]
        if ends:
            return ends[-1]
        space = rest.rstrip().rfind(' ')
        # The last word may still grow, but its parts are at most 3 ticks apart in training.
        done = rest if self.idle >= 3 else rest[:space] if space > 0 else ''
        words = done.split()
        if not words:
            return 0
        need = self.first_words if self.pieces == 0 else self.min_words
        for c in CLAUSE.finditer(done):
            if len(done[:c.end()].split()) >= min(need, 3):
                return c.end()
        starving = self.pieces == 0 or buffered_s < self.low_water_s
        if len(words) >= self.max_words or (starving and len(words) >= need):
            keep = len(words)
            while keep > 2 and words[keep - 1].lower().strip('"\'') in WEAK_END:
                keep -= 1
            if keep < min(need, 3) and len(words) < self.max_words:
                return 0
            pos = 0
            for w in words[:keep]:
                pos = done.index(w, pos) + len(w)
            return pos
        return 0

    def take(self, buffered_s=0.0, final=False):
        """The next piece to speak, or None. `buffered_s`: audio not yet heard."""
        n = self._cut(buffered_s, final)
        if not n:
            return None
        piece = self.text[self.sent:self.sent + n].strip()
        self.sent += n
        if not re.search(r'\w', piece):
            return None
        self.pieces += 1
        return piece

    def estimate_s(self, piece):
        return max(0.4, len(piece.split()) * self.word_s)
