"""FairLock: a re-entrant lock that serves waiting threads in arrival order.
Gaps: long work in small pieces, in the free time between two ticks.

Why FairLock exists: `threading.RLock` gives no ordering guarantee. The 80 ms ticker releases
the GPU lock and, when it is running late, asks for it again immediately, so it usually
wins every time and Stop, reset, tool routing and speech generation can wait for seconds
(measured on a RunPod RTX 5090: speech jobs waited 9-21 s). With a queue, a waiting
thread gets the lock after at most the one holder in front of it.
"""
from __future__ import annotations

import threading
import time
from collections import deque


class FairLock:
    def __init__(self):
        self._mutex = threading.Lock()
        self._waiters: deque[threading.Event] = deque()
        self._owner = None
        self._depth = 0

    def acquire(self):
        me = threading.get_ident()
        with self._mutex:
            if self._owner == me:
                self._depth += 1
                return True
            if self._owner is None and not self._waiters:
                self._owner, self._depth = me, 1
                return True
            turn = threading.Event()
            self._waiters.append(turn)
        turn.wait()                      # release() hands ownership over directly
        with self._mutex:
            self._owner, self._depth = me, 1
        return True

    def release(self):
        with self._mutex:
            if self._owner != threading.get_ident():
                raise RuntimeError('FairLock released by a thread that does not own it')
            self._depth -= 1
            if self._depth:
                return
            if self._waiters:
                # Keep the lock marked as taken until the next thread wakes up, so a
                # thread that asks again right now cannot overtake it.
                self._owner = 'handover'
                self._waiters.popleft().set()
            else:
                self._owner = None

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *exc):
        self.release()
        return False


class Gaps:
    """Lets one thread use the GPU only between two ticks.

    A step takes 57 of its 80 ms (RTX 5090). One word of the base model takes longer than the
    remaining 23 ms, so running it in one go would delay the next step. Between two layers the
    thread therefore asks `between()`: if the next piece does not fit before the next tick, it
    gives the lock back and continues after that tick, in the middle of the word.
    """
    MARGIN_S = 0.002

    def __init__(self, lock, tick_s, sync=None, patience=4):
        self.lock, self.tick_s, self.sync, self.patience = lock, tick_s, sync, patience
        self.next_tick_at = 0.0              # set by the ticker after every step
        self.until = self.piece_at = self.slice_at = 0.0
        self.pieces = deque([0.004], maxlen=100)
        self.forced = 0                      # slices run without a gap, because there was none for long
        self.used_s = 0.0                    # time spent working, pauses excluded
        self.owner, self.stopped = None, lambda: False

    def _need(self):
        recent = sorted(self.pieces)
        return recent[int(0.95 * (len(recent) - 1))] + self.MARGIN_S

    def enter(self):
        """Wait for a gap and take the lock."""
        asked = time.monotonic()
        while True:
            now = time.monotonic()
            fits = now + self._need() <= self.next_tick_at
            force = now - asked > self.patience * self.tick_s or self.stopped()
            if fits or force:
                self.lock.acquire()
                now = time.monotonic()       # a tick may have run while we waited for the lock
                fits = now + self._need() <= self.next_tick_at
                if fits or force:
                    self.until = self.next_tick_at if fits else now + self.tick_s / 4
                    self.forced += not fits
                    self.owner, self.piece_at, self.slice_at = threading.get_ident(), now, now
                    return
                self.lock.release()
            time.sleep(0.001)

    def leave(self):
        self.used_s += time.monotonic() - self.slice_at
        self.owner = None
        self.lock.release()

    def between(self, pause=None, resume=None):
        """Call between two pieces. True if the lock was given back and taken again."""
        if self.owner != threading.get_ident():
            return False                     # the ticker runs the same layers
        if self.sync:
            self.sync()                      # started GPU work belongs to this piece
        now = time.monotonic()
        self.pieces.append(now - self.piece_at)
        self.piece_at = now
        if now + self._need() <= self.until:
            return False
        if pause:
            pause()
        self.leave()
        self.enter()
        if resume:
            resume()
        return True
