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

    `sync` waits until the GPU is idle. Doing that after every layer (`AIDEN_BASE_SYNC=layer`)
    made a word cost about 64 ms instead of about 35 ms on an RTX 5090: the CPU cannot prepare
    the next layer while it waits. With `mark` (`AIDEN_BASE_SYNC=events`) it only leaves a marker
    behind each layer, and waits when the GPU is more than DEPTH layers behind, or before it
    gives the lock back. A step therefore still finds the GPU free.
    """
    MARGIN_S = 0.002
    DEPTH = 2

    def __init__(self, lock, tick_s, sync=None, patience=4, mark=None, wake=False):
        self.lock, self.tick_s, self.sync, self.patience = lock, tick_s, sync, patience
        self.mark = mark                     # returns a marker with .synchronize(), e.g. a CUDA event
        self.marks = deque()
        self.opened = threading.Event() if wake else None     # set when a step has ended
        self.next_tick_at = 0.0              # set by the ticker after every step
        self.until = self.piece_at = self.slice_at = 0.0
        self.pieces = deque([0.004], maxlen=100)
        self.tails = deque([0.0], maxlen=100)    # waiting for the GPU before giving the lock back
        self.forced = 0                      # slices run without a gap, because there was none for long
        self.used_s = 0.0                    # time spent working, pauses excluded
        self.waited_s = 0.0                  # part of it: waiting for the GPU
        self.overrun_s = 0.0                 # how far the last slice ran into the next step
        self.owner, self.stopped = None, lambda: False

    def configure(self, sync=None, mark=None, wake=False):
        """Change the way of waiting; only while nobody uses the gaps."""
        self.sync, self.mark = sync, mark
        self.opened = threading.Event() if wake else None
        self.pieces = deque([0.004], maxlen=100)
        self.tails = deque([0.0], maxlen=100)
        self.marks.clear()
        self.forced, self.used_s, self.waited_s = 0, 0.0, 0.0

    def step_done(self, next_tick_at):
        """The ticker calls this after every step."""
        self.next_tick_at = next_tick_at
        if self.opened is not None:
            self.opened.set()

    @staticmethod
    def _p95(values):
        recent = sorted(values)
        return recent[int(0.95 * (len(recent) - 1))]

    def _need(self):
        return self._p95(self.pieces) + (self._p95(self.tails) if self.mark else 0.0) + self.MARGIN_S

    def enter(self):
        """Wait for a gap and take the lock."""
        asked = time.monotonic()
        while True:
            if self.opened is not None:
                self.opened.clear()          # before looking: a step that ends now is not missed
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
            if self.opened is None:
                time.sleep(0.001)            # asks again 1,000 times a second, also during the step
            else:
                self.opened.wait(max(0.001, asked + self.patience * self.tick_s - time.monotonic() + 0.001))

    def leave(self):
        now = time.monotonic()
        self.used_s += now - self.slice_at
        self.overrun_s = max(0.0, now - self.next_tick_at)
        self.marks.clear()
        self.owner = None
        self.lock.release()

    def _wait(self, wait):
        t0 = time.monotonic()
        wait()
        spent = time.monotonic() - t0
        self.waited_s += spent
        return spent

    def between(self, pause=None, resume=None):
        """Call between two pieces. True if the lock was given back and taken again."""
        if self.owner != threading.get_ident():
            return False                     # the ticker runs the same layers
        if self.mark:
            self.marks.append(self.mark())
            while len(self.marks) > self.DEPTH:
                self._wait(self.marks.popleft().synchronize)
        elif self.sync:
            self._wait(self.sync)            # started GPU work belongs to this piece
        now = time.monotonic()
        self.pieces.append(now - self.piece_at)
        self.piece_at = now
        if now + self._need() <= self.until:
            return False
        if self.marks:                       # the step must find the GPU free
            self.tails.append(self._wait(self.marks[-1].synchronize))
        if pause:
            pause()
        self.leave()
        self.enter()
        if resume:
            resume()
        return True
