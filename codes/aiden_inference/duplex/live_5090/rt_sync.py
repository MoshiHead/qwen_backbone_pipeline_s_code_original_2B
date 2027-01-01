"""FairLock: a re-entrant lock that serves waiting threads in arrival order.

Why it exists: `threading.RLock` gives no ordering guarantee. The 80 ms ticker releases
the GPU lock and, when it is running late, asks for it again immediately, so it usually
wins every time and Stop, reset, tool routing and speech generation can wait for seconds
(measured on a RunPod RTX 5090: speech jobs waited 9-21 s). With a queue, a waiting
thread gets the lock after at most the one holder in front of it.
"""
from __future__ import annotations

import threading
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
