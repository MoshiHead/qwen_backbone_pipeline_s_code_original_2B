"""How the base model waits for the GPU (rt_sync.Gaps) and the record of late steps. No model."""
import io
import threading
import time
import unittest
from contextlib import redirect_stderr
from unittest import mock

import rt_sync
from rt_sync import FairLock, Gaps
from step_trace import CAUSES, StepTrace


def busy(ms):
    end = time.perf_counter() + ms / 1000
    while time.perf_counter() < end:
        pass


class FakeGPU:
    """A queue like CUDA's: launching returns at once, the work is done later, in order."""
    def __init__(self):
        self.free_at, self.syncs = 0.0, 0

    def launch(self, ms):
        self.free_at = max(self.free_at, time.perf_counter()) + ms / 1000

    def left(self):
        return max(0.0, self.free_at - time.perf_counter())

    def sync(self):
        self.syncs += 1
        busy(self.left() * 1000)

    def mark(self):
        at = self.free_at

        class Event:
            def synchronize(_s):
                self.syncs += 1
                busy(max(0.0, at - time.perf_counter()) * 1000)
        return Event()


class WaitingTest(unittest.TestCase):
    def setUp(self):
        self.clock = mock.patch.object(rt_sync.time, 'monotonic', time.perf_counter)   # Windows: 16 ms steps
        self.clock.start()
        self.addCleanup(self.clock.stop)

    def one_word(self, events, cpu_ms, gpu_ms, layers=24):
        """ms for one word without any step in between, and how often it waited."""
        gpu = FakeGPU()
        gaps = Gaps(FairLock(), 0.08, gpu.sync, mark=gpu.mark if events else None)
        gaps.next_tick_at = time.perf_counter() + 60
        gaps.enter()
        t0 = time.perf_counter()
        deepest = 0.0
        for _ in range(layers):
            busy(cpu_ms)
            gpu.launch(gpu_ms)
            gaps.between()
            deepest = max(deepest, gpu.left())
        gpu.sync()                                   # reading the word
        took = (time.perf_counter() - t0) * 1000
        gaps.leave()
        return took, gpu.syncs, deepest * 1000

    def test_the_cpu_prepares_the_next_layer_while_the_gpu_works(self):
        old, _, _ = self.one_word(False, cpu_ms=1.2, gpu_ms=1.0)
        new, _, _ = self.one_word(True, cpu_ms=1.2, gpu_ms=1.0)
        self.assertGreater(old, 24 * 2.1)            # one after the other
        self.assertLess(new, 24 * 1.2 * 1.3)         # side by side

    def test_a_slow_gpu_does_not_collect_a_long_queue(self):
        """Reading the prompt is GPU-bound: the queue must not grow beyond DEPTH layers."""
        _, _, deepest = self.one_word(True, cpu_ms=0.2, gpu_ms=3.0)
        self.assertLessEqual(deepest, 3.0 * Gaps.DEPTH + 0.5)

    def with_steps(self, events, wake, cpu_ms, gpu_ms, seconds=2.4, step_ms=55, layers=24):
        gpu, lock, stop = FakeGPU(), FairLock(), threading.Event()
        gaps = Gaps(lock, 0.08, gpu.sync, mark=gpu.mark if events else None, wake=wake)
        gaps.stopped = stop.is_set
        words, left, late = [0], [], []

        def writer():
            while not stop.is_set():
                gaps.enter()
                for _ in range(layers):
                    busy(cpu_ms)
                    gpu.launch(gpu_ms)
                    gaps.between()
                gpu.sync()
                words[0] += 1
                gaps.leave()
        t = threading.Thread(target=writer)
        t.start()
        due = time.perf_counter()
        for _ in range(int(seconds / 0.08)):
            time.sleep(max(0.0, due - time.perf_counter()))
            with lock:
                left.append(gpu.left() * 1000)       # what this step has to wait for
                time.sleep(step_ms / 1000)
            late.append((time.perf_counter() - due) * 1000)
            due += 0.08
            gaps.step_done(due)
        stop.set()
        gaps.step_done(due)
        t.join(5)
        self.assertFalse(t.is_alive())
        self.assertFalse(gaps.marks)                 # nothing of the last word is left behind
        return words[0], left, sorted(late), gaps

    def test_every_step_finds_the_gpu_free(self):
        for cpu_ms, gpu_ms in ((1.2, 0.8), (0.2, 2.0)):      # limited by the CPU, by the GPU
            _, left, late, _ = self.with_steps(True, True, cpu_ms, gpu_ms)
            self.assertLess(max(left[1:]), 0.5, (cpu_ms, gpu_ms))
            self.assertLess(late[int(len(late) * 0.9)], 80, (cpu_ms, gpu_ms))

    def test_more_words_in_the_same_gaps(self):
        old = self.with_steps(False, False, 1.2, 1.0)[0]
        new = self.with_steps(True, True, 1.2, 1.0)[0]
        self.assertGreater(new, old * 1.25)

    def test_a_step_that_ends_while_looking_is_not_missed(self):
        gaps = Gaps(FairLock(), 0.08, wake=True, patience=40)
        real, calls = gaps._need, []

        def need():
            calls.append(1)
            if len(calls) == 1:                      # it has looked, and the step ends right now
                threading.Thread(target=lambda: gaps.step_done(time.perf_counter() + 1)).run()
                return 99.0                          # "does not fit", from before
            return real()
        gaps._need = need
        t0 = time.perf_counter()
        gaps.enter()
        self.assertLess(time.perf_counter() - t0, 0.2)
        self.assertEqual(gaps.forced, 0)
        gaps.leave()

    def test_it_sleeps_during_a_step_instead_of_asking(self):
        """Every question costs the thinker's thread a little time."""
        asked = {}
        for wake in (False, True):
            gaps = Gaps(FairLock(), 0.08, wake=wake)
            n, real = [0], gaps._need
            gaps._need = lambda n=n, real=real: (n.__setitem__(0, n[0] + 1), real())[1]
            threading.Timer(0.06, lambda g=gaps: g.step_done(time.perf_counter() + 1)).start()
            gaps.enter()
            gaps.leave()
            asked[wake] = n[0]
        self.assertLessEqual(asked[True], 4)
        self.assertGreater(asked[False], 10)

    def test_without_a_ticker_it_still_moves(self):
        gaps = Gaps(FairLock(), 0.02, wake=True)     # next_tick_at is never set
        t0 = time.perf_counter()
        gaps.enter()
        self.assertLess(time.perf_counter() - t0, 0.5)
        self.assertEqual(gaps.forced, 1)
        gaps.leave()


class TraceTest(unittest.TestCase):
    def setUp(self):
        self.trace, self.at = StepTrace(0.08, lines=0), 0.0
        self.addCleanup(self.trace.close)
        for _ in range(50):
            self.step()

    def step(self, start=0.0, encoder=11, launch=42, gpu_wait=1, rest=2, **kw):
        self.at += 0.08
        began = self.at + start / 1000
        ended = began + (encoder + launch + gpu_wait + rest) / 1000
        self.trace.gc_s = kw.pop('gc', 0) / 1000
        self.trace.add(1, self.at, began, ended, {'encoder': encoder / 1000, 'launch': launch / 1000,
                                                  'gpu_wait': gpu_wait / 1000, 'cpu': 0.05}, **kw)

    def test_names_the_cause(self):
        for kw, cause in (({'launch': 90}, 'launch'), ({'gpu_wait': 60}, 'gpu_wait'), ({'encoder': 50}, 'encoder'),
                          ({'rest': 50}, 'rest'), ({'start': 40}, 'start'), ({'launch': 90, 'gc': 45}, 'gc'),
                          ({'start': 40, 'overrun': 0.038}, 'base')):
            self.trace.causes.clear()
            self.step(**kw)
            self.assertEqual(dict(self.trace.causes), {cause: 1}, kw)
            self.step()
        self.assertEqual(len(self.trace.summary()['examples']), 7)

    def test_one_slow_step_is_told_from_the_ones_behind_it(self):
        self.step(launch=200)
        for late in (150, 125, 100, 75, 50, 25):
            self.step(start=late)
        out = self.trace.summary()['late']
        self.assertEqual(out[CAUSES['launch']], 1)
        self.assertEqual(out[CAUSES['follow']], 6)

    def test_on_time_is_not_late_and_work_is_separated(self):
        self.step(voice=True, base=True, launch=50)
        out = self.trace.summary()
        self.assertEqual(out['late'], {})
        self.assertEqual(out['quiet']['launch'], 42)
        self.assertEqual(out['base_and_voice'], {'steps': 1, 'start': 0.0, 'encoder': 11, 'launch': 50, 'gpu_wait': 1, 'rest': 2.0})

    def test_the_longest_clean_up_is_recorded_even_if_no_step_was_late(self):
        import gc
        trace = StepTrace(0.08, lines=0)
        try:
            gc.collect()
            self.assertGreater(trace.summary()['gc_max_ms'], 0)
        finally:
            trace.close()

    def test_objects_that_exist_at_the_start_are_left_out_of_the_clean_up(self):
        """What AIDEN_GC_FREEZE=1 does at start-up, with half a million objects."""
        import gc
        loaded = [[i] for i in range(500_000)]
        took = []
        try:
            for freeze in (False, True):
                if freeze:
                    gc.freeze()
                best = min(self._clean_up(gc) for _ in range(3))
                took.append(best)
        finally:
            gc.unfreeze()
        self.assertEqual(len(loaded), 500_000)
        self.assertLess(took[1], took[0] / 5, took)

    @staticmethod
    def _clean_up(gc):
        t0 = time.perf_counter()
        gc.collect()
        return time.perf_counter() - t0

    def test_log_lines_are_limited(self):
        self.trace.lines, out = 3, io.StringIO()
        with redirect_stderr(out):
            for _ in range(10):
                self.step(launch=120)
        self.assertEqual(out.getvalue().count('late step'), 3)


if __name__ == '__main__':
    unittest.main()
