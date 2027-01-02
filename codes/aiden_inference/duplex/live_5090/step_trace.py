"""Where the time of the 80 ms steps goes, and why a step was late.

`add()` gets the times of every step. For a step that ends more than 80 ms after it was due it
names the part that took longest compared with its usual time. Costs a few microseconds per
step; nothing is measured on the GPU itself and nothing waits for it. AIDEN_STEP_TRACE=0 turns
it off.
"""
from __future__ import annotations

import gc
import json
import sys
import time
from collections import Counter, deque

PARTS = ('start', 'encoder', 'launch', 'gpu_wait', 'rest')
CAUSES = {
    'start': 'the step began late',
    'base': 'the base model was still using the GPU',
    'encoder': 'audio encoder',
    'launch': 'starting the thinker\'s GPU work (CPU)',
    'gpu_wait': 'waiting for the GPU to finish the thinker',
    'rest': 'rest of the step',
    'gc': 'Python cleaned up memory',
    'follow': 'catching up after an earlier late step',
}


class StepTrace:
    def __init__(self, tick_s, lines=200):
        self.tick_s, self.lines = tick_s, lines
        self.rows = deque(maxlen=1500)       # (voice busy, base busy, ms of each part)
        self.causes, self.last, self.late_before = Counter(), deque(maxlen=12), False
        self._gc_from, self.gc_s, self.gc_max_s = None, 0.0, 0.0
        gc.callbacks.append(self._on_gc)

    def close(self):
        if self._on_gc in gc.callbacks:
            gc.callbacks.remove(self._on_gc)

    def _on_gc(self, phase, _info):
        now = time.perf_counter()
        if phase == 'start':
            self._gc_from = now
        elif self._gc_from is not None:
            took, self._gc_from = now - self._gc_from, None
            self.gc_s, self.gc_max_s = self.gc_s + took, max(self.gc_max_s, took)

    def add(self, tick, due, began, ended, parts, voice=False, base=False, overrun=0.0):
        """Times in seconds. `parts`: encoder, launch, gpu_wait, cpu. `overrun`: how long the base
        model kept the GPU after this step was due."""
        ms = {'start': (began - due) * 1000, **{k: parts.get(k, 0.0) * 1000 for k in PARTS[1:4]}}
        ms['rest'] = (ended - began) * 1000 - ms['encoder'] - ms['launch'] - ms['gpu_wait']
        cleaned, self.gc_s = self.gc_s * 1000, 0.0
        if ended - due > self.tick_s:
            recent = [self.rows[i][2] for i in range(-min(200, len(self.rows)), 0)]
            usual = {k: self._median([r[k] for r in recent]) for k in PARTS}
            extra = {k: ms[k] - usual[k] for k in PARTS}
            cause = max(extra, key=extra.get)
            if cause == 'start' and self.late_before:
                cause = 'follow'
            elif cleaned > extra[cause] / 2:
                cause = 'gc'
            elif cause == 'start' and overrun * 1000 > extra['start'] / 2:
                cause = 'base'
            self.causes[cause] += 1
            row = {'tick': tick, 'at': round(time.time(), 2), 'done_ms': round((ended - due) * 1000, 1),
                   'cause': CAUSES[cause], 'voice_busy': bool(voice), 'base_busy': bool(base),
                   **{k: round(v, 1) for k, v in ms.items()},
                   'cpu': round(parts.get('cpu', 0.0) * 1000, 1), 'gc': round(cleaned, 1)}
            if cause != 'follow':
                self.last.append(row)
            if self.lines > 0:
                self.lines -= 1
                print('[stream] late step', json.dumps(row), file=sys.stderr, flush=True)
            self.late_before = True
        else:
            self.late_before = False
        self.rows.append((bool(voice), bool(base), ms))

    @staticmethod
    def _median(values):
        return sorted(values)[len(values) // 2] if values else 0.0

    def summary(self):
        """Median ms of each part, separately for the steps with and without voice work."""
        rows = list(self.rows)
        out = {'late': {CAUSES[k]: n for k, n in self.causes.most_common()}, 'examples': list(self.last),
               'gc_max_ms': round(self.gc_max_s * 1000, 1)}     # longest clean-up since the start
        for name, voice, base in (('quiet', False, False), ('base', False, True),
                                  ('voice', True, False), ('base_and_voice', True, True)):
            some = [r[2] for r in rows if r[0] == voice and r[1] == base]
            if some:
                out[name] = {'steps': len(some), **{k: round(self._median([m[k] for m in some]), 1) for k in PARTS}}
        return out
