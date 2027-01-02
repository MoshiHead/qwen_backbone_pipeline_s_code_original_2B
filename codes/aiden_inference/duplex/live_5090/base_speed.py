"""How fast the base model writes, and what it waits for. Measured on the GPU, without the server.

    python base_speed.py '{"ckpt":..,"bridge":..,"model":..,"tok_table":..,"prefix":..}'

One process, one model, the same answers; only the way of waiting for the GPU changes
(see rt_sync.Gaps):
  layer    waits after every layer, asks for its turn every ms (AIDEN_BASE_SYNC=layer, AIDEN_BASE_WAKE=poll)
  events   waits only when the GPU falls behind, and is woken by the end of a step (the default)
  none     never waits between layers: the best that fewer waits can give. Alone only.
Part 1, alone: the time of one word with no thinker beside it. Part 2, live: with the real
80 ms steps. Both with a silent and with a busy voice. Prints `SPEED {json}`. About 2 minutes.
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time

import torch

QUESTION = 'Explain how rain forms, step by step, and why some clouds never rain.'
SPOKEN = 'Passenger trains carry people between cities, and freight trains move heavy goods.'
MODES = {'layer': ('layer', 'poll'), 'events': ('events', 'signal')}


def median(values):
    return sorted(values)[len(values) // 2] if values else None


class VoiceLoad:
    """Keeps the voice process busy, like a long answer does. The audio is thrown away."""
    def __init__(self, rt):
        self.rt, self.on, self.ms, self.s, self.pieces = rt, False, 0.0, 0.0, 0
        self.original, rt.speech.on_event = rt.speech.on_event, self._event

    def _event(self, msg):
        if msg.get('rid') != 'load':
            return self.original(msg)
        if msg.get('op') == 'audio':
            self.ms, self.s, self.pieces = self.ms + float(msg['ms']), self.s + float(msg['dur']), self.pieces + 1
            if self.on:
                self._send()

    def _send(self):
        self.rt.speech.send({'op': 'text', 'gen': self.rt.synth_gen, 'rid': 'load', 'tick': 0, 'text': SPOKEN, 'last': False})

    def start(self):
        self.on, self.ms, self.s, self.pieces = True, 0.0, 0.0, 0
        self.rt.speech.send({'op': 'start', 'gen': self.rt.synth_gen, 'rid': 'load'})
        self._send()
        self._send()                                 # one is always waiting
        time.sleep(0.5)

    def stop(self):
        self.on = False
        self.rt._cancel_synth()
        time.sleep(0.3)
        return round(self.ms / 1000 / self.s, 2) if self.s else None


def configure(rt, mode):
    sync, wake = MODES[mode]
    rt.gaps.configure(**rt.gap_settings(sync, wake))
    rt.base_sync, rt.base_wake = sync, wake
    for d in (rt.writer.ms, rt.writer.wait_ms, rt.writer.every):
        d.clear()


def alone(rt, mode, tokens=40):
    """ms per word without steps in between: (total, of it waiting for the GPU, the words)."""
    w = rt.writer
    w.reset()
    if mode == 'none':
        w.gaps = None
    else:
        configure(rt, mode)
        w.gaps = rt.gaps
        rt.gaps.next_tick_at = time.monotonic() + 3600
    for d in (w.ms, w.wait_ms):
        d.clear()
    w.question(QUESTION)
    while w.has_work() and len(w.ms) < tokens:
        if w.gaps:
            w.gaps.enter()
        try:
            w.step()
        finally:
            if w.gaps:
                w.gaps.leave()
    words = list(w.draft.tokens) if w.draft else []
    out = {'token_ms': round(median(list(w.ms)[3:]), 1), 'wait_ms': round(median(list(w.wait_ms)[3:]), 1)}
    w.reset()
    w.gaps = rt.gaps
    return out, words[:tokens]


def live(rt, mode, tokens=45, timeout=30):
    """Words per second between the real steps, and how the steps fare."""
    w = rt.writer
    w.reset()
    time.sleep(0.2)
    configure(rt, mode)
    if rt.trace is not None:
        rt.trace.rows.clear()
        rt.trace.causes.clear()
        rt.trace.last.clear()
    rt.answering.clear()
    t0, words, first = time.monotonic(), [], None
    w.question(QUESTION)
    while len(words) < tokens and time.monotonic() - t0 < timeout and w.busy():
        token = w.next_token()
        if token is None:
            time.sleep(0.004)
            continue
        first = first or time.monotonic() - t0
        words.append(token)
    state, speed = rt._writer_state(), rt._answer_speed()
    w.reset()
    trace = speed.get('trace') or {}
    return {'tokens_per_s': state['tokens_per_s'], 'token_ms': state['token_ms'], 'wait_ms': state['wait_ms'],
            'first_token_s': None if first is None else round(first, 2), 'tokens': len(words), 'forced': state['forced'],
            'step': speed['step'], 'done': speed['done'], 'over_80ms': speed['over_80ms'], 'steps': speed['steps'],
            'late': trace.get('late'), 'parts': {k: trace[k] for k in ('base', 'base_and_voice') if k in trace}}, words


def gpu_time_of_a_word(rt):
    """What the GPU itself needs for one word, and how many pieces of work it gets.

    The difference to `token_ms` is time in which the GPU waits for the CPU."""
    from torch.profiler import ProfilerActivity, profile
    w = rt.writer
    w.reset()
    w.gaps = None
    w.question(QUESTION)
    while w.has_work() and len(w.draft.tokens) < 4:
        w.step()
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        for _ in range(5):
            w.step()
    kernels = [e for e in p.events() if str(getattr(e, 'device_type', '')).endswith('CUDA')]
    w.reset()
    w.gaps = rt.gaps
    if not kernels:
        return None
    return {'gpu_ms': round(sum(e.device_time for e in kernels) / 1000 / 5, 1), 'kernels': round(len(kernels) / 5)}


def measure(rt):
    out = {'alone': {}, 'live': {}, 'same_words': True}
    load, reference = VoiceLoad(rt), None
    for state in ('voice idle', 'voice busy'):
        if state == 'voice busy':
            load.start()
        for mode in ('none', 'layer', 'events', 'none', 'layer', 'events'):      # twice, against drift
            r, words = alone(rt, mode)
            out['alone'].setdefault(state, {}).setdefault(mode, []).append(r)
            reference = reference or words
            out['same_words'] &= words == reference
        if state == 'voice busy':
            out['voice_rtf_alone'] = load.stop()
    try:
        out['gpu'] = gpu_time_of_a_word(rt)
    except Exception as e:                           # the profiler is not available everywhere
        out['gpu'] = {'error': repr(e)[:200]}
    threading.Thread(target=rt.run_ticker, daemon=True).start()
    threading.Thread(target=rt.run_writer, daemon=True).start()
    time.sleep(3.0)                                  # the first steps are always late
    for state in ('voice idle', 'voice busy'):
        for mode in ('layer', 'events', 'events', 'layer'):
            if state == 'voice busy':
                load.start()
            r, words = live(rt, mode)
            if state == 'voice busy':
                r['voice_rtf'] = load.stop()
            out['live'].setdefault(state, {}).setdefault(mode, []).append(r)
            out['same_words'] &= words == reference[:len(words)] or words[:len(reference)] == reference
    return out


def main():
    cfg = json.loads(sys.argv[1])
    os.environ['AIDEN_ANSWER_BACKEND'] = 'base'
    import stream_worker_2b as W
    W.StreamRuntime.emit = lambda self, obj: None
    rt = W.StreamRuntime(ckpt=cfg['ckpt'], bridge_ckpt=cfg['bridge'], model_path=cfg['model'],
                         tok_table_path=cfg['tok_table'], prefix_npy=cfg['prefix'],
                         speech_backend='qwen3tts', speech_python=os.environ['AIDEN_SPEECH_PYTHON'])
    sys.stdout = rt._real_stdout
    out = measure(rt)
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        out['gpu_name'], out['gpu_used_gb'] = torch.cuda.get_device_name(0), round((total - free) / 2 ** 30, 2)
    print('SPEED ' + json.dumps(out), flush=True)
    rt.stop_flag.set()
    rt.speech.close()
    sys.stdout.flush()
    os._exit(0)                                      # skip slow CUDA/thread teardown


if __name__ == '__main__':
    main()
