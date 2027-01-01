"""Replay recorded audio through the live ASR subprocess and transcript tracker.

Example (on the pod, from this directory):
    /workspace/chroma_duplex_demo/qwen_env/bin/python replay_asr_stream.py \
        --wav /path/clip.flac --backend moonshine --speed 1.0 --no-prosody

The harness drives the exact `voice_worker.py input` JSONL protocol in real time
(or scaled time) and applies the same stable-prefix tracker used by
`NativeConnection`, printing transport timing, commits, and final revisions.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from transcript_stream import TranscriptTracker, hypothesis_words  # noqa: E402


def pcm_wav_b64(mono: np.ndarray) -> str:
    pcm = np.clip(np.rint(mono * 32767.0), -32768, 32767).astype('<i2')
    buf = io.BytesIO()
    sf.write(buf, pcm, 16000, format='WAV', subtype='PCM_16')
    return base64.b64encode(buf.getvalue()).decode('ascii')


def norm_words(text: str) -> list[str]:
    return [w.strip('.,!?;:"\'()[]').lower() for w in str(text).split()
            if w.strip('.,!?;:"\'()[]')]


def edit_dist(a: list[str], b: list[str]) -> int:
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        nxt = [i]
        for j, y in enumerate(b, 1):
            nxt.append(min(row[j] + 1, nxt[j - 1] + 1, row[j - 1] + (x != y)))
        row = nxt
    return row[-1]


class Worker:
    def __init__(self, backend: str, no_prosody: bool):
        self.backend = backend
        self.no_prosody = no_prosody
        self.proc = None
        self.pending: dict[int, asyncio.Future] = {}
        self.next_id = 1
        self.ready = asyncio.Event()
        self.info = {}
        self.reader = None

    async def start(self, timeout=120):
        cmd = [sys.executable, '-B', '-u', str(HERE / 'voice_worker.py'), 'input',
               '--asr-backend', self.backend]
        if self.no_prosody:
            cmd.append('--no-prosody')
        self.proc = await asyncio.create_subprocess_exec(
            *cmd, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=None, limit=64 * 1024 * 1024)
        self.reader = asyncio.create_task(self._read())
        await asyncio.wait_for(self.ready.wait(), timeout)
        return self.info

    async def _read(self):
        assert self.proc and self.proc.stdout
        while True:
            line = await self.proc.stdout.readline()
            if not line:
                break
            try:
                msg = json.loads(line.decode('utf-8', 'replace'))
            except ValueError:
                continue
            if msg.get('ready'):
                self.info = msg
                self.ready.set()
                continue
            rid = msg.get('id')
            fut = self.pending.pop(rid, None) if rid is not None else None
            if fut is not None and not fut.done():
                fut.set_result(msg)
        for fut in self.pending.values():
            if not fut.done():
                fut.set_exception(RuntimeError('ASR worker exited'))

    async def call(self, payload: dict, timeout=30) -> dict:
        assert self.proc and self.proc.stdin
        rid = self.next_id
        self.next_id += 1
        fut = asyncio.get_running_loop().create_future()
        self.pending[rid] = fut
        self.proc.stdin.write((json.dumps(dict(payload, id=rid)) + '\n').encode())
        await self.proc.stdin.drain()
        try:
            return await asyncio.wait_for(fut, timeout)
        finally:
            self.pending.pop(rid, None)

    async def close(self):
        if not self.proc:
            return
        try:
            if self.proc.stdin:
                self.proc.stdin.write(b'{"op":"bye"}\n')
                await self.proc.stdin.drain()
        except Exception:
            pass
        try:
            await asyncio.wait_for(self.proc.wait(), 5)
        except Exception:
            self.proc.kill()
            await self.proc.wait()
        if self.reader:
            self.reader.cancel()


async def replay(args):
    x, sr = sf.read(args.wav, dtype='float32', always_2d=True)
    mono = x.mean(axis=1) if x.shape[1] > 1 else x[:, 0]
    if sr != 16000:
        mono = resample_poly(mono, 16000, sr).astype(np.float32)
    mono = np.ascontiguousarray(mono[:int(args.max_seconds * 16000)], dtype=np.float32)

    worker = Worker(args.backend, args.no_prosody)
    load_t = time.monotonic()
    info = await worker.start()
    ready_s = time.monotonic() - load_t
    tracker = TranscriptTracker(holdback=args.holdback)
    events = []
    partials = []

    async def get_partial(pos, elapsed, pending_partial):
        text_wav = pcm_wav_b64(mono[:pos])
        t_send = time.monotonic()
        res = await worker.call({'op': 'partial', 'wav_b64': text_wav})
        wall_ms = round((time.monotonic() - t_send) * 1000, 1)
        text = str(res.get('text') or '').strip()
        words = hypothesis_words(res, text)
        if not words and not text:
            return None
        upd = tracker.partial(words, text=text)
        partials.append({'audio_s': round(pos / 16000, 2),
                         'wall_s': round(elapsed, 2),
                         'worker_ms': res.get('ms'), 'wall_ms': wall_ms,
                         'text': upd['visible_text'], 'delta': upd['delta']})
        if upd['visible_text'] or upd['delta']:
            events.append({'t': round(elapsed, 2), 'kind': 'partial',
                           'visible': upd['visible_text'], 'delta': upd['delta'],
                           'wall_ms': wall_ms})
        return upd

    t0 = asyncio.get_running_loop().time()
    next_partial = args.partial_every
    pending_partial = None
    pos = 0
    final_res = None
    while True:
        elapsed = asyncio.get_running_loop().time() - t0
        target = min(len(mono), int(elapsed * 16000 * args.speed))
        if target > pos:
            pos = target
        if (pending_partial is None and pos >= int(args.min_partial_seconds * 16000)
                and elapsed >= next_partial):
            pending_partial = asyncio.create_task(get_partial(pos, elapsed, pending_partial))
            next_partial = elapsed + args.partial_every
        if pending_partial is not None and pending_partial.done():
            try:
                await pending_partial
            except Exception as exc:
                events.append({'t': round(elapsed, 2), 'kind': 'partial_error',
                               'error': repr(exc)})
            pending_partial = None
        if pos >= len(mono) and pending_partial is None:
            final_res = await worker.call({'op': 'asr', 'wav_b64': pcm_wav_b64(mono)})
            break
        await asyncio.sleep(0.015)

    final_text = str(final_res.get('text') or '').strip()
    final_words = hypothesis_words(final_res, final_text)
    committed_before = list(tracker.committed)
    final_upd = tracker.final(final_words, text=final_text)
    final_elapsed = asyncio.get_running_loop().time() - t0
    events.append({'t': round(final_elapsed, 2), 'kind': 'final',
                   'visible': final_upd['visible_text'],
                   'delta': final_upd['delta'], 'revision': final_upd['revision'],
                   'committed_before': committed_before})
    out = {
        'wav': str(args.wav), 'audio_s': round(len(mono) / 16000, 3),
        'backend': args.backend, 'worker_load_s': round(ready_s, 2),
        'worker_info': info, 'partials': partials,
        'partial_calls': len(partials), 'events': events,
        'final_text': final_text, 'final_revision': final_upd['revision'],
        'committed_words': final_upd['committed'],
        'final_worker_ms': final_res.get('ms'),
    }
    if args.ref:
        ref = norm_words(args.ref)
        hyp = norm_words(final_text)
        err = edit_dist(ref, hyp)
        out['ref'] = args.ref
        out['wer'] = round(err / max(1, len(ref)), 4)
        out['wer_errors'] = err
        out['ref_words'] = len(ref)
    await worker.close()
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=2), encoding='utf-8')
    print(json.dumps(out, ensure_ascii=False), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--wav', required=True)
    ap.add_argument('--backend', choices=('moonshine', 'faster-whisper'), default='moonshine')
    ap.add_argument('--no-prosody', action='store_true')
    ap.add_argument('--speed', type=float, default=1.0)
    ap.add_argument('--partial-every', type=float, default=0.38)
    ap.add_argument('--min-partial-seconds', type=float, default=0.25)
    ap.add_argument('--max-seconds', type=float, default=30.0)
    ap.add_argument('--holdback', type=int, default=1)
    ap.add_argument('--ref', default='')
    ap.add_argument('--out', default='')
    args = ap.parse_args()
    asyncio.run(replay(args))


if __name__ == '__main__':
    main()
