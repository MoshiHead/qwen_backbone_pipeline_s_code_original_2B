"""Aiden thinker and worker transport for the live TTS demo."""
from __future__ import annotations

import argparse
import asyncio
from collections import deque
import base64
import json
import logging
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch
from aiohttp import web

ROOT = Path(os.environ.get('AIDEN_ROOT', '/workspace/chroma_duplex_demo'))
HERE_EARLY = Path(__file__).resolve().parent
for _p in (str(HERE_EARLY), str(HERE_EARLY.parents[1] / 'benchmark_tools'), str(ROOT / 'stage1'), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from eval_stage2_tf import load_all                       # noqa: E402
from stage1_data import PROSODY                          # noqa: E402
from stage2_data import CTRL_TOKENS                      # noqa: E402
from train_stage2 import embed                           # noqa: E402
from live_session import Demo, PublicSpeech           # noqa: E402
from native_stream import NativeDemo, StreamLane  # noqa: E402
import harness                                            # noqa: E402
from tavily_search import TavilySearch, WEB_SEARCH         # noqa: E402

HERE = Path(__file__).resolve().parent
DEFAULT_CKPT = str(ROOT / 'stage2/checkpoints/consolidated/stage2_final.pt')
DEFAULT_DUPLEX_CKPT = '/workspace/fd_work/duplex_thinker/s37_bargefeat/ckpt_step300.pt'
# Defaults per model. They used to be the 4B values only, so starting server.py without
# run_server.sh paired the 4B worker, tick and LoRA size with the 2B checkpoints.
PROFILES = {
    '2b': {'stream_worker': 'stream_worker_2b.py', 'stream_tick_s': 0.08, 'duplex_lora_r': 64,
           'duplex_ckpt': str(ROOT / 'checkpoints/thinker/s2b_duplex_80ms_duplexonly_v2_step500.pt'),
           'bridge_ckpt': str(ROOT / 'checkpoints/talker/cv2_bridge_2b_v1_bridge_best_pred.pt'),
           'worker_model': str(ROOT / 'models/qwen3.5-2b'),
           'worker_tok_table': str(ROOT / 'checkpoints/talker/qwen_tok_full_2048.pt'),
           'worker_prefix_npy': str(ROOT / 'data/prefix_ids.npy'),
           'duplex_python': sys.executable},
    '4b': {},                                  # the argparse defaults below
}
LOG = logging.getLogger('aiden')
# Spoken replies are 1-3 sentences; the cap is the doc's speech safety bound.
MAX_NEW = 200
# Sampling for non-thinking voice turns (Qwen3.5 card values). Tool rounds drop the
# presence penalty: parallel calls repeat the same tag tokens and a strong penalty
# can truncate the second call.
SAMPLE = dict(temp=0.7, top_p=0.8, top_k=20, min_p=0.0, presence=1.5)
SAMPLE_TOOL = dict(temp=0.7, top_p=0.8, top_k=20, min_p=0.0, presence=0.0)


def corpus_prompts():
    """Exact system prompt and tool schema the checkpoint was trained with.

    Using a hand-written prompt here is not cosmetic: refresh/consolidated tool
    behaviour was trained against this specific wording, and a shorter prompt made
    the model answer from memory instead of calling get_weather.
    """
    path = ROOT / 'stage2/examples/train.jsonl'
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            if r.get('system') and r.get('tools') and r['target'].get('tool_calls'):
                return r['system'], r['tools']
    raise RuntimeError('No tool-enabled training prompt found')


class Brain:
    def __init__(self, ckpt, system, tools, device='cuda'):
        # [A] is fixed for the whole session: the trained system prompt plus the
        # voice rules. Per-turn data goes into the newest user message's <ctx>
        # block instead, so the prefix stays byte-identical (prefix caching).
        self.system = system.rstrip() + '\n\n' + harness.VOICE_RULES
        self.tools = tools
        (self.tok, self.pid, self.ctrl_ids, self.model, self.vocab, self.proj,
         self.bias, self.ctrl_emb, self.ctrl_norm, self.ctrl_out, self.aux_head,
         self.ck) = load_all(ckpt)
        hidden = self.ck['bias'].shape[0]
        self.act_head = torch.nn.Linear(hidden, 2).cuda()
        self.act_norm = torch.nn.LayerNorm(hidden).cuda()
        if self.ck.get('act_head') is not None:
            self.act_head.load_state_dict(self.ck['act_head'])
            self.act_norm.load_state_dict(self.ck['act_norm'])
        self.act_head.eval()
        self.act_norm.eval()
        self.eos = self.tok.convert_tokens_to_ids('<|im_end|>')
        self.lock = threading.Lock()
        self.warm()

    def warm(self):
        """One short forward + decode step so the first real turn has no cold path."""
        t0 = time.time()
        with self.lock, torch.no_grad():
            ids = self.tok('hi', add_special_tokens=False)['input_ids']
            emb = self.model.get_input_embeddings()(
                torch.tensor([ids], device='cuda'))
            out = self.model(inputs_embeds=emb, use_cache=True, output_hidden_states=True)
            nxt = out.logits[:, -1].argmax(-1, keepdim=True)
            self.model(input_ids=nxt, past_key_values=out.past_key_values,
                       use_cache=True)
            torch.cuda.synchronize()
        self.warm_ms = round((time.time() - t0) * 1000, 1)

    # ---------------- prompt construction (doc layout: A static, B memory, C history, D ctx)
    def build(self, sess):
        """[A] system + tools, [B] memory, [C] append-only history, [D] newest user message.

        The tool list is rendered from `self.tools` for every request so [A] never
        changes; routing decides what to *call*, not what to *offer*. Per-turn data
        (clock, location, harness notes) lives only in the <ctx> block of [D].
        """
        msgs = [{'role': 'system', 'content': self.system}]
        msgs.extend(harness.memory_block(getattr(sess, 'memory', None)))
        msgs.extend(sess.history)
        parts, vectors = [], []
        for e in sess.events:
            text = e.get('text', '').replace('<', '‹').replace('>', '›')
            if e.get('vec'):
                text = PROSODY + text
                vectors.append(self._vector(e))
            parts.append(text)
        # [D]: the ctx is frozen per turn by the caller so stored turns keep their
        # bytes; the harness note varies only inside the turn it belongs to.
        ctx = getattr(sess, 'ctx', None) or harness.ctx_block(
            location=getattr(sess, 'location', None))
        note = getattr(sess, 'harness_note', None)
        if note:
            ctx = ctx.replace('</ctx>', f'note: {note}\n</ctx>')
        spoken = ' '.join(p for p in parts if p)
        msgs.append({'role': 'user', 'content': (ctx + '\n' + spoken).strip()})
        if sess.played:
            msgs.append({'role': 'assistant', 'content': sess.played})
        msgs.extend(sess.tools_ctx)
        text = self.tok.apply_chat_template(msgs, tools=self.tools or None, tokenize=False,
                                            add_generation_prompt=True,
                                            enable_thinking=False)
        ids = self.tok(text, add_special_tokens=False)['input_ids']
        pos = [i for i, x in enumerate(ids) if x == self.pid]
        vecs = np.stack(vectors) if vectors else np.zeros((0, 512), np.float32)
        if len(pos) != len(vecs):
            raise RuntimeError(f'prosody mismatch {len(pos)} != {len(vecs)}')
        return ids, pos, vecs

    def _vector(self, ev):
        v = ev.get('vec')
        if v is None:
            vec = np.zeros(512, np.float32)
        else:
            vec = np.frombuffer(base64.b64decode(v), dtype=np.float16).astype(np.float32)
        return vec

    # ---------------- generation
    @staticmethod
    def _sample(logits, prev, cfg):
        """Non-thinking voice sampling: temperature / top_p / top_k / min_p / presence."""
        z = logits.float()
        if cfg.get('presence') and prev:
            idx = torch.tensor(sorted(set(prev)), device=z.device)
            z = z.scatter_add(0, idx, torch.full_like(idx, -float(cfg['presence']), dtype=z.dtype))
        temp = cfg.get('temp', 0.0)
        if temp <= 0:
            return z.argmax().view(1, 1)
        z = z / temp
        k = int(cfg.get('top_k') or 0)
        if 0 < k < z.numel():
            v, _ = torch.topk(z, k)
            z = torch.where(z < v[-1], torch.full_like(z, -float('inf')), z)
        p = float(cfg.get('top_p') or 0.0)
        if 0 < p < 1:
            s, order = torch.sort(z, descending=True)
            cum = torch.softmax(s, -1).cumsum(-1)
            cut = int((cum > p).nonzero()[0]) + 1
            keep = order[:cut]
            mask = torch.full_like(z, -float('inf'))
            z = mask.scatter(0, keep, z[keep])
        mp = float(cfg.get('min_p') or 0.0)
        if mp > 0:
            q = torch.softmax(z, -1)
            z = torch.where(q < mp * q.max(), torch.full_like(z, -float('inf')), z)
        return torch.multinomial(torch.softmax(z, -1), 1).view(1, 1)

    def decide(self, sess, aux=None):
        """Floor decision at the current context (no text generated)."""
        with self.lock, torch.no_grad():
            ids, pos, vecs = self.build(sess)
            batch = {'input_ids': torch.tensor([ids], device='cuda'),
                     'pos': torch.tensor(pos, device='cuda', dtype=torch.long),
                     'vecs': torch.from_numpy(vecs).cuda(),
                     'ctrl_pos': None, 'ctrl_lab': None}
            emb = embed(self.model, self.proj, self.bias, self.ctrl_emb, batch, self.vocab)
            out = self.model(inputs_embeds=emb, use_cache=False,
                             output_hidden_states=True)
            hs = out.hidden_states[-1][0, -1].float()
            ctrl = int(self.ctrl_out(self.ctrl_norm(hs)).argmax(-1))
            act = int(self.act_head(self.act_norm(hs)).argmax(-1))
            return CTRL_TOKENS[ctrl], act

    def turn(self, sess, emit, cancelled):
        """Decode from a snapshot; release the GPU lock between decode steps."""
        if cancelled.is_set():
            return ''
        with self.lock, torch.no_grad():
            ids, pos, vecs = self.build(sess)
            t0 = time.time()
            batch = {'input_ids': torch.tensor([ids], device='cuda'),
                     'pos': torch.tensor(pos, device='cuda', dtype=torch.long),
                     'vecs': torch.from_numpy(vecs).cuda(),
                     'ctrl_pos': None, 'ctrl_lab': None}
            emb = embed(self.model, self.proj, self.bias, self.ctrl_emb, batch, self.vocab)
            out = self.model(inputs_embeds=emb, use_cache=True,
                             output_hidden_states=True)
            prefill_ms = (time.time() - t0) * 1000
            hs = out.hidden_states[-1][0, -1].float()
            ctrl = int(self.ctrl_out(self.ctrl_norm(hs)).argmax(-1))
            emit('ctrl', control=CTRL_TOKENS[ctrl], prefill_ms=round(prefill_ms, 1))
            # This entry point runs only after an accepted user endpoint or result.
            # Overlap decisions are evaluated independently by decide().
            ctrl = CTRL_TOKENS.index('<|respond|>')
            past = out.past_key_values
            t1 = time.time()
            o = self.model(inputs_embeds=self.ctrl_emb[ctrl].view(1, 1, -1).to(emb.dtype),
                           past_key_values=past, use_cache=True)
            ttft_ms = (time.time() - t1) * 1000
            past, logits = o.past_key_values, o.logits[:, -1]
        tokens, lat, speech = [], [], PublicSpeech()
        cfg = SAMPLE_TOOL if (sess.available_tools is None or sess.available_tools) else SAMPLE
        raw = ''
        for i in range(320):
            if cancelled.is_set() or (i >= MAX_NEW and not speech.in_tool(raw)):
                break
            with self.lock, torch.no_grad():
                if cancelled.is_set():
                    break
                nxt = self._sample(logits[0], tokens, cfg)
                if int(nxt) == self.eos:
                    break
                tokens.append(int(nxt))
                t2 = time.time()
                o = self.model(input_ids=nxt, past_key_values=past, use_cache=True)
                past, logits = o.past_key_values, o.logits[:, -1]
                lat.append((time.time() - t2) * 1000)
            raw = self.tok.decode(tokens, clean_up_tokenization_spaces=False)
            for clause in speech.feed(raw):
                emit('sentence', text=clause)
        if not cancelled.is_set():
            for clause in speech.feed(raw, final=True):
                emit('sentence', text=clause)
            emit('latency', ttft_ms=round(ttft_ms, 1),
                 decode_p50=round(float(np.median(lat)), 1) if lat else None,
                 tokens=len(tokens), prompt_tokens=len(ids))
        # The 4B card is shared with TTS and ASR; release the allocator's cached blocks
        # between turns so a long session cannot squeeze the voice lanes into an OOM.
        torch.cuda.empty_cache()
        return raw.strip()


    def summarize(self, messages):
        """Background memory job (doc 8.3): same model, thinking off, no tools, greedy."""
        text = self.tok.apply_chat_template(messages, tools=None, tokenize=False,
                                            add_generation_prompt=True,
                                            enable_thinking=False)
        ids = self.tok(text, add_special_tokens=False)['input_ids']
        out = []
        with self.lock, torch.no_grad():
            o = self.model(input_ids=torch.tensor([ids], device='cuda'), use_cache=True)
            past, logits = o.past_key_values, o.logits[:, -1]
            for _ in range(600):
                nxt = logits.argmax(-1, keepdim=True)
                if int(nxt) == self.eos:
                    break
                out.append(int(nxt))
                o = self.model(input_ids=nxt, past_key_values=past, use_cache=True)
                past, logits = o.past_key_values, o.logits[:, -1]
        return self.tok.decode(out, clean_up_tokenization_spaces=False).strip()


class DuplexLane:
    """Subprocess wrapper around duplex_worker.py: mic + TTS PCM -> per-tick floor/action.

    The worker is fire-and-forget for audio (it keeps its own tick buffer) and
    request/response only for `eval`, so a slow forward can never stall the audio path.
    """

    def __init__(self, python, script, ckpt, user_rate=16000, agent_rate=24000,
                 lora_layers=24, lora_r=128, lora_alpha=128,
                 no_type_shift=True, barge_gate=True):
        self.proc = None
        self.python, self.script, self.ckpt = python, script, ckpt
        self.user_rate, self.agent_rate = user_rate, agent_rate
        self.lora_layers, self.lora_r, self.lora_alpha = (
            int(lora_layers), int(lora_r), int(lora_alpha))
        self.no_type_shift = bool(no_type_shift)
        self.barge_gate = bool(barge_gate)
        self.state = {}
        self.dead = False
        self.next_id = 1
        self.pending = {}
        self.out = deque()
        self.ready = asyncio.Event()

    async def start(self):
        cmd = [self.python, '-u', self.script, '--ckpt', self.ckpt,
               '--lora-layers', str(self.lora_layers),
               '--lora-r', str(self.lora_r),
               '--lora-alpha', str(self.lora_alpha)]
        if self.no_type_shift:
            cmd.append('--no-type-shift')
        if not self.barge_gate:
            cmd.append('--no-barge-gate')
        self.proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=None, limit=64 * 1024 * 1024)
        self.reader = asyncio.create_task(self._reader())
        self.drainer = asyncio.create_task(self._drain())
        ready = asyncio.create_task(self.ready.wait())
        try:
            await asyncio.wait((ready, self.reader), timeout=300,
                               return_when=asyncio.FIRST_COMPLETED)
            if not self.ready.is_set():
                raise RuntimeError('duplex worker did not become ready')
        finally:
            ready.cancel()
        self._send({'op': 'rate', 'role': 'user', 'rate': self.user_rate})
        self._send({'op': 'rate', 'role': 'agent', 'rate': self.agent_rate})

    def _send(self, obj):
        if self.dead or not self.proc or not self.proc.stdin:
            return
        try:
            self.proc.stdin.write((json.dumps(obj) + chr(10)).encode())
        except Exception:
            pass

    def _queue(self, obj):
        """Never block the event loop on the worker's stdin.

        The worker reads nothing while it loads its model (~50 s), so a direct write
        of the mic stream fills the 64 KB pipe and stalls the whole server: the
        heartbeat then closes the socket mid-turn. Audio older than a second is
        useless anyway, so the queue is bounded and drops from the front.
        """
        if self.dead:
            return
        if len(self.out) >= 400:
            for _ in range(100):
                if self.out:
                    self.out.popleft()
        self.out.append(obj)

    async def _drain(self):
        while True:
            await asyncio.sleep(0.02)
            if not self.out or not self.proc or not self.proc.stdin:
                continue
            batch = [self.out.popleft() for _ in range(min(len(self.out), 40))]
            try:
                for obj in batch:
                    self.proc.stdin.write((json.dumps(obj) + chr(10)).encode())
                await self.proc.stdin.drain()
            except Exception:
                # The worker is gone (crash, OOM, idle kill): stop writing instead of
                # raising a broken-pipe error for every queued audio chunk.
                if self.proc.returncode is not None:
                    self.dead = True
                    self.out.clear()
                    print('[duplex] worker exited; lane disabled', flush=True)
                    return

    async def _reader(self):
        assert self.proc and self.proc.stdout
        while True:
            line = await self.proc.stdout.readline()
            if not line:
                self.dead = True
                if self.ready.is_set():
                    print('[duplex] worker stdout closed; lane disabled', flush=True)
                break
            try:
                msg = json.loads(line.decode('utf-8', 'replace'))
            except ValueError:
                continue
            if msg.get('op') == 'state':
                self.state = msg
                fut = self.pending.pop(msg.get('id'), None)
                if fut and not fut.done():
                    fut.set_result(msg)
            elif msg.get('op') == 'rate_ok':
                pass
            elif msg.get('op') == 'ready':
                self.state = msg
                self.ready.set()
            elif msg.get('op') == 'error':
                self.state = msg
            elif msg.get('op') == 'reset_ok':
                pass
        if not self.ready.is_set():
            print('[duplex] worker exited before ready', flush=True)

    def feed(self, role, pcm):
        if not pcm or self.dead or not self.ready.is_set():
            return                     # booting or dead: drop it, silence is fine
        self._queue({'op': 'audio', 'role': role,
                     'pcm': base64.b64encode(pcm).decode()})

    def words(self, words, span_ticks=0):
        """Spread the utterance's words back across the audio the user just spoke.

        The corpus commits each word ~0.6 s after it is spoken; dumping them all at the
        final tick is a timing shift the action head has never seen.
        """
        words = [w for w in (words or []) if w]
        if not words:
            return
        n = len(words)
        out = []
        for i, w in enumerate(words):
            if span_ticks > 0:
                back = max(1, int(round((n - i) / n * span_ticks)))
                out.append({'word': w, 'tick': -back})
            else:
                out.append({'word': w, 'tick': -1})
        self._send({'op': 'words', 'words': out})

    async def evaluate(self, timeout=1.5):
        if not self.proc or self.dead or not self.ready.is_set():
            return {}
        rid = self.next_id
        self.next_id += 1
        fut = asyncio.get_running_loop().create_future()
        self.pending[rid] = fut
        self._send({'op': 'eval', 'id': rid})
        try:
            return await asyncio.wait_for(fut, timeout)
        except asyncio.TimeoutError:
            self.pending.pop(rid, None)
            return self.state

    async def close(self):
        if self.proc:
            self._send({'op': 'bye'})
            try:
                await asyncio.wait_for(self.proc.wait(), 5)
            except asyncio.TimeoutError:
                self.proc.kill()


class Voice:
    """Subprocess wrapper around voice_worker.py (TTS + ASR)."""

    def __init__(self, python, script, lane, extra_args=None):
        self.proc = None
        self.python, self.script = python, script
        self.lane = lane
        self.extra_args = list(extra_args or [])
        self.pending = {}
        self.next_id = 1
        self.lock = asyncio.Lock()
        self.ready = asyncio.Event()

    async def start(self):
        # audio comes back base64-in-one-line (~200 KB per sentence), far above
        # asyncio's 64 KiB default stream limit
        self.proc = await asyncio.create_subprocess_exec(
            self.python, '-u', self.script, self.lane, *self.extra_args,
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=None, limit=64 * 1024 * 1024)
        self.reader = asyncio.create_task(self._reader())
        ready = asyncio.create_task(self.ready.wait())
        try:
            await asyncio.wait((ready, self.reader), timeout=180,
                               return_when=asyncio.FIRST_COMPLETED)
            if not self.ready.is_set() or self.reader.done():
                raise RuntimeError(f'{self.lane} worker did not become ready')
        finally:
            ready.cancel()

    async def _reader(self):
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
                self.ready.set()
                print('VOICE_READY', msg, flush=True)
                continue
            rid = msg.get('id')
            fut = self.pending.pop(rid, None)
            if fut and not fut.done():
                fut.set_result(msg)
        for fut in self.pending.values():
            if not fut.done():
                fut.set_exception(RuntimeError(f'{self.lane} worker exited'))

    async def close(self):
        if self.proc and self.proc.returncode is None:
            self.proc.terminate()
            try:
                await asyncio.wait_for(self.proc.wait(), 5)
            except asyncio.TimeoutError:
                self.proc.kill()
                await self.proc.wait()

    async def recycle(self):
        """Restart this lane after a CUDA fault left its context unusable."""
        try:
            await self.close()
        except Exception:
            LOG.warning('%s worker close failed', self.lane)
        self.ready.clear()
        self.pending.clear()
        try:
            await self.start()
            print('VOICE_RESTARTED', self.lane, flush=True)
        except Exception:
            LOG.exception('%s worker could not restart', self.lane)

    async def call(self, payload, timeout=120):
        async with self.lock:
            if not self.proc or self.reader.done():
                raise RuntimeError(f'{self.lane} worker is unavailable')
            rid = self.next_id
            self.next_id += 1
            payload = dict(payload, id=rid)
            fut = asyncio.get_running_loop().create_future()
            self.pending[rid] = fut
            assert self.proc and self.proc.stdin
            self.proc.stdin.write((json.dumps(payload) + '\n').encode())
            try:
                await self.proc.stdin.drain()
                result = await asyncio.wait_for(fut, timeout)
                if result.get('error'):
                    err = RuntimeError(result['error'])
                    # A CUDA OOM kills the worker's context; nothing it does afterwards
                    # is valid. Heal in the background so the next turn works.
                    text = str(err).lower()
                    if 'cuda' in text or 'out of memory' in text:
                        asyncio.create_task(self.recycle())
                    raise err
                return result
            finally:
                self.pending.pop(rid, None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default=DEFAULT_CKPT)
    ap.add_argument('--port', type=int, default=8998)
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--public-origin', help='Exact HTTPS origin of the RunPod proxy')
    ap.add_argument('--access-code-file', type=Path, help='Private file containing the demo access code')
    ap.add_argument('--tavily-key-file', type=Path, help='Private file containing the Tavily key')
    ap.add_argument('--avatar-origin', default='',
                    help='Local IMTalker avatar origin, e.g. ws://127.0.0.1:8999')
    ap.add_argument('--duplex-ckpt', default=DEFAULT_DUPLEX_CKPT,
                    help='full-corpus duplex checkpoint; enables the learned floor/action '
                         'lane (pass "" to disable)')
    ap.add_argument('--duplex-lora-layers', type=int, default=24)
    ap.add_argument('--duplex-lora-r', type=int, default=128)
    ap.add_argument('--duplex-lora-alpha', type=int, default=128)
    ap.add_argument('--duplex-type-shift', action='store_true',
                    help='enable additive type embeddings (legacy S2 checkpoints only)')
    ap.add_argument('--duplex-no-barge-gate', action='store_true',
                    help='disable the causal takeover gate on floor YIELD')
    ap.add_argument('--duplex-python',
                    default=str(ROOT / 'qwen_env/bin/python'),
                    help='interpreter for the duplex/native worker (needs Qwen3.5 + Mimi)')
    ap.add_argument('--engine', choices=('native', 'legacy'), default='native',
                    help='native: single streaming s37 thinker + CV2/CosyVoice talker; '
                         'legacy: stage2 Brain + Qwen-TTS + floor lane')
    ap.add_argument('--bridge-ckpt',
                    default='/workspace/fd_work/talker_v2/cv2_bridge_v3_full/bridge_best_pred.pt',
                    help='PrimeCV2BridgeV3 streaming-talker checkpoint (native engine)')
    ap.add_argument('--stream-hop', type=int, default=12,
                    help='CosyVoice2 token hop per streaming chunk (12 = 480 ms)')
    ap.add_argument('--stream-steps', type=int, default=4)
    ap.add_argument('--stream-ctx', type=int, default=50)
    ap.add_argument('--stream-tick-s', type=float, default=0.16)
    ap.add_argument('--worker-model',
                    default='/workspace/chroma_duplex_demo/models/qwen3.5-4b',
                    help='Qwen backbone loaded by the native stream worker')
    ap.add_argument('--worker-tok-table', default='',
                    help='token embedding table for the bridge (defaults by hidden size)')
    ap.add_argument('--stream-worker', default='stream_worker.py',
                    help='native worker script (stream_worker.py 4B 160ms, '
                         'stream_worker_2b.py for the 2B 80ms duplex-only profile)')
    ap.add_argument('--worker-prefix-npy', default='',
                    help='optional .npy prefix token ids for the 80 ms 2B worker')
    ap.add_argument('--voice-python', default=str(ROOT / 'codec_bench/env/bin/python'))
    ap.add_argument('--native-asr-backend', choices=('moonshine', 'faster-whisper'),
                    default='moonshine',
                    help='ASR lane backend for the native duplex engine')
    ap.add_argument('--native-asr-python', default='',
                    help='interpreter for the native ASR lane; defaults to the '
                         'Moonshine-capable duplex python or legacy voice python')
    ap.add_argument('--tool-delay', type=float, default=0.0,
                    help='simulated tool latency so HOLD is observable')
    ap.add_argument('--profile', choices=sorted(PROFILES), default=None,
                    help='default paths and sizes: 2b (native engine) or 4b (legacy engine)')
    first, _ = ap.parse_known_args()
    ap.set_defaults(**PROFILES[first.profile or ('2b' if first.engine == 'native' else '4b')])
    args = ap.parse_args()
    # The access code is optional. Without one the demo is open to anyone who can
    # reach the port, which is the intended mode behind a private proxy URL.
    if args.host not in ('127.0.0.1', '::1', 'localhost') and not args.public_origin:
        ap.error('A public bind requires an HTTPS proxy origin')
    if args.public_origin and not args.public_origin.startswith('https://'):
        ap.error('--public-origin must use HTTPS')
    access_code = args.access_code_file.read_text().strip() if args.access_code_file else None
    if args.access_code_file and len(access_code) < 20:
        ap.error('The demo access code must be at least 20 characters')

    tavily_key = (args.tavily_key_file.read_text().strip() if args.tavily_key_file
                  else os.environ.get('TAVILY_API_KEY', '').strip())
    if args.tavily_key_file and not tavily_key:
        ap.error('The configured Tavily key file is empty')
    DemoCls = NativeDemo if args.engine == 'native' else Demo
    app_state = DemoCls((HERE / 'page.html').read_text(encoding='utf-8'), args.ckpt, args.tool_delay,
                        public_origin=args.public_origin, access_code=access_code,
                        web_search=TavilySearch(tavily_key) if tavily_key else None,
                        avatar_origin=args.avatar_origin or None)

    app_state.duplex_ckpt = args.duplex_ckpt
    app_state.bridge_ckpt = args.bridge_ckpt
    app_state.worker_model = args.worker_model
    app_state.worker_tok_table = args.worker_tok_table

    async def workers(_app):
        if args.engine == 'native':
            # Full native setup: one s37 duplex thinker + streaming CV2/CosyVoice
            # talker in `stream_worker.py`; the ASR lane stays for user text/word
            # commits and the harness routes Tavily search. No stage2 Brain and
            # no Qwen-TTS lane are loaded.
            script = str(HERE / 'voice_worker.py')
            asr_python = args.native_asr_python or (
                args.duplex_python if args.native_asr_backend == 'moonshine'
                else args.voice_python)
            app_state.input = Voice(
                asr_python, script, 'input',
                extra_args=['--asr-backend', args.native_asr_backend, '--no-prosody'])
            try:
                await app_state.input.start()
                print('VOICE_READY input', flush=True)
                app_state.stream = StreamLane(
                    args.duplex_python, str(HERE / args.stream_worker),
                    args.duplex_ckpt, args.bridge_ckpt,
                    args.stream_hop, args.stream_steps, args.stream_ctx,
                    args.stream_tick_s,
                    extra_args=['--model', args.worker_model,
                                '--lora-layers', str(args.duplex_lora_layers),
                                '--lora-r', str(args.duplex_lora_r),
                                '--lora-alpha', str(args.duplex_lora_alpha),
                                *(['--tok-table', args.worker_tok_table]
                                  if args.worker_tok_table else []),
                                *(['--prefix-npy', args.worker_prefix_npy]
                                  if args.worker_prefix_npy else [])])
                await app_state.stream.start()
                print('NATIVE_DUPLEX_READY', flush=True)
                print('SERVER_READY', flush=True)
                yield
            finally:
                closes = [w.close() for w in (app_state.input, app_state.stream) if w]
                await asyncio.gather(*closes, return_exceptions=True)
            return

        script = str(HERE / 'voice_worker.py')
        app_state.input = Voice(args.voice_python, script, 'input')
        app_state.tts = Voice(args.voice_python, script, 'tts')
        try:
            system, tools = corpus_prompts()
            tools = [*tools, harness.RECALL_TOOL]
            if app_state.web_search:
                tools = [*tools, WEB_SEARCH]
            app_state.brain = await asyncio.to_thread(Brain, args.ckpt, system, tools)
            print('BRAIN_READY', {'warm_ms': app_state.brain.warm_ms}, flush=True)
            await app_state.input.start()
            await app_state.tts.start()
            if args.duplex_ckpt:
                # Not started here: 9.7 GB of VRAM should not sit idle. The lane boots on
                # the first browser connection and unloads after the conversation ends.
                app_state.duplex_factory = lambda: DuplexLane(
                    args.duplex_python, str(HERE / 'duplex_worker.py'),
                    args.duplex_ckpt,
                    lora_layers=args.duplex_lora_layers,
                    lora_r=args.duplex_lora_r,
                    lora_alpha=args.duplex_lora_alpha,
                    no_type_shift=not args.duplex_type_shift,
                    barge_gate=not args.duplex_no_barge_gate)
                app_state.duplex_watch_task = asyncio.create_task(
                    app_state.duplex_watch())
                # Not booted here: 9.7 GB must not sit idle, and a load concurrent with
                # the brain's prefill blocks it (cudaMalloc). The watcher starts it in the
                # gap after the first reply.
                print('DUPLEX_DEFERRED (boots between turns)', flush=True)
            if app_state.avatar:
                await app_state.avatar.start()
                print('AVATAR_STREAM_STARTED', flush=True)
            print('SERVER_READY', flush=True)
            yield
        finally:
            closes = [app_state.input.close(), app_state.tts.close()]
            if app_state.duplex:
                closes.append(app_state.duplex.close())
            watch = getattr(app_state, 'duplex_watch_task', None)
            if watch:
                watch.cancel()
            await asyncio.gather(*closes)

    a = web.Application(client_max_size=16384)
    a.cleanup_ctx.append(workers)
    a.router.add_get('/', app_state.index)
    a.router.add_post('/access', app_state.access)
    a.router.add_get('/health', app_state.health)
    a.router.add_get('/ws', app_state.ws)
    web.run_app(a, host=args.host, port=args.port,
                print=lambda *x: print(*x, flush=True))


if __name__ == '__main__':
    main()
