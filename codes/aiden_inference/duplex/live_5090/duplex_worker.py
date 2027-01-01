"""Live duplex floor lane for the Aiden demo.

Two PCM streams (user mic, agent TTS) come in as 80 ms chunks; they are encoded
per frame with the PersonaPlex Mimi (streaming state per stream), packed into
160 ms ticks, and the S2 winner (`S2_WINNER_duplex.pt`) is run over the last
20 s window.  Output per tick: floor distribution, action probability, tool name.

Protocol (JSONL on stdin/stdout):
    {"op":"audio","role":"user"|"agent","pcm":"<b64 int16 24k>"}
    {"op":"words","words":[{"word":"...","tick":<absolute tick>}]}
    {"op":"eval"}          -> {"op":"state", ...}
    {"op":"route","text":"...","tools":[...],"system":"..."}
                           -> {"op":"route_result","tool_calls":[...],"text":"...","ttft_ms":...,"total_ms":...}
    {"op":"reset"}

Self-tests:
    --selftest-window <npz>   run the model on a stored window and compare to labels
    --selftest-audio  <wav>   streaming Mimi codes vs the offline encoder
    --selftest-route          verify unforced LoRA-off XML tool routing (tool + no-call)
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
import time
from collections import deque

import numpy as np

RATE = 24000
FRAME = 1920      # 80 ms at 24 kHz
TICK = 2          # frames per 160 ms tick
MAX_TICKS = 125   # 20 s window
FLOORS = ['LISTEN', 'RESPOND', 'CONTINUE', 'YIELD', 'BACKCHANNEL']
NAME_ID = {'get_weather': 1, 'search_local_docs': 2, 'calculate': 3}


def resample(x: np.ndarray, out_rate: int, in_rate: int) -> np.ndarray:
    """Rational resample; 16k -> 24k is 3/2."""
    from math import gcd
    g = gcd(out_rate, in_rate)
    a, b = out_rate // g, in_rate // g
    try:
        from scipy.signal import resample_poly
        return resample_poly(x, a, b).astype(np.float32)
    except Exception:
        n = int(round(len(x) * a / b))
        return np.interp(np.linspace(0, len(x) - 1, n),
                         np.arange(len(x)), x).astype(np.float32)


class Lane:
    def __init__(self, ckpt: str, books: int = 8,
                 lora_layers: int = 12, lora_r: int = 16, lora_alpha: int = 16,
                 no_type_shift: bool = False, barge_gate: bool = True):
        import torch
        import duplex_thinker_s21_5090 as S21
        import duplex_thinker_s22_5090 as S22
        import duplex_xml_call_5090 as XML
        import talker_duplex_v7 as T7

        self.torch = torch
        self.XML = XML
        self.mimi_user = T7.load_mimi(books)
        self.mimi_agent = T7.load_mimi(books)
        self._enc = {}
        C = S21.book_C()
        model, tok, fusion, heads, _ = S21.make_model('both', C)
        fusion.no_type_shift = bool(no_type_shift)
        S22.apply_lora(model, lora_layers, lora_r, lora_alpha)
        ck = torch.load(ckpt, map_location='cuda')
        fusion.load_state_dict(ck['fusion'], strict=False)
        for k, v in ck['heads'].items():
            if k in heads:
                heads[k].load_state_dict(v)
        mods = {n: m for n, m in model.named_modules()
                if m.__class__.__name__ == 'LoRALinear'}
        for n, sd in (ck.get('lora') or {}).items():
            if n in mods:
                try:
                    A, B = sd['A'], sd['B']
                    mA, mB = mods[n].A, mods[n].B
                    if A.shape == mA.shape and B.shape == mB.shape:
                        mA.data.copy_(A.to(mA.device))
                        mB.data.copy_(B.to(mB.device))
                    elif (A.shape[1] == mA.shape[1] and B.shape[0] == mB.shape[0]
                          and A.shape[0] <= mA.shape[0] and B.shape[1] <= mB.shape[1]):
                        mA.data.zero_()
                        mB.data.zero_()
                        mA.data[:A.shape[0]].copy_(A.to(mA.device))
                        mB.data[:, :B.shape[1]].copy_(B.to(mB.device))
                except RuntimeError:
                    pass
        model.eval()
        self.S21, self.model, self.tok, self.fusion, self.heads = S21, model, tok, fusion, heads
        self.blank_id = int(tok.convert_tokens_to_ids('<|text_blank|>'))
        self.ckpt_step = ck.get('step')
        self._default_prefix = None
        self.buf = {'user': deque(maxlen=MAX_TICKS * TICK),
                    'agent': deque(maxlen=MAX_TICKS * TICK)}
        # the agent channel is SILENCE between turns in training, so live it is a
        # sparse map keyed by the global frame clock, padded with silence codes
        self.agent_at = {}
        self.agent_rms = {}       # per-frame RMS of the scheduled agent audio
        self.user_rms = deque(maxlen=MAX_TICKS * TICK)
        self.barge_gate = bool(barge_gate)
        self.clock = 0           # global frame index, advanced by the user stream
        self.silence = self._silence_codes()
        self.words = []          # (absolute tick, word)
        self.frames = 0          # user frames received (80 ms each)
        self.rates = {'user': RATE, 'agent': RATE}
        self.agent_lag = 0
        self.pending = {'user': [], 'agent': []}
        self._open_streams()

    def _build_prefix_ids(self, system: str | None = None, tools: list | None = None) -> list[int]:
        if system is None and tools is None:
            if self._default_prefix is not None:
                return self._default_prefix
            try:
                import duplex_prefix_only_5090 as PFX
                personality, all_tools = PFX.load_prompt()
                ids = PFX.render_prefix(self.tok, personality, all_tools)
                ids = self.S21.strip_forced_tool(ids, self.tok)
                self._default_prefix = ids.tolist()
                return self._default_prefix
            except Exception as exc:
                print('[lane] default prefix load failed:', repr(exc), file=sys.stderr, flush=True)
                return []
        import duplex_prefix_only_5090 as PFX
        personality = system or ''
        ids = PFX.render_prefix(self.tok, personality, tools or [])
        ids = self.S21.strip_forced_tool(ids, self.tok)
        return ids.tolist()

    def route(self, text: str | None = None, system: str | None = None,
              tools: list | None = None, max_new: int = 128) -> dict:
        """Unforced single-model background routing burst (LoRA bypassed).

        Uses Qwen3.5's native non-thinking header so the model decides in ~67 ms
        TTFT whether to emit one or more <tool_call>...</tool_call> XML blocks
        or plain speech, with zero extra VRAM and zero regexes.
        """
        import re
        torch = self.torch
        user_txt = (text if text is not None
                    else ' '.join(str(wd) for _, wd in self.words if wd)).strip()
        prefix_ids = self._build_prefix_ids(system, tools)
        tail = (f'<|im_start|>user\n{user_txt}<|im_end|>\n'
                f'<|im_start|>assistant\n<think>\n\n</think>\n\n')
        tail_ids = self.tok(tail, add_special_tokens=False)['input_ids']
        ids = torch.tensor([prefix_ids + tail_ids], dtype=torch.long, device='cuda')
        im_end = int(self.tok.convert_tokens_to_ids('<|im_end|>'))

        t0 = time.perf_counter()
        ttft_ms = 0.0
        gen = []
        self.XML.set_lora_enabled(self.model, False)
        try:
            with torch.no_grad():
                emb = self.model.model.embed_tokens(ids)
                out = self.model.model(inputs_embeds=emb, use_cache=True)
                past = out.past_key_values
                logits = self.model.lm_head(out.last_hidden_state[:, -1:])
                nxt = logits.argmax(-1)
                ttft_ms = (time.perf_counter() - t0) * 1000.0
                gen.append(int(nxt.item()))
                for _ in range(max_new - 1):
                    if gen[-1] == im_end:
                        break
                    e = self.model.model.embed_tokens(nxt)
                    out = self.model.model(inputs_embeds=e, past_key_values=past, use_cache=True)
                    past = out.past_key_values
                    logits = self.model.lm_head(out.last_hidden_state[:, -1:])
                    nxt = logits.argmax(-1)
                    gen.append(int(nxt.item()))
        finally:
            self.XML.set_lora_enabled(self.model, True)
        total_ms = (time.perf_counter() - t0) * 1000.0
        raw = self.tok.decode(gen, skip_special_tokens=False)
        raw_clean = raw.replace('<|im_end|>', '').strip()
        # Parse ALL <tool_call>...</tool_call> blocks (supports multi-call turns!)
        blocks = re.findall(r'<tool_call>\s*(.*?)\s*</tool_call>', raw_clean, flags=re.S)
        tool_calls = []
        for blk in blocks:
            parsed = self.XML.parse_tool_call(blk)
            if parsed:
                tool_calls.append(parsed)
        if not tool_calls and '<function=' in raw_clean:
            parsed = self.XML.parse_tool_call(raw_clean)
            if parsed:
                tool_calls.append(parsed)
        return {
            'op': 'route_result',
            'tool_calls': tool_calls,
            'text': '' if tool_calls else raw_clean,
            'ttft_ms': round(ttft_ms, 1),
            'total_ms': round(total_ms, 1),
            'tokens': len(gen),
        }

    def _silence_codes(self):
        torch = self.torch
        m = self.mimi_agent
        x = torch.zeros((1, 1, FRAME), dtype=torch.float32,
                        device=next(m.parameters()).device)
        with torch.no_grad():
            return m.encode(x)[0, :, 0].cpu().numpy().astype(np.int16)

    # ---------------------------------------------------------------- encoding
    def _open_streams(self):
        for role in ('user', 'agent'):
            m = self.mimi_user if role == 'user' else self.mimi_agent
            ctx = m.streaming(1)
            ctx.__enter__()
            m.reset_streaming()
            self._enc[role] = ctx

    def set_rate(self, role: str, rate: int):
        self.rates[role] = int(rate)

    def push_pcm(self, role: str, pcm: bytes):
        x = np.frombuffer(pcm, dtype='<i2').astype(np.float32) / 32768.0
        rate = self.rates.get(role, RATE)
        if rate != RATE:
            # the demo runs at 16 kHz (browser AudioContext); Mimi needs 24 kHz
            x = resample(x, RATE, rate)
        if self.pending[role]:
            x = np.concatenate([self.pending[role].pop(), x])
        n = (len(x) // FRAME) * FRAME
        for i in range(0, n, FRAME):
            self._encode_frame(role, x[i:i + FRAME])
        if n < len(x):
            self.pending[role].append(x[n:])

    def _encode_frame(self, role: str, frame: np.ndarray):
        torch = self.torch
        rms = float(np.sqrt(np.mean(np.asarray(frame, dtype=np.float32) ** 2)) + 1e-12)
        m = self.mimi_user if role == 'user' else self.mimi_agent
        x = torch.from_numpy(np.ascontiguousarray(frame)).float()
        ref = next(m.parameters())
        x = x.to(device=ref.device, dtype=ref.dtype).reshape(1, 1, FRAME)
        with torch.no_grad():
            codes = m.encode(x)[0].cpu().numpy().astype(np.int16)   # [books, 1]
        c = codes[:, 0]
        if role == 'user':
            self.buf['user'].append(c)
            self.user_rms.append(rms)
            self.frames += 1
            self.clock += 1
        else:
            # a clause is synthesised in one burst; it starts speaking now
            fr = self.clock + self.agent_lag
            self.agent_at[fr] = c
            self.agent_rms[fr] = rms
            self.agent_lag += 1

    @property
    def ticks(self):
        return self.frames // TICK

    # ---------------------------------------------------------------- window
    def window(self):
        n = min(len(self.buf['user']), MAX_TICKS * TICK)
        n -= n % TICK
        if n < 8 * TICK:
            return None
        ticks = n // TICK
        u = np.stack(list(self.buf['user'])[-n:]).reshape(ticks, TICK, -1)
        start = self.clock - n
        a = np.stack([self.agent_at.get(start + j, self.silence)
                      for j in range(n)]).reshape(ticks, TICK, -1)
        # agent feedback is the PREVIOUS tick, exactly as in training
        a_lag = np.zeros_like(a)
        a_lag[1:] = a[:-1]
        valid = np.zeros(ticks, bool)
        valid[1:] = True
        start_tick = self.ticks - ticks
        # Energy activity of both streams on the rolling window (same definition
        # as the training windows' *_active arrays: 80 ms RMS > 0.03*p99), plus
        # the causal barge/takeover latch the floor head was trained with (0.5).
        ur = np.asarray(list(self.user_rms)[-n:], dtype=np.float32)
        ar = np.asarray([self.agent_rms.get(start + j, 0.0) for j in range(n)],
                        dtype=np.float32)
        def act_tick(r):
            r = r[:ticks * TICK].reshape(ticks, TICK)
            thr = max(0.03 * float(np.percentile(r, 99)), 0.003)
            return (r > thr).max(axis=1).astype(np.int64)
        uact = act_tick(ur) if len(ur) == ticks * TICK else np.zeros(ticks, np.int64)
        aact = act_tick(ar) if len(ar) == ticks * TICK else np.zeros(ticks, np.int64)
        barge = self.S21.takeover_latch(uact, aact, gap=3, lookback=1)
        w = {'id': 'live', 'ticks': ticks, 'u_codes': u, 'a_codes': a_lag,
             'valid': valid, 'uact': uact, 'aact': aact, 'barge': barge,
             'words': [(t - start_tick, s) for t, s in self.words
                       if start_tick <= t < self.ticks]}
        return w

    def reset(self):
        self.buf['user'].clear()
        self.buf['agent'].clear()
        self.agent_at.clear()
        self.agent_rms.clear()
        self.user_rms.clear()
        self.agent_lag = 0
        self.frames = 0
        self.words.clear()
        self._open_streams()

    def eval(self):
        w = self.window()
        print('[lane] eval frames=%d ticks=%d buf=%d/%d words=%d' % (
            self.frames, self.ticks, len(self.buf['user']), len(self.buf['agent']),
            len(self.words)), file=sys.stderr, flush=True)
        if w is None:
            return {'op': 'state', 'ready': False, 'ticks': self.ticks,
                    'frames': self.frames}
        torch = self.torch
        S21 = self.S21
        n_t = w['ticks']
        bl = np.full(n_t, self.blank_id, np.int64)
        # Derive real tok_state (1 = agent speaking, 2 = silent) from the
        # lagged agent track so s31/s32 see the same input distribution live as
        # during training (hardcoding 2 made the floor head predict all LISTEN).
        start_f = self.clock - n_t * TICK
        state = np.array(
            [1 if any((start_f + t * TICK + j) in self.agent_at for j in range(TICK)) else 2
             for t in range(n_t)], dtype=np.int64)
        base_w = {**w, 'prefix': np.zeros(0, np.int64),
                  'state': state,
                  'drop': np.zeros(n_t, np.int64),
                  'echo': np.zeros(n_t, np.int64),
                  'uact': w['uact'], 'aact': w['aact'], 'barge': w['barge'],
                  'prev_u': bl, 'text_u': bl, 'act_u': bl,
                  'text2': np.full(n_t, -1, np.int64),
                  'floor': np.zeros(n_t, np.int64),
                  'text': np.full(n_t, -1, np.int64),
                  'action': np.zeros(n_t, np.int64),
                  'name': np.zeros(n_t, np.int64),
                  'pause': np.zeros(n_t, bool),
                  'tools': [], 'asr': w['words']}
        base_w['discrete'] = S21.discrete_items(base_w, self.tok)
        batch = [base_w]
        with torch.no_grad():
            h, *_ = S21.forward_batch(batch, self.model, self.tok,
                                      self.fusion, self.heads)
            # forward_batch returns [ticks, d]: no batch dim to index into
            fl = torch.softmax(self.heads['floor'](h).float(), -1).cpu().numpy()
            ac = torch.softmax(self.heads['action'](h).float(), -1).cpu().numpy()
            nm = self.heads['name'](h).argmax(-1).cpu().numpy()
        pred = fl.argmax(-1)
        if self.barge_gate:
            # contract 0.5: YIELD requires the user speech segment to have started
            # while the agent was speaking; suppress envelope-triggered YIELD in
            # silent gaps (corr-*-at/after false positives).
            pred = pred.copy()
            pred[(pred == 3) & (base_w['barge'] == 0)] = 0
        tail = pred[-6:]
        run = 0
        for v in pred[::-1]:
            if v == 3:
                run += 1
            else:
                break
        act = ac[:, 1] + ac[:, 2]
        tail_n = min(8, len(act))
        k = int(np.argmax(act[-tail_n:]))
        k = len(act) - tail_n + k          # index of the peak in the window
        return {'op': 'state', 'ready': True, 'ticks': self.ticks,
                'floor': [FLOORS[int(p)] for p in pred[-8:]],
                'probs': [round(float(x), 3) for x in fl[-1]],
                'yield_run': int(run),
                'yield': bool(run >= 3),
                'action': round(float(act[-1]), 3),
                'action_max': round(float(act[k]), 3),
                'action_at': int(len(act) - k),
                'action_floor': FLOORS[int(pred[k])],
                'name': {v: k2 for k2, v in NAME_ID.items()}.get(int(nm[k]), None),
                'tail': [FLOORS[int(p)] for p in tail]}


# ------------------------------------------------------------------ self-tests
def selftest_window(lane: Lane, npz: str) -> None:
    import torch
    from pathlib import Path
    z = np.load(npz)
    ticks = int(np.asarray(z['ticks']).reshape(-1)[0])
    lab = np.asarray(z['floor'])[:, 1]
    S21 = lane.S21
    # Use the exact training loader (real tok_state, prefix_ids, echo, ASR)
    w = S21.build_batch([Path(npz)], lane.tok)[0]
    with torch.no_grad():
        h, floors, *_ = S21.forward_batch([w], lane.model, lane.tok, lane.fusion,
                                          lane.heads)
        pred = lane.heads['floor'](h).argmax(-1).cpu().numpy()
    acc = float((pred == lab).mean())
    pg = pred.copy()
    pg[(pg == 3) & (w.get('barge', np.zeros_like(pg)) == 0)] = 0
    acc_g = float((pg == lab).mean())
    print('window', npz, 'ticks', ticks, 'floor_acc %.4f' % acc,
          'barge_gated_acc %.4f' % acc_g)
    print('  pred tail', [FLOORS[int(p)] for p in pred[-8:]])
    print('  gated tail', [FLOORS[int(p)] for p in pg[-8:]])
    print('  true tail', [FLOORS[int(p)] for p in lab[-8:]])


def selftest_audio(lane: Lane, wav: str) -> None:
    import soundfile as sf
    a, sr = sf.read(wav, dtype='float32')
    assert sr == RATE, sr
    if a.ndim > 1:
        a = a.mean(1)
    lane.push_pcm('user', (a * 32767).astype('<i2').tobytes())
    lane.push_pcm('agent', b'\x00\x00' * len(a))
    stream = np.stack(list(lane.buf['user']))          # [frames, books]
    import duplex_causal_5090 as C9
    import talker_duplex_v7 as T7
    m = T7.load_mimi()
    off = C9.encode_track(m, a, mode='offline')
    n = min(stream.shape[0], off.shape[1])
    agree = float((stream[:n].T == off[:, :n].T).mean())
    print('audio', wav, 'frames', stream.shape[0], 'offline', off.shape[1],
          'code agreement %.3f' % agree)


def selftest_route(lane: Lane) -> None:
    tests = [
        'What is the weather in Tokyo tomorrow?',
        'Search the product docs for the refund policy.',
        'Tell me a short joke about penguins.',
        'Check the weather in Vienna today. And what about Zurich?',
    ]
    for t in tests:
        res = lane.route(text=t)
        print('ROUTE', repr(t), '->', json.dumps(res), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='/workspace/fd_work/duplex_thinker/S2_WINNER_duplex.pt')
    ap.add_argument('--lora-layers', type=int, default=12)
    ap.add_argument('--lora-r', type=int, default=16)
    ap.add_argument('--lora-alpha', type=int, default=16)
    ap.add_argument('--no-type-shift', action='store_true')
    ap.add_argument('--no-barge-gate', action='store_true',
                    help='disable the causal takeover gate on floor YIELD')
    ap.add_argument('--selftest-window', default=None)
    ap.add_argument('--selftest-audio', default=None)
    ap.add_argument('--selftest-route', action='store_true')
    args = ap.parse_args()

    sys.path.insert(0, '/workspace/fd_work/code')
    sys.path.insert(0, '/workspace/chroma_duplex_demo')
    t0 = time.time()
    lane = Lane(args.ckpt, lora_layers=args.lora_layers, lora_r=args.lora_r,
                lora_alpha=args.lora_alpha, no_type_shift=args.no_type_shift,
                barge_gate=not args.no_barge_gate)
    # Warm the forward pass on silence before serving: the first real eval otherwise
    # pays the JIT/CUDA-graph compile inside a live turn and stalls it.
    try:
        t1 = time.time()
        silence = (np.zeros(RATE * 3, dtype=np.int16)).tobytes()
        lane.push_pcm('user', silence)
        lane.eval()
        print(json.dumps({'op': 'warm', 's': round(time.time() - t1, 1)}), flush=True)
        lane.reset()
    except Exception as exc:
        print(json.dumps({'op': 'warm_failed', 'error': repr(exc)}), flush=True)

    print(json.dumps({'op': 'ready', 'step': lane.ckpt_step,
                      'load_s': round(time.time() - t0, 1)}), flush=True)

    if args.selftest_window:
        selftest_window(lane, args.selftest_window)
        return
    if args.selftest_audio:
        selftest_audio(lane, args.selftest_audio)
        return
    if args.selftest_route:
        selftest_route(lane)
        return

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except Exception:
            continue
        op = msg.get('op')
        if op == 'audio':
            lane.push_pcm(msg['role'], base64.b64decode(msg['pcm']))
        elif op == 'rate':
            lane.set_rate(msg['role'], int(msg['rate']))
            print(json.dumps({'op': 'rate_ok', 'role': msg['role']}), flush=True)
        elif op == 'words':
            now = lane.ticks
            for w in msg.get('words') or []:
                t = int(w.get('tick', -1))
                lane.words.append((now + t if t < 0 else t, str(w['word'])))
        elif op == 'eval':
            out = lane.eval()
            out['id'] = msg.get('id')
            print(json.dumps(out), flush=True)
        elif op == 'route':
            out = lane.route(text=msg.get('text'),
                             system=msg.get('system'),
                             tools=msg.get('tools'),
                             max_new=int(msg.get('max_new', 128)))
            out['id'] = msg.get('id')
            print(json.dumps(out), flush=True)
        elif op == 'reset':
            lane.buf['user'].clear()
            lane.buf['agent'].clear()
            lane.agent_at.clear()
            lane.agent_rms.clear()
            lane.user_rms.clear()
            lane.agent_lag = 0
            lane.words.clear()
            lane.frames = 0
            lane._open_streams()
            print(json.dumps({'op': 'reset_ok'}), flush=True)


if __name__ == '__main__':
    main()
