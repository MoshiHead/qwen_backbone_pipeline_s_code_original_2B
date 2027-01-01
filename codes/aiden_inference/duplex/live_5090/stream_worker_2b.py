"""2B 80 ms duplex-only worker: Qwen3.5-2B thinker + 2B PrimeCV2BridgeV3 + CosyVoice2.

One Qwen3.5-4B checkpoint (s37_bargefeat/ckpt_step300.pt) owns floor, action,
public text tokens and 2560-d hidden states.  `PrimeCV2BridgeV3` turns the per-tick
hidden + causal text/user stream into 25 Hz CosyVoice2 tokens; a sliding-window
CosyVoice2 flow+hIFT loop streams 24 kHz PCM chunks.  The worker keeps a causal
KV cache for Qwen (tick = 160 ms = 2 Mimi frames), feeds generated audio back
through a streaming Mimi encoder (1 tick lag when available), and applies the
takeover gate to floor YIELD.

Protocol (JSONL on stdin/stdout, one process):
    {"op":"rate","role":"user","rate":16000}
    {"op":"audio","role":"user","pcm":"<b64 int16>"}   # 16k (or announced rate)
    {"op":"words","words":[{"word":"...", "tick":<optional>}]}
    {"op":"text","text":"typed user utterance"}
    {"op":"tool_result","tool":{...}}                  # injected as <tool_response>
    {"op":"eval","id":N}       -> {"op":"state","id":N,...}
    {"op":"stop"} / {"op":"reset"}
    {"op":"bye"}

Unsolicited events:
    {"op":"stream_audio","response_id":N,"seq":N,"b64":"<int16 24k PCM>","dur":0.48,"ms":...}
    {"op":"stream_text","response_id":N,"text":"partial..."}
    {"op":"stream_reply","response_id":N,"text":"final reply"}
    {"op":"stream_floor","floor":N,"name":"...","probs":[...]}
    {"op":"stream_cancel","response_id":N,"reason":"yield"}
    {"op":"stream_tool","response_id":N,"action":1,"name":"...","args":{...},"raw":"..."}
    {"op":"stream_error","response_id":N,"reason":"synth_error","message":"..."}
    {"op":"stream_done","response_id":N,"reason":"blank_timeout","text":"..."}
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import os
import queue
import sys
import threading
import time
import traceback
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from transcript_stream import ASRTokenQueue, words_text

# CosyVoice2 hIFT emits peak ~1.069 at the current Aiden prompt; hard-clamping
# that at -1..1 added distortion.  Apply a fixed calibration gain derived from
# the measured raw peak (0.84 -> peak ~0.90) and only soft-limit the rare
# excursions above the ceiling.  Override with CV2_STREAM_GAIN if needed.
CV2_STREAM_GAIN = float(os.environ.get('CV2_STREAM_GAIN', '0.84'))
CV2_STREAM_CEILING = float(os.environ.get('CV2_STREAM_CEILING', '0.95'))


def calibrate_stream_audio(raw):
    y = np.asarray(raw, dtype=np.float32) * CV2_STREAM_GAIN
    if y.size:
        peak = float(np.max(np.abs(y)))
        if peak > CV2_STREAM_CEILING:
            y = (CV2_STREAM_CEILING * np.tanh(y / CV2_STREAM_CEILING)).astype(np.float32)
    return y

# Moshi's CUDA-graph wrapper fixes the first streamed encoder shape; in live
# speech we encode 2-frame user ticks and 4-12 frame talker chunks, so disable
# graph capture and use the eager streaming path. Tested bit-identical codes
# at bs=1/2/3/6/12 and ~2 ms/frame at bs=12 (was ~11 ms/frame with graph).
os.environ.setdefault('NO_CUDA_GRAPH', '1')

sys.path.insert(0, '/workspace/fd_work/code')
sys.path.insert(0, '/workspace/cosyvoice_src')
sys.path.insert(0, '/workspace/cosyvoice_src/third_party/Matcha-TTS')

import duplex_thinker_s21_5090 as S21  # noqa: E402
import duplex_thinker_s22_5090 as S22  # noqa: E402
import duplex_thinker_s34_5090 as S34  # noqa: E402
import stream_contract_5090 as SC  # noqa: E402
import talker_contract as TC  # noqa: E402
from talker_cv2_bridge_v2_5090 import (  # noqa: E402
    MAX_TOK_AGE,
    SPECIAL_TOK_START,
    TOK_SILENCE,
    TOK_TEXT_BLANK,
    TOKS_PER_TICK,
    compute_last_active_np,
    pred_tok_to_inputs,
)
from talker_cv2_bridge_v3_5090 import (  # noqa: E402
    D_FULL,
    FULL_TOK_PATH,
    PrimeCV2BridgeV3,
)
from talker_cv2_stream_audit_5090 import (  # noqa: E402
    MEL_CACHE_LEN,
    PRE_LOOKAHEAD,
    SOURCE_CACHE_LEN,
    fade_in_out,
    flow_step,
    load_cosy2,
)

RATE = 24000
FRAME = 1920                 # 80 ms @ 24 kHz
TICK = 1                     # 80 ms tick (2B duplex-only profile)
TICK_S = TICK * FRAME / RATE
BLANK_TIMEOUT = 16           # 1.28 s at 80 ms (wall-clock match to 8x160 ms)
SILENT_TIMEOUT = 16
TOOL_TOKENS_PER_TICK = 2
BRIDGE_MACRO_TICKS = 2       # 2B bridge was trained at 160 ms (4 CV2 tokens/tick)
MAX_FLOOR_NAME = {v: k for k, v in S21.NAME_ID.items()}
FLOORS = ['LISTEN', 'RESPOND', 'CONTINUE', 'YIELD', 'BACKCHANNEL']
FC_SOTC = 1
DEFAULT_CKPT = os.environ.get('AIDEN_THINKER_CKPT', '/workspace/fd_work/duplex_thinker/s2b_duplex_80ms_duplexonly_v2/ckpt_step500.pt')
DEFAULT_BRIDGE = os.environ.get('AIDEN_BRIDGE_CKPT', '/workspace/fd_work/talker_v2/cv2_bridge_2b_v1/bridge_best_pred.pt')
DEFAULT_MODEL = os.environ.get('AIDEN_WORKER_MODEL', '/workspace/chroma_duplex_demo/models/qwen3.5-2b')
DEFAULT_TOK_TABLE_2048 = os.environ.get('AIDEN_TOK_TABLE', '/workspace/fd_work/talker_v2/qwen_tok_full_2048.pt')
DEFAULT_PREFIX = os.environ.get('AIDEN_PREFIX_DIR', '')


def resample_pcm(x: np.ndarray, out_rate: int, in_rate: int) -> np.ndarray:
    if in_rate == out_rate:
        return x.astype(np.float32)
    from math import gcd
    g = gcd(out_rate, in_rate)
    try:
        from scipy.signal import resample_poly
        return resample_poly(x, out_rate // g, in_rate // g).astype(np.float32)
    except Exception:
        n = int(round(len(x) * out_rate / in_rate))
        return np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)


def dedup_text(ids: list[int], tok) -> str:
    """Decode committed speech tokens without collapsing legitimate repeats.

    The former consecutive-ID deduplicator removed valid spoken repetitions
    (for example "very very good"). Repeats are now decoded exactly as emitted.
    """
    out = [int(v) for v in ids if 0 <= int(v) < SPECIAL_TOK_START]
    return tok.decode(out, skip_special_tokens=True).strip()


class CV2Streamer:
    """Incremental CosyVoice2 chunked streaming matching talker_cv2_stream_audit.stream_synth.

    Tokens arrive 4 at a time (160 ms ticks).  A chunk of `hop_tok` tokens is
    emitted once `hop_tok + PRE_LOOKAHEAD` tokens are available.  The sliding
    50-token context and hIFT source/mel/speech caches make latency flat.
    """

    def __init__(self, flow, hift, ptok, pmel, spk,
                 hop_tok: int = 12, n_timesteps: int = 4, ctx_toks: int = 50):
        self.flow, self.hift = flow, hift
        self.ptok, self.pmel, self.spk = ptok, pmel, spk
        self.hop = int(hop_tok)
        self.steps = int(n_timesteps)
        self.ctx = int(ctx_toks)
        self.window = np.hamming(2 * SOURCE_CACHE_LEN)
        self.tokens: list[int] = []
        self.emitted = 0
        self.hift_cache = None

    def reset(self):
        self.tokens.clear()
        self.emitted = 0
        self.hift_cache = None

    @torch.no_grad()
    def _synth_chunk(self, finalize: bool = False):
        """Emit one synthesized chunk; the final call drains all buffered tokens."""
        emitted = self.emitted
        n_tokens = len(self.tokens)
        end_tok = n_tokens if finalize else emitted + self.hop + PRE_LOOKAHEAD
        win_start = max(0, emitted - self.ctx) if self.ctx > 0 else 0
        tok_seg = torch.tensor([self.tokens[win_start:end_tok]], dtype=torch.int32, device='cuda')
        local_off = emitted - win_start
        noise_off = win_start * self.flow.token_mel_ratio
        mel = flow_step(
            self.flow, self.ptok, self.pmel, self.spk, tok_seg,
            n_timesteps=self.steps, streaming=True, finalize=finalize,
            noise_offset_mel=noise_off,
        )
        new_mel = mel[:, :, local_off * self.flow.token_mel_ratio:]
        if not finalize:
            new_mel = new_mel[:, :, :self.hop * self.flow.token_mel_ratio]
        if self.hift_cache is not None:
            cat_mel = torch.concat([self.hift_cache['mel'], new_mel], dim=2)
            cache_src = self.hift_cache['source']
        else:
            cat_mel = new_mel
            cache_src = torch.zeros(1, 1, 0, device=new_mel.device, dtype=new_mel.dtype)
        wav, src = self.hift.inference(speech_feat=cat_mel, cache_source=cache_src)
        if self.hift_cache is not None:
            wav = fade_in_out(wav, self.hift_cache['speech'], self.window)
        if finalize:
            emit = wav
        else:
            emit = wav[:, :-SOURCE_CACHE_LEN]
            self.hift_cache = {
                'mel': cat_mel[:, :, -MEL_CACHE_LEN:],
                'source': src[:, :, -SOURCE_CACHE_LEN:],
                'speech': wav[:, -SOURCE_CACHE_LEN:],
            }
            self.emitted += self.hop
        out = calibrate_stream_audio(emit.squeeze().float().cpu().numpy())
        if out.ndim == 0:
            out = out[None]
        return out

    @torch.no_grad()
    def feed(self, new_tokens: list[int]) -> list[np.ndarray]:
        self.tokens.extend(int(x) for x in new_tokens)
        outs = []
        while len(self.tokens) - self.emitted >= self.hop + PRE_LOOKAHEAD:
            outs.append(self._synth_chunk(finalize=False))
        return outs

    @torch.no_grad()
    def flush(self) -> list[np.ndarray]:
        """Synthesize and emit the buffered tail on natural turn completion."""
        if len(self.tokens) <= self.emitted:
            self.reset()
            return []
        out = self._synth_chunk(finalize=True)
        self.reset()
        return [out]


class StreamRuntime:
    def __init__(self, ckpt: str = DEFAULT_CKPT, bridge_ckpt: str = DEFAULT_BRIDGE,
                 lora_layers: int = 24, lora_r: int = 64, lora_alpha: int = 128,
                 hop_tok: int = 12, n_timesteps: int = 4, ctx_toks: int = 50,
                 tick_s: float = TICK_S, respond_thr: float = 0.28,
                 verbose: bool = True, asr_tokens_per_tick: int = 2,
                 model_path: str = DEFAULT_MODEL, tok_table_path: str = '',
                 prefix_npy: str = ''):
        t0 = time.time()
        self._real_stdout = sys.stdout
        sys.stdout = sys.stderr          # keep JSONL stdout clean during model loads
        self.tick_s = float(tick_s)
        self.respond_thr = float(respond_thr)
        self.verbose = verbose
        self.asr_tokens_per_tick = max(1, int(asr_tokens_per_tick))
        self.out_lock = threading.Lock()
        self.gpu_lock = threading.RLock()
        self.stop_flag = threading.Event()
        # Incremented in stdin immediately on Stop so an active route burst can
        # abort between decode tokens without waiting for gpu_lock first.
        self.stop_seq = 0
        self.user_rate = 16000
        self.tick_index = 0
        self.seq = 0
        self.ready = False

        from transformers import AutoTokenizer
        self.model_path = str(model_path)
        self.tok = AutoTokenizer.from_pretrained(self.model_path, local_files_only=True)
        self.tok.add_special_tokens({'additional_special_tokens': S21.SPECIALS})
        self.blank_id = int(self.tok.convert_tokens_to_ids('<|text_blank|>'))
        self.silence_id = int(self.tok.convert_tokens_to_ids('<|silence|>'))
        self.user_start_id = int(self.tok.convert_tokens_to_ids('<|user_start|>'))
        self.user_end_id = int(self.tok.convert_tokens_to_ids('<|user_end|>'))
        self.WEB_SEARCH_SCHEMA = None

        # ---------------- prefix (persona + tool schemas) ------------------
        # Keep the duplex stream prefix EXACTLY in-distribution (the 3 corpus
        # tools, matching training window lengths 238..625). `web_search` is
        # handled by the harness router + LoRA-off `route` op on the same model.
        self.all_tools = []
        self.personality = ''
        self.prefix_ids = []
        if prefix_npy and os.path.exists(prefix_npy):
            self.prefix_ids = [int(x) for x in np.load(prefix_npy).reshape(-1)]
            print(f'[stream-2b] prefix loaded from {prefix_npy} n={len(self.prefix_ids)}',
                  file=sys.stderr, flush=True)
        else:
            try:
                import duplex_prefix_only_5090 as PFX
                personality, all_tools = PFX.load_prompt()
                self.personality = personality
                self.all_tools = list(all_tools)
                self.prefix_ids = list(PFX.render_prefix(self.tok, personality, self.all_tools))
                self.prefix_ids = list(S21.strip_forced_tool(np.asarray(self.prefix_ids, np.int64), self.tok))
            except Exception as exc:
                print('[stream-2b] prefix load failed:', repr(exc), file=sys.stderr, flush=True)
                self.prefix_ids = []

        # ---------------- thinker (2B duplex-only, 80 ms) ------------------
        _probe = torch.load(ckpt, map_location='cpu', weights_only=False)
        _ca = _probe.get('args') or {}
        lora_layers = int(_ca.get('lora_layers', lora_layers))
        lora_r = int(_ca.get('lora_r', lora_r))
        lora_alpha = int(_ca.get('lora_alpha', lora_alpha))
        del _probe
        C = S21.book_C()
        model, tk, fusion, heads, d_model = S21.make_model('both', C, model_path=self.model_path)
        fusion.no_type_shift = True
        S22.apply_lora(model, lora_layers, lora_r, lora_alpha)
        heads['resp_ctrl'] = S34.make_resp_head(d_model)
        heads.pop('action', None)
        heads.pop('name', None)
        fc_dec = None
        ck = S34.load_s33_into_s34(ckpt, model, fusion, heads, fc_dec)
        self.ckpt = ck
        self.model, self.fusion, self.heads = model, fusion, heads
        self.fc_dec = None
        self.d_model = d_model
        self.base_vocab = int(fusion.base_vocab)
        self.emb, self.lm_head = S34.get_base_embed_and_head(model)
        self.prefix_emb = (self._token_emb(self.prefix_ids)
                           if self.prefix_ids else None)
        model.eval(); fusion.eval()
        for h in heads.values():
            h.eval()
        print(f'[stream-2b] thinker loaded step={ck.get("step")} d={d_model} lora_r={lora_r} prefix={len(self.prefix_ids)}',
              file=sys.stderr, flush=True)

        # ---------------- bridge v3 + CosyVoice2 ---------------------------
        bck = torch.load(bridge_ckpt, map_location='cuda')
        ba = bck.get('args', {}) if isinstance(bck, dict) else {}
        tok_pt = tok_table_path or (DEFAULT_TOK_TABLE_2048 if d_model == 2048 else FULL_TOK_PATH)
        tok_info = torch.load(tok_pt, map_location='cpu')
        tok_table = tok_info['emb']
        if int(tok_table.shape[1]) != d_model:
            raise RuntimeError(f'bridge token table dim {tuple(tok_table.shape)} != model dim {d_model}')
        self.bridge = PrimeCV2BridgeV3(
            d=ba.get('d', 512), n_layers=ba.get('layers', 6),
            depth_layers=ba.get('depth_layers', 4), nhead=ba.get('nhead', 8),
            d_ff=ba.get('d', 512) * 4, d_hid_in=d_model,
            tok_table=tok_table, C=C,
        ).cuda().eval()
        missing, unexpected = self.bridge.load_state_dict(bck['model'], strict=False)
        bad_missing = [k for k in missing if k != 'qwen_tok_table']
        if bad_missing or unexpected:
            raise RuntimeError(f'bridge checkpoint mismatch: missing={bad_missing[:6]} unexpected={unexpected[:6]}')
        self._extend_bridge_rope(8192)
        self.bridge_ckpt = bridge_ckpt
        print(f'[stream] bridge loaded step={bck.get("step")} d_hid={d_model} tok_table={tok_pt} hop={hop_tok} steps={n_timesteps}',
              file=sys.stderr, flush=True)

        self.flow, self.hift, self.ptok, self.pmel, self.spk = load_cosy2()
        self.streamer = CV2Streamer(
            self.flow, self.hift, self.ptok, self.pmel, self.spk,
            hop_tok=hop_tok, n_timesteps=n_timesteps, ctx_toks=ctx_toks)
        print('[stream] CosyVoice2 loaded', file=sys.stderr, flush=True)

        # ---------------- Mimi encoders ------------------------------------
        def _load_mimi(nb=8):
            src = os.environ.get('AIDEN_MOSHI_SRC', '')
            if src and src not in sys.path:
                sys.path.insert(0, src)
            from moshi.models.loaders import get_mimi
            mimi_ckpt = os.environ.get('AIDEN_MIMI_CKPT', '')
            if not mimi_ckpt or not os.path.exists(mimi_ckpt):
                raise RuntimeError('set AIDEN_MIMI_CKPT to the PersonaPlex Mimi tokenizer checkpoint')
            m = get_mimi(Path(mimi_ckpt), device='cuda')
            m.set_num_codebooks(nb)
            m.eval()
            return m
        self.mimi_user = _load_mimi(8)
        self.mimi_agent = _load_mimi(8)
        self.silence_user_codes = self._encode_silence(self.mimi_user)
        self.silence_agent_codes = self._encode_silence(self.mimi_agent)
        self._enc_user_ctx = self.mimi_user.streaming(1)
        self._enc_user_ctx.__enter__()
        self.mimi_user.reset_streaming()
        self._enc_agent_ctx = self.mimi_agent.streaming(1)
        self._enc_agent_ctx.__enter__()
        self.mimi_agent.reset_streaming()
        print('[stream] Mimi encoders loaded', file=sys.stderr, flush=True)

        # ---------------- streaming state ----------------------------------
        self._synth_started = False
        self.synth_q = queue.Queue()
        self.synth_gen = 0
        self.response_seq = 0
        self.synth_thread = None
        self._reset_state()
        self._synth_started = True
        self.synth_thread = threading.Thread(target=self._synth_loop, daemon=True)
        self.synth_thread.start()
        self.ready = True
        self.load_s = time.time() - t0
        print(f'[stream] READY load_s={self.load_s:.1f}', file=sys.stderr, flush=True)
        sys.stdout = self._real_stdout
        self.emit({'op': 'ready', 'step': ck.get('step'),
                   'load_s': round(self.load_s, 1), 'profile': '2b_80ms'})

    # ------------------------------------------------------------ helpers
    def _extend_bridge_rope(self, max_len: int):
        hd = self.bridge.hd
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, hd, 2).float() / hd))
        freqs = torch.outer(torch.arange(max_len).float(), inv_freq)
        dev = self.bridge.rope_cos.device
        self.bridge.rope_cos = freqs.cos()[None, None].to(dev)
        self.bridge.rope_sin = freqs.sin()[None, None].to(dev)

    def _token_emb(self, ids: list[int]) -> torch.Tensor:
        if not ids:
            return torch.zeros((0, self.d_model), dtype=torch.bfloat16, device='cuda')
        t = torch.tensor(ids, dtype=torch.long, device='cuda')
        e = self.model.model.embed_tokens(t.clamp(max=self.base_vocab - 1)).to(torch.bfloat16)
        sp = t >= self.base_vocab
        if sp.any():
            e = e.clone()
            e[sp] = self.fusion.special_emb[t[sp] - self.base_vocab].to(e.dtype)
        return e

    def _silence_codes(self, m):
        x = torch.zeros((1, 1, FRAME), dtype=torch.float32, device='cuda')
        with torch.no_grad():
            return m.encode(x)[0, :, 0].cpu().numpy().astype(np.int16)

    def _encode_silence(self, m):
        return self._silence_codes(m)

    def _reset_state(self):
        self.past = None
        self.tick_index = 0
        self.seq = 0
        self.user_q = deque()            # raw (frame float32, rms), encoded on the tick thread
        self.pending_pcm = np.zeros((0,), dtype=np.float32)
        self.silence_frame = np.zeros(FRAME, dtype=np.float32)
        self.user_rms_hist = deque(maxlen=125 * TICK)
        self.uact_hist = deque(maxlen=125)
        self.aact_hist = deque(maxlen=125)
        self.barge_hist = deque(maxlen=125)
        self.agent_fb_q = deque()        # (codes[8], rms) per generated 80 ms frame
        self.agent_rms_hist = deque(maxlen=125 * TICK)
        self.last_agent_frame = None     # (codes[8], rms) held during 600ms chunk lookahead
        self.prev_u = self.blank_id
        self.prev_tu = self.blank_id
        self.prev_tu_is_base = False
        self.prev_floor = 0
        self.prev_rc = int(SC.RESP_IDLE)
        self.resp_running = False
        self.yield_run = 0
        self.dropping = False
        self.reply_tokens = []
        self.silent_run = 0
        self.bridge_cache = None
        self.prev_em = torch.full((1, 1, TOKS_PER_TICK), self.bridge.bos_cv2_idx,
                                  dtype=torch.long, device='cuda')
        self.prev_last = torch.full((1,), self.bridge.bos_cv2_idx,
                                    dtype=torch.long, device='cuda')
        self.cv2_last_tok = -1
        self.cv2_last_age = 0
        self.streamer.reset()
        self.talker_running = False
        self.talker_idle = 0
        self.blank_speaking_run = 0
        self.bridge_pos = 0
        self.bridge_user_buf = []
        self.bridge_tu_buf = []
        self.talker_gen = 0
        self.talker_response_id = None
        self.public_response_id = None
        # Synthesis runs on its own thread; the 160 ms tick thread only feeds
        # bridge tokens and never blocks on CosyVoice2 flow/HiFT.
        self.asr_queue = ASRTokenQueue(self._tokenize_asr, self.user_start_id,
                                       self.user_end_id)
        self.tool_tokens = deque()       # queued tool-envelope tokens, 4/tick
        self.tool_calls_seen = deque(maxlen=16)
        self.last_call_tick = -100
        self.last_audio_emit = 0.0
        # last state for eval
        self.last_floor_probs = [0.25] * 5
        self.last_head_text = ''
        self.total_ticks = 0
        self.lat_sum = 0.0
        self.lat_n = 0
        self.lat_br = 0.0
        self.lat_enc = 0.0
        self.lat_tot = 0.0
        self.lat_tick_n = 0
        self.lat_macro = 0.0
        self.lat_synth = 0.0
        self.lat_userenc = 0.0
        self._agent_pcm_rem = np.zeros((0,), dtype=np.float32)
        if getattr(self, '_synth_started', False):
            self._cancel_synth()
        else:
            self.streamer.reset()

    # ------------------------------------------------------------ synthesis thread
    def _cancel_synth(self):
        self.synth_gen = int(getattr(self, 'synth_gen', 0)) + 1
        q = getattr(self, 'synth_q', None)
        if q is not None:
            q.put(('cancel', self.synth_gen))
        self.agent_fb_q.clear()
        self._agent_pcm_rem = np.zeros((0,), dtype=np.float32)

    def _synth_loop(self):
        owner_rid = None
        while not self.stop_flag.is_set():
            try:
                job = self.synth_q.get(timeout=0.1)
            except queue.Empty:
                continue
            if job is None:
                break
            kind = job[0]
            if kind == 'cancel':
                if job[1] != self.synth_gen:
                    continue
                owner_rid = None
                try:
                    with self.gpu_lock, torch.no_grad():
                        self.streamer.reset()
                    self.agent_fb_q.clear()
                    self._agent_pcm_rem = np.zeros((0,), dtype=np.float32)
                except Exception as exc:
                    print('[stream] synth cancel failed:', repr(exc), file=sys.stderr, flush=True)
                    traceback.print_exc(file=sys.stderr)
                continue
            gen = job[1] if len(job) > 1 else None
            rid = job[2] if len(job) > 2 else None
            if gen != self.synth_gen:
                continue
            if kind != 'start' and rid != owner_rid:
                # Queued work from a superseded/failed response cannot touch the
                # decoder state now owned by another response.
                continue
            try:
                if kind == 'start':
                    with self.gpu_lock, torch.no_grad():
                        if gen != self.synth_gen:
                            continue
                        owner_rid = rid
                        self.streamer.reset()
                elif kind == 'feed':
                    _, _, rid, t, new_toks = job
                    t0 = time.perf_counter()
                    with self.gpu_lock, torch.no_grad():
                        if gen != self.synth_gen or rid != owner_rid:
                            continue
                        chunks = self.streamer.feed(new_toks)
                        self.lat_synth += time.perf_counter() - t0
                    if gen == self.synth_gen and rid == owner_rid:
                        self._emit_audio_chunks(chunks, t, gen, rid)
                elif kind == 'finish':
                    _, _, rid, t, reason, final = job
                    with self.gpu_lock, torch.no_grad():
                        if gen != self.synth_gen or rid != owner_rid:
                            continue
                        chunks = [] if self.dropping else self.streamer.flush()
                    if gen != self.synth_gen or rid != owner_rid:
                        continue
                    self._emit_audio_chunks(chunks, t, gen, rid)
                    if gen != self.synth_gen or rid != owner_rid:
                        continue
                    if final:
                        self.emit({'op': 'stream_reply', 'text': final, 'tick': t,
                                   'response_id': rid})
                    self.agent_fb_q.clear()
                    self._agent_pcm_rem = np.zeros((0,), dtype=np.float32)
                    self.emit({'op': 'stream_done', 'reason': reason, 'tick': t,
                               'response_id': rid, 'text': final})
                    owner_rid = None
            except Exception as exc:
                print('[stream] synth job failed:', repr(exc), file=sys.stderr, flush=True)
                traceback.print_exc(file=sys.stderr)
                if kind in ('start', 'feed', 'finish') and gen == self.synth_gen \
                        and rid == owner_rid:
                    # Only the response that owned decoder state is failed.
                    # Other queued/in-progress responses use different rids and
                    # must not be torn down by this error.
                    owner_rid = None
                    with self.gpu_lock:
                        if gen != self.synth_gen:
                            continue
                        owns_talker = getattr(self, 'talker_response_id', None) == rid
                        owns_public = getattr(self, 'public_response_id', None) == rid
                        if owns_talker:
                            self.talker_running = False
                            self.talker_response_id = None
                        if owns_public:
                            self.public_response_id = None
                            self.reply_tokens = []
                        if owns_talker or owns_public:
                            self.agent_fb_q.clear()
                            self._agent_pcm_rem = np.zeros((0,), dtype=np.float32)
                        t_err = job[3] if len(job) > 3 else int(getattr(self, 'tick_index', 0))
                        self.emit({'op': 'stream_error', 'reason': 'synth_error',
                                   'response_id': rid, 'tick': t_err,
                                   'message': str(exc)[:240]})
                        self.emit({'op': 'stream_done', 'reason': 'synth_error',
                                   'response_id': rid, 'tick': t_err})

    def emit(self, obj: dict):
        with self.out_lock:
            sys.stdout.write(json.dumps(obj, ensure_ascii=False) + '\n')
            sys.stdout.flush()

    # ------------------------------------------------------------ public ops
    def push_user_pcm(self, pcm_bytes: bytes):
        x = np.frombuffer(pcm_bytes, dtype='<i2').astype(np.float32) / 32768.0
        if self.user_rate != RATE:
            x = resample_pcm(x, RATE, self.user_rate)
        if len(self.pending_pcm):
            x = np.concatenate([self.pending_pcm, x])
        n = (len(x) // FRAME) * FRAME
        if n:
            seg = x[:n].reshape(-1, FRAME)
            for fr in seg:
                rms = float(np.sqrt(np.mean(fr ** 2)) + 1e-12)
                self.user_q.append((fr.astype(np.float32), rms))
            # Never accumulate seconds of stale mic audio when a synth tick
            # runs over 160 ms; keep the queue real-time (~0.64 s max).
            while len(self.user_q) > 8:
                self.user_q.popleft()
        self.pending_pcm = x[n:].copy() if n < len(x) else np.zeros((0,), dtype=np.float32)

    @torch.no_grad()
    def _encode_user_frames(self, frames: list[np.ndarray]) -> np.ndarray:
        seg = np.stack(frames).astype(np.float32)
        xt = torch.from_numpy(seg).float().cuda().reshape(1, 1, -1)
        c = self.mimi_user.encode(xt)[0]           # [8, nframes]
        return c.transpose(0, 1).cpu().numpy().astype(np.int16)

    @torch.no_grad()
    def _encode_agent_block(self, block: np.ndarray) -> np.ndarray:
        xt = torch.from_numpy(block).float().cuda().reshape(1, 1, -1)
        c = self.mimi_agent.encode(xt)[0]          # [8, nframes]
        return c.transpose(0, 1).cpu().numpy().astype(np.int16)

    def _tokenize_asr(self, text: str) -> list[int]:
        return [int(i) for i in self.tok(text, add_special_tokens=False)['input_ids']]

    def queue_words(self, words: list | None = None, start: bool = True, end: bool = True,
                    text: str | None = None, rev: int | None = None) -> int:
        """Queue transcript text or words, preserving spaces and all subwords."""
        return self.asr_queue.queue(words=words, text=text, start=start, end=end, rev=rev)

    def queue_words_final(self, words: list | None = None, text: str | None = None,
                          end: bool = True, rev: int | None = None,
                          start: bool = True) -> dict:
        """Apply an authoritative final transcript to its own turn."""
        res = self.asr_queue.finalize(words=words, text=text, rev=rev,
                                      end=end, start=start)
        op = 'asr_revision' if (res['revision'] or not res['applied']) else 'asr_final'
        self.emit({'op': op, 'applied': bool(res['applied']),
                   'revision': bool(res['revision']),
                   'rev': res.get('rev'),
                   'consumed_text_tokens': int(res['consumed_text_tokens']),
                   'discarded_pending': int(res['discarded_pending']),
                   'queued': int(res['queued']),
                   'pending_after': int(res['pending_after']),
                   'text': words_text(words, text)})
        return res

    def queue_tool_result(self, tool: dict):
        env = tool.get('envelope') or S21.tool_envelope(tool)
        if env:
            ids = self.tok(env, add_special_tokens=False)['input_ids']
            self.tool_tokens.extend(int(i) for i in ids)
            self.emit({'op': 'stream_tool_result', 'name': tool.get('name'),
                       'tokens': len(ids)})

    def request_state(self):
        return {
            'op': 'state', 'ready': self.ready, 'tick': self.tick_index,
            'floor': int(self.prev_floor), 'floor_name': FLOORS[int(self.prev_floor)],
            'probs': [round(float(x), 3) for x in self.last_floor_probs],
            'text': self.last_head_text, 'yield_run': int(self.yield_run),
            'dropping': bool(self.dropping),
            'asr_pending': self.asr_queue.pending_count,
        }

    # ------------------------------------------------------------ tick step
    def _new_response_id(self) -> int:
        self.response_seq = int(getattr(self, 'response_seq', 0)) + 1
        self.last_response_id = self.response_seq
        return self.response_seq

    def _emit_audio_chunks(self, chunks: list, t: int, gen: int | None = None,
                           response_id: int | None = None):
        """Emit synthesized audio and route it back through the agent encoder.

        Encoding, the cancellation check, feedback enqueue and PCM emission are
        one critical section with cancel/stop/reset.  Otherwise Stop can land
        while Mimi is encoding and let obsolete audio escape by one chunk.
        """
        with self.gpu_lock, torch.no_grad():
            for chunk in chunks:
                if gen is not None and gen != self.synth_gen:
                    return
                chunk = np.asarray(chunk, dtype=np.float32)
                if len(chunk) == 0:
                    continue
                if self.dropping:
                    self._agent_pcm_rem = np.zeros((0,), dtype=np.float32)
                    continue
                pcm = np.concatenate([self._agent_pcm_rem, chunk]) if len(self._agent_pcm_rem) else chunk
                n = (len(pcm) // FRAME) * FRAME
                nf = n // FRAME
                if nf > 0:
                    block = pcm[:n].reshape(nf, FRAME)
                    codes = self._encode_agent_block(block)
                    if gen is not None and gen != self.synth_gen:
                        return
                    for i in range(nf):
                        rms = float(np.sqrt(np.mean(block[i] ** 2)) + 1e-12)
                        self.agent_fb_q.append((codes[i], rms))
                self._agent_pcm_rem = pcm[n:].copy() if n < len(pcm) else np.zeros((0,), dtype=np.float32)
                peak = float(np.max(np.abs(chunk))) if len(chunk) else 0.0
                if peak > 1e-4:
                    pcm16 = np.clip(np.rint(chunk * 32767.0), -32768, 32767).astype('<i2')
                    self.seq += 1
                    self.emit({
                        'op': 'stream_audio', 'seq': self.seq, 'tick': t,
                        'response_id': response_id,
                        'dur': round(len(pcm16) / RATE, 3),
                        'b64': base64.b64encode(pcm16.tobytes()).decode('ascii'),
                    })
                self.last_audio_emit = time.time()

    def _finish_talker(self, t: int, reason: str = 'done'):
        """Queue a final buffer flush and end-of-turn signal for the synth thread."""
        if not self.talker_running:
            return
        self.talker_running = False
        rid = self.talker_response_id
        self.talker_response_id = None
        if self.public_response_id == rid:
            self.public_response_id = None
        final = ''
        if self.reply_tokens:
            final = dedup_text(self.reply_tokens, self.tok)
            self.reply_tokens = []
            self.silent_run = 0
            self.last_head_text = ''
        self.last_agent_frame = None
        self.bridge_user_buf = []
        self.bridge_tu_buf = []
        self.synth_q.put(('finish', self.talker_gen, rid, t, reason, final))

    @torch.no_grad()
    def _next_user_tick(self):
        if self.user_q:
            fr, r = self.user_q.popleft()
        else:
            fr, r = self.silence_frame, 0.0
        seg = np.asarray(fr, dtype=np.float32).reshape(1, 1, -1)
        xt = torch.from_numpy(seg).float().cuda()
        c = self.mimi_user.encode(xt)[0]          # [8, 1]
        codes = c.transpose(0, 1).cpu().numpy().astype(np.int16)[0]  # (8,)
        return codes, float(r)

    def _next_agent_tick(self, t: int):
        if t == 0:
            return np.zeros((8,), dtype=np.int16), 0.0, False
        if self.agent_fb_q:
            codes, rms = self.agent_fb_q.popleft()
            self.last_agent_frame = (codes, rms)
        elif self.talker_running and not self.dropping and self.last_agent_frame is not None:
            # Hold last real emitted frame during CosyVoice2's lookahead window
            # so we do not slam the thinker with false silence.
            codes, rms = self.last_agent_frame
        else:
            codes, rms = self.silence_agent_codes, 0.0
        return np.asarray(codes, dtype=np.int16), float(rms), True

    def step_tick(self):
        if not self.ready:
            return
        self.tick_index += 1
        t = self.tick_index - 1
        t_wall = time.perf_counter()

        # ---- audio inputs & activity --------------------------------------
        t_ue = time.perf_counter()
        uc_single, urms = self._next_user_tick()
        self.lat_userenc += time.perf_counter() - t_ue
        ac_single, arms, valid_agent = self._next_agent_tick(t)
        self.user_rms_hist.append(float(urms))
        ur = np.asarray(self.user_rms_hist, dtype=np.float32)
        uthr = max(0.03 * float(np.percentile(ur, 99)), 0.003)
        uact = int(urms > uthr)
        if arms > 0:
            self.agent_rms_hist.append(arms)
        ar = np.asarray(self.agent_rms_hist, dtype=np.float32) if self.agent_rms_hist else np.zeros(1, np.float32)
        athr = max(0.03 * float(np.percentile(ar, 99)), 0.003)
        aact = int(arms > athr) if arms > 0 else 0
        self.uact_hist.append(uact)
        self.aact_hist.append(aact)
        barge_arr = S21.takeover_latch(np.asarray(self.uact_hist),
                                       np.asarray(self.aact_hist), gap=6, lookback=2)
        barge = int(barge_arr[-1]) if len(barge_arr) else 0
        self.barge_hist.append(barge)

        # ---- discrete inputs for this tick -------------------------------
        pre_ids = []
        for tid in self.asr_queue.pop_upto(self.asr_tokens_per_tick):
            pre_ids.append(('kind1', tid))
        for _ in range(TOOL_TOKENS_PER_TICK):
            if self.tool_tokens:
                pre_ids.append(('kind2', self.tool_tokens.popleft()))
        pre_id_list = [i for _, i in pre_ids]

        # runtime state from predicted resp_ctrl / floor / previous token
        if self.prev_rc in (int(SC.RESP_START), int(SC.RESP_SPEAK)):
            self.resp_running = True
        elif self.prev_rc == int(SC.RESP_END):
            self.resp_running = False
        if self.prev_tu_is_base and self.prev_floor in (1, 2):
            state_t = 0
        elif self.resp_running and self.prev_floor in (1, 2):
            state_t = 1
        else:
            state_t = 2
        drop_t = 1 if self.dropping else 0
        echo_t = 0

        # ---- incremental thinker forward ---------------------------------
        if self.verbose and os.environ.get('STREAM_DEBUG') == '1' and t < 60:
            print(f'[stream] dbg t={t} pre={pre_id_list} floor_prev={self.prev_floor} '
                  f'asr_q={self.asr_queue.pending_count} tool_q={len(self.tool_tokens)} '
                  f'user_q={len(self.user_q)} prev_u={self.prev_u} state={state_t}',
                  file=sys.stderr, flush=True)
        t_thk = time.perf_counter()
        with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.bfloat16):
            # 80 ms derived corpus duplicates the single 80 ms Mimi frame into
            # the two legacy subframe slots for the fusion input.
            uc_think = np.stack([uc_single, uc_single], axis=0)
            ac_think = np.stack([ac_single, ac_single], axis=0)
            uc_t_t = torch.from_numpy(uc_think[None, None]).long().cuda()
            ac_t_t = torch.from_numpy(ac_think[None, None]).long().cuda()
            valid_t = torch.tensor([[bool(valid_agent)]], device='cuda')
            st_t = torch.tensor([[int(state_t)]], dtype=torch.long, device='cuda')
            dr_t = torch.tensor([[int(drop_t)]], dtype=torch.long, device='cuda')
            ec_t = torch.tensor([[int(echo_t)]], dtype=torch.long, device='cuda')
            ua_t = torch.tensor([[int(uact)]], dtype=torch.long, device='cuda')
            aa_t = torch.tensor([[int(aact)]], dtype=torch.long, device='cuda')
            bg_t = torch.tensor([[int(barge)]], dtype=torch.long, device='cuda')
            audio_emb = self.fusion(uc_t_t, ac_t_t, valid_t, st_t, dr_t, ec_t,
                                    uact=ua_t, aact=aa_t, barge=bg_t)  # [1,1,d]
            embs = []
            npre = 0
            if t == 0 and self.prefix_emb is not None and self.prefix_emb.shape[0]:
                embs.append(self.prefix_emb.unsqueeze(0))
                npre += int(self.prefix_emb.shape[0])
            if pre_id_list:
                epre = self._token_emb(pre_id_list)
                embs.append(epre.unsqueeze(0))
                npre += int(epre.shape[0])
            embs.append(audio_emb)
            self_emb = self._token_emb([int(self.prev_u)])
            embs.append(self_emb.unsqueeze(0))
            x = torch.cat(embs, dim=1) if len(embs) > 1 else embs[0]
            out = self.model.model(inputs_embeds=x, past_key_values=self.past,
                                   use_cache=True)
            self.past = out.past_key_values
            hs = out.last_hidden_state[0]
            h = hs[npre].unsqueeze(0)            # audio position
            h_self = hs[npre + 1].unsqueeze(0)   # kind4/self-text position

            floor_lg = self.heads['floor'](h)
            floor_probs_t = torch.softmax(floor_lg.float(), -1)[0]
            floor_pred = int(floor_lg.argmax(-1).item())
            rc = int(self.heads['resp_ctrl'](h).argmax(-1).item()) if 'resp_ctrl' in self.heads else int(SC.RESP_IDLE)
            tok_logits = S21.combined_logits(
                h_self + self.fusion.slot_emb[0].unsqueeze(0), self.model, self.fusion)
            tu = int(tok_logits[0].argmax(-1).item())
            floor_probs = [float(x) for x in floor_probs_t.detach().cpu().tolist()]
        self.lat_sum += time.perf_counter() - t_thk
        self.lat_n += 1

        if os.environ.get('STREAM_DEBUG') == '1' and t < 60:
            print(f'[stream-2b] dbg2 t={t} floor={floor_pred} probs={[round(x,2) for x in floor_probs]} '
                  f'rc={rc} tu={tu} '
                  f'asr_q={self.asr_queue.pending_count} tool_q={len(self.tool_tokens)} user_q={len(self.user_q)}',
                  file=sys.stderr, flush=True)
        # ---- causal takeover gate + calibrated RESPOND onset -------------
        # RESPOND is only ~3% of training frames; on cold-start turns right
        # after <tool_response> or <|user_end|> the calibrated onset sits near
        # 0.30-0.36 while silence sits at 0.00-0.02.
        if floor_pred == 0 and uact == 0 and self.prev_floor == 0 \
                and self.respond_thr > 0 and floor_probs[1] >= self.respond_thr:
            floor_pred = 1
        if floor_pred == 3 and barge == 0:
            floor_pred = 0
        # sustained yield handling (drop unplayed audio until next RESPOND)
        if floor_pred == 3:
            self.yield_run += 1
        else:
            self.yield_run = 0
        if self.yield_run >= 2 and not self.dropping:
            self.dropping = True
            self.talker_running = False
            self.blank_speaking_run = 0
            self.last_agent_frame = None
            cancelled_rid = (self.talker_response_id or self.public_response_id
                             or getattr(self, 'last_response_id', None))
            self._cancel_synth()
            self.reply_tokens = []
            self.silent_run = 0
            self.last_head_text = ''
            self.talker_response_id = None
            self.public_response_id = None
            self.emit({'op': 'stream_cancel', 'reason': 'yield', 'tick': t,
                       'response_id': cancelled_rid})
        if self.dropping and floor_pred == 1:
            self.dropping = False
        if floor_pred != self.prev_floor:
            self.emit({'op': 'stream_floor', 'floor': int(floor_pred),
                       'name': FLOORS[int(floor_pred)],
                       'probs': [round(float(x), 3) for x in floor_probs],
                       'tick': t})
        self.prev_floor = floor_pred
        self.last_floor_probs = floor_probs

        # ---- public text lane --------------------------------------------
        # While dropped after a barge-in, keep feeding prev_u to the thinker
        # state but do not publish old-response text or start a second reply.
        if not self.dropping:
            if tu < SPECIAL_TOK_START:
                if self.public_response_id is None:
                    self.public_response_id = self._new_response_id()
                rid = self.public_response_id
                self.reply_tokens.append(tu)
                self.silent_run = 0
                txt = dedup_text(self.reply_tokens, self.tok)
                self.last_head_text = txt
                if txt:
                    self.emit({'op': 'stream_text', 'text': txt, 'tick': t,
                               'response_id': rid})
            elif tu == TOK_SILENCE:
                self.silent_run += 1
                if self.silent_run >= SILENT_TIMEOUT and self.reply_tokens and not self.talker_running:
                    rid = self.public_response_id or self._new_response_id()
                    final = dedup_text(self.reply_tokens, self.tok)
                    self.emit({'op': 'stream_reply', 'text': final, 'tick': t,
                               'response_id': rid})
                    self.emit({'op': 'stream_done', 'reason': 'reply_done', 'tick': t,
                               'response_id': rid, 'text': final})
                    self.reply_tokens = []
                    self.silent_run = 0
                    self.last_head_text = ''
                    self.public_response_id = None
        # else: TEXT_BLANK or other special - hold the current stream
        self.prev_tu = tu
        self.prev_tu_is_base = bool(tu < SPECIAL_TOK_START)
        self.prev_u = tu
        self.prev_rc = rc

        # ---- bridge step + streaming CosyVoice2 --------------------------
        # Only start/keep the talker alive when the thinker emits REAL text
        # tokens (tu < SPECIAL_TOK_START). Starting/holding on <|text_blank|> +
        # self-fed fb_q creates an endless self-babbling loop on silence.
        is_text_tok = tu < SPECIAL_TOK_START
        if is_text_tok:
            self.blank_speaking_run = 0
            self.talker_idle = 0
        else:
            self.blank_speaking_run += 1
            self.talker_idle += 1
        if not self.talker_running and is_text_tok and not self.dropping:
            self.talker_running = True
            self.bridge_pos = 0
            self.bridge_cache = None
            self.bridge_user_buf = []
            self.bridge_tu_buf = []
            self.prev_em = torch.full((1, 1, TOKS_PER_TICK), self.bridge.bos_cv2_idx,
                                      dtype=torch.long, device='cuda')
            self.prev_last = torch.full((1,), self.bridge.bos_cv2_idx,
                                        dtype=torch.long, device='cuda')
            self.cv2_last_tok = -1
            self.cv2_last_age = 0
            rid = self.public_response_id
            if rid is None:
                rid = self._new_response_id()
                self.public_response_id = rid
            self.talker_response_id = rid
            self.talker_gen = self.synth_gen
            self.synth_q.put(('start', self.talker_gen, rid))
        elif self.talker_running and (
                self.blank_speaking_run >= BLANK_TIMEOUT
                or (rc == int(SC.RESP_END) and self.blank_speaking_run >= 4)):
            self._finish_talker(t, reason='resp_end' if rc == int(SC.RESP_END)
                                else 'blank_timeout')
        t_br = time.perf_counter()
        if self.talker_running and not self.dropping:
            # The uploaded 2B CV2 bridge was trained on 160 ms macro ticks
            # (2 x 80 ms user frames, 4 CV2 tokens per macro tick).  Accumulate
            # two 80 ms thinker ticks before stepping the bridge.
            self.bridge_user_buf.append(np.asarray(uc_single, dtype=np.int16).copy())
            self.bridge_tu_buf.append(int(tu))
            if len(self.bridge_user_buf) >= BRIDGE_MACRO_TICKS:
                try:
                    with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.bfloat16):
                        frames = self.bridge_user_buf[-BRIDGE_MACRO_TICKS:]
                        tus = self.bridge_tu_buf[-BRIDGE_MACRO_TICKS:]
                        base_vals = [v for v in tus if v < SPECIAL_TOK_START]
                        tu_macro = int(base_vals[-1] if base_vals else tus[-1])
                        tid_i, st_i = pred_tok_to_inputs(np.asarray([tu_macro], np.int64))
                        tid_val = int(tid_i[0]); st_val = int(st_i[0])
                        # causal last_active/age update
                        if st_val == TC.STATE_SILENCE:
                            self.cv2_last_tok = -1; self.cv2_last_age = 0
                        elif tid_val >= 0:
                            self.cv2_last_tok = tid_val; self.cv2_last_age = 0
                        elif self.cv2_last_tok >= 0:
                            self.cv2_last_age = min(MAX_TOK_AGE, self.cv2_last_age + 1)
                        h_full = h_self.view(1, 1, self.d_model).to(torch.bfloat16)
                        tid = torch.tensor([[tid_val]], dtype=torch.long, device='cuda')
                        ltid = torch.tensor([[int(self.cv2_last_tok)]], dtype=torch.long, device='cuda')
                        age = torch.tensor([[int(self.cv2_last_age)]], dtype=torch.long, device='cuda')
                        ts = torch.tensor([[st_val]], dtype=torch.long, device='cuda')
                        u_frames = np.stack(frames, axis=0)[None, None]  # [1,1,2,8]
                        u_lat = self.bridge.user_codes_to_lat(
                            torch.from_numpy(u_frames).long().cuda()).to(torch.bfloat16)
                        ht, self.bridge_cache = self.bridge.macro_forward(
                            h_full, tid, ltid, age, ts, u_lat, self.prev_em,
                            kv_caches=self.bridge_cache, pos_offset=self.bridge_pos)
                        self.bridge_pos += 1
                        tk = self.bridge.sample_tick_tokens(
                            ht[:, 0], self.prev_last, temperature=0.5, top_p=0.85, top_k=20)
                        self.prev_em = tk.unsqueeze(1)
                        self.prev_last = tk[:, -1]
                        new_toks = [int(x) for x in tk[0].tolist()]
                    self.bridge_user_buf = []
                    self.bridge_tu_buf = []
                    self.synth_q.put(('feed', self.talker_gen, self.talker_response_id,
                                      t, new_toks))
                    self.lat_br += time.perf_counter() - t_br
                except Exception as exc:
                    print('[stream-2b] bridge failed:', repr(exc), file=sys.stderr, flush=True)
                    traceback.print_exc(file=sys.stderr)
        self.lat_br += time.perf_counter() - t_br
        self.lat_tot += time.perf_counter() - t_wall
        self.lat_tick_n += 1

        # ---- periodic latency log ----------------------------------------
        if self.verbose and (t + 1) % 20 == 0:
            n = max(1, self.lat_n)
            m = max(1, self.lat_tick_n)
            print(f'[stream] tick={t+1} thk={self.lat_sum/n*1000:.1f}ms '
                  f'macro={self.lat_macro/m*1000:.1f}ms synth={self.lat_synth/m*1000:.1f}ms '
                  f'enc={self.lat_enc/m*1000:.1f}ms uenc={self.lat_userenc/m*1000:.1f}ms '
                  f'tot={self.lat_tot/m*1000:.1f}ms '
                  f'floor={FLOORS[floor_pred]} tu={tu} barge={barge} '
                  f'uact={uact} state={state_t} user_q={len(self.user_q)} fb_q={len(self.agent_fb_q)} '
                  f'asr_q={self.asr_queue.pending_count} tool_q={len(self.tool_tokens)}',
                  file=sys.stderr, flush=True)
            self.lat_sum = 0.0; self.lat_n = 0
            self.lat_br = 0.0; self.lat_enc = 0.0; self.lat_tot = 0.0; self.lat_tick_n = 0
            self.lat_macro = 0.0; self.lat_synth = 0.0; self.lat_userenc = 0.0
        if self.verbose and t % 10 == 0:
            dt = (time.perf_counter() - t_wall) * 1000
            if dt > 220:
                print(f'[stream] SLOW tick {t} {dt:.0f}ms', file=sys.stderr, flush=True)

    def route(self, text: str, system: str | None = None,
              tools: list | None = None, max_new: int = 128,
              cancel_token: int | None = None) -> dict:
        """Unforced LoRA-off native XML routing burst on the SAME s37 Qwen model.

        Zero extra VRAM; runs under `self.gpu_lock` so it never collides with
        the persistent duplex KV cache. `cancel_token` is the Stop generation
        captured when the command arrived; abort between forward calls so Stop
        never waits for the rest of a 128-token burst.
        """
        user_txt = str(text or '').strip()
        if cancel_token is None:
            cancel_token = int(getattr(self, 'stop_seq', 0))
        empty = {'op': 'route_result', 'tool_calls': [], 'text': '',
                 'ttft_ms': 0.0, 'total_ms': 0.0, 'tokens': 0}
        if getattr(self, 'stop_seq', 0) != cancel_token:
            return {**empty, 'aborted': True}
        import re
        import duplex_xml_call_5090 as XML
        if not user_txt:
            return empty
        sys_txt = self.personality if system is None else system
        tl = self.all_tools if tools is None else tools
        try:
            import duplex_prefix_only_5090 as PFX
            pfx = list(PFX.render_prefix(self.tok, sys_txt, tl))
            pfx = list(S21.strip_forced_tool(np.asarray(pfx, np.int64), self.tok))
        except Exception:
            pfx = list(self.prefix_ids)
        tail = (f'<|im_start|>user\n{user_txt}<|im_end|>\n'
                f'<|im_start|>assistant\n<think>\n\n</think>\n\n')
        tail_ids = self.tok(tail, add_special_tokens=False)['input_ids']
        ids = torch.tensor([pfx + tail_ids], dtype=torch.long, device='cuda')
        im_end = int(self.tok.convert_tokens_to_ids('<|im_end|>'))
        t0 = time.perf_counter()
        ttft_ms = 0.0
        gen = []
        aborted = False
        with self.gpu_lock:
            if getattr(self, 'stop_seq', 0) != cancel_token:
                return {**empty, 'aborted': True}
            XML.set_lora_enabled(self.model, False)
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
                        if getattr(self, 'stop_seq', 0) != cancel_token:
                            aborted = True
                            break
                        if gen[-1] == im_end:
                            break
                        e = self.model.model.embed_tokens(nxt)
                        out = self.model.model(inputs_embeds=e, past_key_values=past, use_cache=True)
                        past = out.past_key_values
                        logits = self.model.lm_head(out.last_hidden_state[:, -1:])
                        nxt = logits.argmax(-1)
                        gen.append(int(nxt.item()))
            finally:
                XML.set_lora_enabled(self.model, True)
        total_ms = (time.perf_counter() - t0) * 1000.0
        if aborted or getattr(self, 'stop_seq', 0) != cancel_token:
            return {**empty, 'aborted': True, 'ttft_ms': round(ttft_ms, 1),
                    'total_ms': round(total_ms, 1), 'tokens': len(gen)}
        raw = self.tok.decode(gen, skip_special_tokens=False).replace('<|im_end|>', '').strip()
        blocks = re.findall(r'<tool_call>\s*(.*?)\s*</tool_call>', raw, flags=re.S)
        tool_calls = []
        for blk in blocks:
            parsed = XML.parse_tool_call(blk)
            if parsed:
                tool_calls.append(parsed)
        if not tool_calls and '<function=' in raw:
            parsed = XML.parse_tool_call(raw)
            if parsed:
                tool_calls.append(parsed)
        return {
            'op': 'route_result',
            'tool_calls': tool_calls,
            'text': '' if tool_calls else raw,
            'ttft_ms': round(ttft_ms, 1),
            'total_ms': round(total_ms, 1),
            'tokens': len(gen),
        }

    def close(self):
        self.stop_flag.set()
        self.synth_q.put(None)
        if getattr(self, 'synth_thread', None) is not None:
            self.synth_thread.join(timeout=2.0)
        for ctx in (getattr(self, '_enc_user_ctx', None), getattr(self, '_enc_agent_ctx', None)):
            if ctx is not None:
                try:
                    ctx.__exit__(None, None, None)
                except Exception:
                    pass

    # ------------------------------------------------------------ threads
    def run_ticker(self):
        next_t = time.monotonic()
        while not self.stop_flag.is_set():
            now = time.monotonic()
            if now < next_t:
                time.sleep(min(0.01, next_t - now))
                continue
            try:
                with self.gpu_lock:
                    self.step_tick()
            except Exception:
                traceback.print_exc(file=sys.stderr)
            next_t += max(0.0, self.tick_s)
            if time.monotonic() - next_t > 1.0:
                next_t = time.monotonic() + max(0.0, self.tick_s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default=DEFAULT_CKPT)
    ap.add_argument('--bridge-ckpt', default=DEFAULT_BRIDGE)
    ap.add_argument('--model', default=DEFAULT_MODEL,
                    help='Qwen backbone directory matching --ckpt')
    ap.add_argument('--tok-table', default='',
                    help='frozen token embedding table matching the backbone dimension')
    ap.add_argument('--lora-layers', type=int, default=24)
    ap.add_argument('--lora-r', type=int, default=64)
    ap.add_argument('--lora-alpha', type=int, default=128)
    ap.add_argument('--hop-tok', type=int, default=12)
    ap.add_argument('--steps', type=int, default=4)
    ap.add_argument('--ctx-toks', type=int, default=50)
    ap.add_argument('--tick-s', type=float, default=TICK_S)
    ap.add_argument('--respond-thr', type=float, default=0.28)
    ap.add_argument('--asr-tokens-per-tick', type=int, default=2,
                    help='max queued ASR tokens drained per 80 ms tick')
    ap.add_argument('--prefix-npy', default=os.environ.get('AIDEN_PREFIX_NPY', ''),
                    help='optional .npy of prefix token ids (persona + tool schemas)')
    ap.add_argument('--no-ticker', action='store_true')
    ap.add_argument('--selftest-wav', default=None)
    ap.add_argument('--selftest-seconds', type=float, default=0.0)
    ap.add_argument('--selftest-words', default='')
    ap.add_argument('--selftest-auto-tool', action='store_true')
    args = ap.parse_args()

    rt = StreamRuntime(
        ckpt=args.ckpt, bridge_ckpt=args.bridge_ckpt,
        lora_layers=args.lora_layers, lora_r=args.lora_r, lora_alpha=args.lora_alpha,
        hop_tok=args.hop_tok, n_timesteps=args.steps, ctx_toks=args.ctx_toks,
        tick_s=args.tick_s, respond_thr=args.respond_thr,
        asr_tokens_per_tick=args.asr_tokens_per_tick,
        model_path=args.model, tok_table_path=args.tok_table,
        prefix_npy=args.prefix_npy)

    if args.selftest_wav:
        # offline/ptt replay through the exact same tick loop: feed PCM in 32 ms
        # chunks according to the configured tick clock, then let it run a tail.
        import wave
        with wave.open(args.selftest_wav, 'rb') as w:
            sr = w.getframerate(); ch = w.getnchannels()
            x = np.frombuffer(w.readframes(w.getnframes()), dtype='<i2').astype(np.float32) / 32768.0
            if ch > 1:
                x = x.reshape(-1, ch).mean(1)
            if sr != 16000:
                x = resample_pcm(x, 16000, sr)
        pcm16 = np.clip(np.rint(x * 32767), -32768, 32767).astype('<i2')
        rt.user_rate = 16000
        runner = threading.Thread(target=rt.run_ticker, daemon=True)
        runner.start()
        tail = args.selftest_seconds if args.selftest_seconds > 0 else 10.0
        total_s = len(pcm16) / 16000.0 + tail
        t0 = time.monotonic()
        pos = 0
        words_sent = False
        tool_sent = False
        while time.monotonic() - t0 < total_s:
            elapsed = time.monotonic() - t0
            if args.selftest_words and not words_sent and elapsed >= 0.8:
                rt.queue_words(args.selftest_words.split())
                words_sent = True
            if args.selftest_auto_tool and not tool_sent and elapsed >= 4.6:
                rt.queue_tool_result({
                    'name': 'get_weather',
                    'args': {'city': 'Brussels', 'date': 'on Sunday'},
                    'result': {'status': 'ok', 'city': 'Brussels', 'date': 'on Sunday',
                               'condition': 'partly cloudy', 'temperature_c': 21,
                               'precipitation_chance_percent': 40, 'wind_kph': 14},
                })
                tool_sent = True
            target = int((time.monotonic() - t0) * 16000) * 2
            if target > pos:
                b = pcm16.tobytes()[pos:min(target, len(pcm16) * 2)]
                if b:
                    rt.push_user_pcm(b)
                    pos += len(b)
            time.sleep(0.016)
        rt.stop_flag.set()
        runner.join(timeout=2)
        print(json.dumps(rt.request_state()), flush=True)
        return

    if not args.no_ticker:
        threading.Thread(target=rt.run_ticker, daemon=True).start()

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
            if msg.get('role', 'user') == 'user':
                try:
                    rt.push_user_pcm(base64.b64decode(msg['pcm']))
                except Exception as exc:
                    print('[stream] audio decode failed:', repr(exc), file=sys.stderr, flush=True)
        elif op == 'rate':
            if msg.get('role', 'user') == 'user':
                rt.user_rate = int(msg.get('rate', 16000))
            rt.emit({'op': 'rate_ok', 'role': msg.get('role')})
        elif op == 'words':
            if os.environ.get('STREAM_DEBUG') == '1':
                print(f'[stream] recv words={msg.get("words")} start={msg.get("start", True)} '
                      f'end={msg.get("end", True)} tick={rt.tick_index}',
                      file=sys.stderr, flush=True)
            rt.queue_words(msg.get('words') or [],
                           start=bool(msg.get('start', True)),
                           end=bool(msg.get('end', True)),
                           text=msg.get('text'), rev=msg.get('rev'))
        elif op == 'words_final':
            rt.queue_words_final(msg.get('words') or [], text=msg.get('text'),
                                 end=bool(msg.get('end', True)),
                                 rev=msg.get('rev'),
                                 start=bool(msg.get('start', True)))
        elif op == 'text':
            text = str(msg.get('text', '')).strip()
            if text:
                rt.queue_words(text.split())
                rt.emit({'op': 'user_text', 'text': text})
        elif op == 'tool_result':
            rt.queue_tool_result(msg.get('tool') or {})
        elif op == 'route':
            # Route on a helper thread so stdin keeps consuming microphone and
            # Stop. GPU execution still serializes on gpu_lock, but Stop bumps
            # stop_seq immediately so the decode loop aborts between tokens.
            cancel_token = int(getattr(rt, 'stop_seq', 0))

            def _run_route(rm=msg, cancel_token=cancel_token):
                rid_req = rm.get('id')
                try:
                    res = rt.route(text=rm.get('text') or '',
                                   system=rm.get('system'),
                                   tools=rm.get('tools'),
                                   max_new=int(rm.get('max_new', 128)),
                                   cancel_token=cancel_token)
                except Exception as exc:
                    print('[stream] route failed:', repr(exc), file=sys.stderr, flush=True)
                    res = {'op': 'route_result', 'tool_calls': [], 'text': '',
                           'ttft_ms': 0.0, 'total_ms': 0.0, 'error': str(exc)[:200]}
                res['id'] = rid_req
                rt.emit(res)
            threading.Thread(target=_run_route, daemon=True).start()
        elif op == 'eval':
            st = rt.request_state()
            st['id'] = msg.get('id')
            rt.emit(st)
        elif op == 'stop':
            # Visible to an in-flight route before we wait for its current
            # forward pass to release gpu_lock.
            rt.stop_seq = int(getattr(rt, 'stop_seq', 0)) + 1
            with rt.gpu_lock:
                cancelled_rid = (rt.talker_response_id or rt.public_response_id
                                 or getattr(rt, 'last_response_id', None))
                rt._cancel_synth()
                rt.asr_queue.clear()
                rt.talker_running = False
                rt.blank_speaking_run = 0
                rt.last_agent_frame = None
                rt.dropping = False
                rt.yield_run = 0
                rt.reply_tokens = []
                rt.silent_run = 0
                rt.last_head_text = ''
                rt.talker_response_id = None
                rt.public_response_id = None
                # Emit under the lock so a ticker cannot open a new response
                # before the controller receives the Stop acknowledgement.
                rt.emit({'op': 'stop_ok', 'response_id': cancelled_rid,
                         'stop_id': msg.get('stop_id')})
        elif op == 'reset':
            # Reset races with an in-flight tick otherwise: the ticker could
            # publish its old KV cache / mimi state after the reset and the new
            # session would silently attend to the previous history.
            rt.stop_seq = int(getattr(rt, 'stop_seq', 0)) + 1
            with rt.gpu_lock:
                rt._reset_state()
                try:
                    rt.mimi_user.reset_streaming()
                    rt.mimi_agent.reset_streaming()
                except Exception:
                    pass
            rt.emit({'op': 'reset_ok'})
        elif op == 'bye':
            break
    rt.close()


if __name__ == '__main__':
    main()
