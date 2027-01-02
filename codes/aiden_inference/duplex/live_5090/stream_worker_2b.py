"""2B 80 ms duplex-only worker: Qwen3.5-2B thinker; speech runs in speech_worker.py.

Two voices can speak the thinker's reply (AIDEN_SPEECH_BACKEND):
  qwen3tts    the thinker's text, spoken by Qwen3-TTS "Aiden" (bridge not loaded)
  cosyvoice2  PrimeCV2BridgeV3 tokens, spoken by CosyVoice2 (the original path)
Either way the audio comes back through Mimi so the thinker hears itself.

Original notes (4B, 160 ms) follow.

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
import gc
import json
import math
import os
import re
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

import harness
from base_answer import BaseAnswer, clean
from kv_cache import fork
from rt_sync import FairLock, Gaps
from speech_client import SpeechClient, TextChunker, VoicePace
from step_trace import StepTrace
from transcript_stream import ASRTokenQueue, words_text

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
RATE = 24000
FRAME = 1920                 # 80 ms @ 24 kHz
TICK = 1                     # 80 ms tick (2B duplex-only profile)
TICK_S = TICK * FRAME / RATE
BLANK_TIMEOUT = 16           # 1.28 s at 80 ms (wall-clock match to 8x160 ms)
SILENT_TIMEOUT = 16
TOOL_TOKENS_PER_TICK = 2
WIRE_CHUNK = int(0.48 * RATE)   # audio is sent to the browser in pieces of at most 480 ms
REPLY_PAUSE_TICKS = 12       # an answer may pause this long (1 s) between two sentences
BASE_RESERVE = 24            # base model: this many unread tokens are enough for now
LOOP_TOKENS = 6              # this many tokens said before in the same answer = a loop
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


_PIECES: dict[int, str] = {}


def dedup_text(ids: list[int], tok) -> str:
    """Decode committed speech tokens; repeats are decoded exactly as emitted.

    The thinker writes no separate space token, so a number or a new sentence sticks to
    the word before it ("at15 degrees", "per hourIt is"). The space is put back here,
    for the page and for the voice.
    """
    groups: list[list[int]] = [[]]
    prev = ''
    for v in ids:
        v = int(v)
        if not 0 <= v < SPECIAL_TOK_START:
            continue
        piece = _PIECES.get(v)
        if piece is None:
            piece = _PIECES[v] = tok.decode([v], skip_special_tokens=True)
        number = prev[-1:].isalpha() and piece[:1].isdigit()
        sentence = prev[-1:].islower() and piece[:1].isupper() and (piece[1:2].islower() or len(piece) == 1)
        if number or sentence:
            groups.append([])
        groups[-1].append(v)
        prev = piece
    return ' '.join(tok.decode(g, skip_special_tokens=True) for g in groups).strip()


class StreamRuntime:
    def __init__(self, ckpt: str = DEFAULT_CKPT, bridge_ckpt: str = DEFAULT_BRIDGE,
                 lora_layers: int = 24, lora_r: int = 64, lora_alpha: int = 128,
                 hop_tok: int = 12, n_timesteps: int = 4, ctx_toks: int = 50,
                 tick_s: float = TICK_S, respond_thr: float = 0.28,
                 verbose: bool = True, asr_tokens_per_tick: int = 2,
                 model_path: str = DEFAULT_MODEL, tok_table_path: str = '',
                 prefix_npy: str = '', speech_backend: str = 'cosyvoice2',
                 speech_python: str = ''):
        t0 = time.time()
        self._real_stdout = sys.stdout
        sys.stdout = sys.stderr          # keep JSONL stdout clean during model loads
        self.tick_s = float(tick_s)
        self.respond_thr = float(respond_thr)
        self.verbose = verbose
        self.asr_tokens_per_tick = max(1, int(asr_tokens_per_tick))
        self.out_lock = threading.Lock()
        # Ticks, Stop, reset and tool routing share the thinker, in arrival order.
        self.gpu_lock = FairLock()
        # Guards everything the speech reader thread touches. Order: gpu_lock, sp_lock.
        self.sp_lock = threading.RLock()
        self.lora_on = [True]
        self.stats = deque(maxlen=1500)      # tick times, 2 minutes
        self.late_ticks = self.user_dropped = 0
        # Seconds of speech the thinker may be ahead of what is heard; 0 = no limit.
        # When is the next piece of speech asked for? "measured": in time for how long it takes,
        # see VoicePace. "fixed": when 1 s is left, with a length of 0.32 s per word.
        self.speech_pacing = os.environ.get('AIDEN_SPEECH_PACING', '').strip() or (
            'measured' if os.environ.get('AIDEN_ANSWER_BACKEND', '').strip() == 'base' else 'fixed')
        if self.speech_pacing not in ('measured', 'fixed'):
            raise ValueError(f'AIDEN_SPEECH_PACING must be measured or fixed, not {self.speech_pacing!r}')
        self.pace = VoicePace() if self.speech_pacing == 'measured' else None
        self.max_ahead_s = float(os.environ.get('AIDEN_MAX_AHEAD_S', '').strip() or (4.5 if self.pace else 2.5))
        self.stop_loops = os.environ.get('AIDEN_STOP_LOOPS', '1') != '0'
        # Speak only when something was asked, and only after it has been read completely.
        self.wait_for_question = os.environ.get('AIDEN_WAIT_FOR_QUESTION', '1') != '0'
        self.stop_rewind = os.environ.get('AIDEN_STOP_REWIND', '1') != '0'
        self.no_adjacent_repeats = os.environ.get('AIDEN_ADJACENT_REPEATS', 'block') != 'allow'
        # Who writes the answers: the thinker itself, or the same model without its LoRA.
        self.answer_backend = os.environ.get('AIDEN_ANSWER_BACKEND', '').strip() or 'thinker'
        if self.answer_backend not in ('thinker', 'base'):
            raise ValueError(f'AIDEN_ANSWER_BACKEND must be thinker or base, not {self.answer_backend!r}')
        if self.answer_backend == 'base' and speech_backend != 'qwen3tts':
            raise ValueError('AIDEN_ANSWER_BACKEND=base needs AIDEN_SPEECH_BACKEND=qwen3tts: the '
                             'CosyVoice2 bridge speaks from the hidden states of the thinker\'s own words')
        # Answer anyway this long after a question if the thinker never decides to; 0 = never.
        self.answer_timeout_s = float(os.environ.get('AIDEN_ANSWER_TIMEOUT_S', '1.5'))
        self.writer = None
        # How the base model waits for the GPU and for its turn, see rt_sync.Gaps.
        self.base_sync = os.environ.get('AIDEN_BASE_SYNC', '').strip() or 'events'
        self.base_wake = os.environ.get('AIDEN_BASE_WAKE', '').strip() or 'signal'
        if self.base_sync not in ('events', 'layer') or self.base_wake not in ('signal', 'poll'):
            raise ValueError('AIDEN_BASE_SYNC must be events or layer, AIDEN_BASE_WAKE signal or poll')
        self.gaps = Gaps(self.gpu_lock, self.tick_s, **self.gap_settings(self.base_sync, self.base_wake))
        self.trace = StepTrace(self.tick_s) if os.environ.get('AIDEN_STEP_TRACE', '1') != '0' else None
        self.step_parts = {}
        self.voice_speed = deque(maxlen=200)     # (ms of work, seconds of speech) of each piece
        self.voice_ticks, self.in_pause = {'speech': 0, 'silent': 0, 'pauses': 0, 'holes': 0}, False
        self.piece_open = False                 # a piece has begun to arrive and is not complete
        # Steps while an answer is written or spoken: (own time, due time to end), 10 minutes.
        self.answering = deque(maxlen=7500)
        self.starts = {'thinker': 0, 'timeout': 0}
        if speech_backend not in ('qwen3tts', 'cosyvoice2'):
            raise ValueError(f'unknown speech backend {speech_backend!r}')
        self.speech_backend = speech_backend
        self.feedback_policy = os.environ.get('AIDEN_FEEDBACK_POLICY', '') or (
            'activity' if speech_backend == 'qwen3tts' else 'sound')
        # Started first: it loads in parallel with the thinker.
        self.synth_gen = 0
        # A piece is played while the rest of it is made; off with the thinker's own answers.
        base = os.environ.get('AIDEN_ANSWER_BACKEND', '').strip() == 'base'
        self.speech = SpeechClient(speech_backend, speech_python or sys.executable, self._on_speech,
                                   settings={'AIDEN_SPEECH_STREAM': '1' if base else '0'})
        self.stop_flag = threading.Event()
        self.gaps.stopped = self.stop_flag.is_set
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
        self.tool_end_id = int(self.tok.convert_tokens_to_ids('</tool_response>'))
        self.WEB_SEARCH_SCHEMA = None

        # ---------------- prefix (persona + tool schemas) ------------------
        # Keep the duplex stream prefix EXACTLY in-distribution (the 3 corpus
        # tools, matching training window lengths 238..625). `web_search` is
        # handled by the harness router + LoRA-off `route` op on the same model.
        self.all_tools = []
        self.personality = ''
        self.prefix_ids = []
        if prefix_npy and os.path.exists(prefix_npy):
            self.prefix_ids = self._with_date([int(x) for x in np.load(prefix_npy).reshape(-1)])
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
        self._lora_scale = lora_alpha / lora_r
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
        self.lora_report = self._merge_lora()
        print(f'[stream-2b] thinker loaded step={ck.get("step")} d={d_model} lora_r={lora_r} prefix={len(self.prefix_ids)}',
              file=sys.stderr, flush=True)

        # ---------------- voice --------------------------------------------
        self.bridge = None
        if self.speech_backend == 'cosyvoice2':
            self._load_bridge(bridge_ckpt, tok_table_path, d_model, C)
        self.chunker = TextChunker(pace=self.pace)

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
        # One encoder with two rows: what the user says and what Aiden's speaker plays.
        # Both advance every tick, so Aiden's own voice is encoded continuously
        # (silence included), as in the training recordings, for the cost of one call.
        self.mimi = _load_mimi(8)
        self._mimi_ctx = self.mimi.streaming(2)
        self._mimi_ctx.__enter__()
        self.mimi.reset_streaming()
        print('[stream] Mimi encoders loaded', file=sys.stderr, flush=True)

        # ---------------- streaming state ----------------------------------
        self.response_seq = 0
        self.outstanding = {}            # response id -> True until its last audio arrived
        self.deferred = deque()          # events of later responses, held back in order
        if self.answer_backend == 'base':
            self.writer = BaseAnswer(self.model, self.tok, self.lora_on, self._router_prefix(), self.emit)
            self.writer.prepare()
        self._reset_state()
        self._warm_up()
        self.speech.wait_ready(float(os.environ.get('AIDEN_SPEECH_START_S', '240')))
        if os.environ.get('AIDEN_GC_FREEZE', '1') != '0':
            # Python looks through every object it knows when it cleans up, also through those of
            # the loaded models: 178 and 194 ms on the RTX 5090 pod, in the middle of a step.
            # What exists now is never freed, so it is left out from here on.
            gc.collect()
            gc.freeze()
        self.ready = True
        self.load_s = time.time() - t0
        print(f'[stream] READY load_s={self.load_s:.1f}', file=sys.stderr, flush=True)
        sys.stdout = self._real_stdout
        self.emit({'op': 'ready', 'step': ck.get('step'),
                   'load_s': round(self.load_s, 1), 'profile': '2b_80ms',
                   'native_tools': False, 'answers': self.answer_backend, 'speech': self.speech.info,
                   'lora': self.lora_report})

    def _load_bridge(self, bridge_ckpt, tok_table_path, d_model, C):
        bck = torch.load(bridge_ckpt, map_location='cuda')
        ba = bck.get('args', {}) if isinstance(bck, dict) else {}
        tok_pt = tok_table_path or (DEFAULT_TOK_TABLE_2048 if d_model == 2048 else FULL_TOK_PATH)
        tok_table = torch.load(tok_pt, map_location='cpu')['emb']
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
        print(f'[stream] bridge loaded step={bck.get("step")} d_hid={d_model} tok_table={tok_pt}',
              file=sys.stderr, flush=True)

    def _with_date(self, ids):
        """The stored prompt says "Today is 2026-11-21". Put in today's date.

        Digits are single tokens, so the prompt keeps its exact length and every other
        token. AIDEN_PREFIX_DATE=keep leaves it alone; YYYY-MM-DD sets a fixed date.
        """
        want = os.environ.get('AIDEN_PREFIX_DATE', 'auto').strip()
        if want == 'keep':
            return ids
        new = time.strftime('%Y-%m-%d') if want in ('', 'auto') else want
        m = re.search(r'Today is (\d{4}-\d{2}-\d{2})', self.tok.decode(ids))
        if not m or not re.fullmatch(r'\d{4}-\d{2}-\d{2}', new):
            return ids
        a = self.tok(m[1], add_special_tokens=False)['input_ids']
        b = self.tok(new, add_special_tokens=False)['input_ids']
        at = [i for i in range(len(ids) - len(a) + 1) if ids[i:i + len(a)] == a]
        if len(a) != len(b) or len(at) != 1:
            print('[stream-2b] date not replaced in the prompt', file=sys.stderr, flush=True)
            return ids
        print(f'[stream-2b] prompt date {m[1]} -> {new}', file=sys.stderr, flush=True)
        return ids[:at[0]] + b + ids[at[0] + len(a):]

    @torch.no_grad()
    def _merge_lora(self):
        """Fold the LoRA into a second copy of each weight; keep the original for routing.

        Unmerged, every one of the 186 wrapped layers does two extra matrix products per
        step. The original weight stays because tool routing runs with the LoRA off.
        Costs about 2.7 GB. The result is checked on the prompt; if it changes the
        model's choices, the unmerged path stays. AIDEN_MERGE_LORA=0 turns it off.
        The LM head (one layer, 248k rows) stays unmerged: merging it costs 1 GB more.
        """
        import torch.nn.functional as F
        on = self.lora_on
        mods = [(n, m) for n, m in self.model.named_modules()
                if m.__class__.__name__ == 'LoRALinear']

        def plain(m):
            scale = self._lora_scale
            return lambda x: (m.base(x) + (x @ m.A.t() @ m.B.t()) * scale) if on[0] else m.base(x)

        for _, m in mods:
            m.forward = plain(m)
        want = os.environ.get('AIDEN_MERGE_LORA', '1') != '0'
        rep = {'layers': len(mods), 'merged': 0}
        if not want or not self.prefix_ids:
            return rep

        def probe():
            emb = self.model.model.embed_tokens(torch.tensor([self.prefix_ids], device='cuda'))
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                hs = self.model.model(inputs_embeds=emb, use_cache=False).last_hidden_state[0]
                return S21.combined_logits(hs, self.model, self.fusion).argmax(-1)

        before = probe()
        try:
            for name, m in mods:
                if name == 'lm_head':
                    continue
                w = m.base.weight
                full = (w.float() + self._lora_scale * (m.B.float() @ m.A.float())).to(w.dtype)
                m.forward = (lambda x, m=m, full=full:
                             F.linear(x, full if on[0] else m.base.weight, m.base.bias))
                rep['merged'] += 1
            rep['same_choice'] = round(float((probe() == before).float().mean()), 4)
        except torch.cuda.OutOfMemoryError:
            rep['same_choice'] = 0.0
            rep['note'] = 'not enough GPU memory'
        if rep['same_choice'] < 0.95:
            for _, m in mods:
                m.forward = plain(m)
            rep['merged'] = 0
        torch.cuda.empty_cache()
        print('[stream-2b] LoRA', json.dumps(rep), file=sys.stderr, flush=True)
        return rep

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

    def _warm_up(self):
        """Run a few steps before going live, so the first real ones are not the slow ones."""
        self.ready, emit = True, self.emit
        self.emit = lambda obj: None
        try:
            for _ in range(8):
                self.step_tick()
        finally:
            self.emit, self.ready = emit, False
        self.mimi.reset_streaming()
        self._reset_state()
        self.stats.clear()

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
        self.agent_fb_q = deque()        # Aiden's audio, 80 ms frames, not heard yet
        self.reply_s_pending = 0.0       # speech requested but not received yet (estimate)
        self.speech_failed = None
        self.talker_started = {}         # response id -> time the thinker began it
        self.agent_rms_hist = deque(maxlen=125 * TICK)
        self.silence_user_codes = np.zeros(8, dtype=np.int16)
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
        self._reset_bridge()
        self.talker_running = False
        self.talker_idle = 0
        self.blank_speaking_run = 0
        self.talker_gen = 0
        self.talker_response_id = None
        self.public_response_id = None
        self.asr_queue = ASRTokenQueue(self._tokenize_asr, self.user_start_id,
                                       self.user_end_id)
        self.turn_words = []             # word tokens since the last new input
        self.loop_hold = self.paced = False
        self.armed = False               # a complete question or tool result waits for its answer
        self.cut_short = False           # say nothing before a new RESPOND decision
        self.unfinished = False          # the memory ends in an interrupted sentence
        self.before_question = None      # restore point of the memory, for Stop
        self.reply_pause = 0             # ticks left in which the last answer may go on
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
        self.lat_userenc = 0.0
        self._agent_pcm_rem = np.zeros((0,), dtype=np.float32)
        self.chunker.reset()
        self.go = False                  # base backend: the current question may be answered
        self.armed_tick = 0
        self.next_question = None        # asked while an answer was being spoken
        if self.writer is not None:
            self.writer.reset()
        self._cancel_synth()

    def _reset_bridge(self):
        self.bridge_cache = None
        self.bridge_pos = 0
        self.bridge_user_buf = []
        self.bridge_last = (self.blank_id, None)
        self.bridge_words = deque()      # (token, hidden state of the same tick), oldest first
        self.cv2_last_tok = -1
        self.cv2_last_age = 0
        if self.bridge is not None:
            bos = self.bridge.bos_cv2_idx
            self.prev_em = torch.full((1, 1, TOKS_PER_TICK), bos, dtype=torch.long, device='cuda')
            self.prev_last = torch.full((1,), bos, dtype=torch.long, device='cuda')

    # ------------------------------------------------------------ speech process
    def _cancel_synth(self):
        """Abandon all speech that was requested, received or not yet heard."""
        with self.sp_lock:
            self.synth_gen += 1
            self.speech.send({'op': 'cancel', 'gen': self.synth_gen})
            self.outstanding.clear()
            self.deferred.clear()
            self.talker_started.clear()
            self.agent_fb_q.clear()
            self._agent_pcm_rem = np.zeros((0,), dtype=np.float32)
            self.piece_open = False
            self.reply_s_pending = 0.0
            if self.pace is not None:
                self.pace.waiting.clear()

    def _emit_response(self, rid, obj):
        """Send a response event, but never before an older response has finished.

        The server drops everything from a response as soon as a newer one appears, so
        early text of the next reply would cut off the end of the current one.
        """
        with self.sp_lock:
            if any(r < rid for r in self.outstanding):
                self.deferred.append((rid, obj))
            else:
                self.emit(obj)

    def _close_response(self, rid):
        """`rid` is complete (sp_lock held): release events that waited for it."""
        self.outstanding.pop(rid, None)
        self.talker_started.pop(rid, None)
        while self.deferred and not any(r < self.deferred[0][0] for r in self.outstanding):
            self.emit(self.deferred.popleft()[1])

    def _on_speech(self, msg):
        """Runs on the speech reader thread; must stay short and never take gpu_lock."""
        op, rid = msg.get('op'), msg.get('rid')
        with self.sp_lock:
            if op == 'dead':
                for rid in list(self.outstanding):
                    self._speech_error(rid, 'the speech process stopped')
                return
            if msg.get('gen') != self.synth_gen or rid not in self.outstanding:
                return                                   # cancelled meanwhile
            if op == 'audio':
                pcm16 = np.frombuffer(base64.b64decode(msg['b64']), dtype='<i2')
                self._receive_audio(pcm16, rid, msg)
            elif op == 'done':
                if len(self._agent_pcm_rem):             # the last, partly filled frame
                    pad = np.zeros(FRAME, dtype=np.float32)
                    pad[:len(self._agent_pcm_rem)] = self._agent_pcm_rem
                    self.agent_fb_q.append(pad)
                    self._agent_pcm_rem = np.zeros((0,), dtype=np.float32)
                self._nothing_pending(rid)
                end = self.outstanding[rid]
                if end.get('text'):
                    self.emit({'op': 'stream_reply', 'text': end['text'], 'tick': end['tick'],
                               'response_id': rid})
                self.emit({'op': 'stream_done', 'reason': end.get('reason') or 'done',
                           'tick': end['tick'], 'response_id': rid, 'text': end.get('text') or ''})
                self._close_response(rid)
            elif op == 'error':
                self._speech_error(rid, str(msg.get('message') or ''))

    def _nothing_pending(self, rid):
        """No more audio will come for `rid` (sp_lock held). The next answer may have begun."""
        self.piece_open = False
        if self.pace is not None:
            self.pace.forget(rid)
        self.reply_s_pending = self.pace.pending_s() if self.pace is not None else 0.0

    def _receive_audio(self, pcm16, rid, msg):
        now, key = time.monotonic(), (rid, msg.get('n'))
        part, end = int(msg.get('part') or 1), bool(msg.get('end')) or not msg.get('part')
        seconds = float(msg.get('total') or len(pcm16) / RATE)       # at its end: of the whole piece
        self.piece_open = not end
        if part == 1:                                                # a piece becomes audible
            guess = next((w[1] for w in self.pace.waiting if w[0] == key), None) if self.pace else None
            self.piece = (key, guess, msg.get('ms'), len(self.agent_fb_q) * TICK_S)
        if self.verbose and self.speech_backend == 'qwen3tts' and end:
            _key, guess, first_ms, left = self.piece
            print(f'[stream] piece rid={rid} n={msg.get("n")} dur={seconds:.3f} '
                  f'guess={"-" if guess is None else round(guess, 2)} ms={msg.get("ms")} left={left:.2f}s'
                  + (f' first={first_ms} parts={part} diff={msg.get("diff")}' if msg.get('part') else ''),
                  file=sys.stderr, flush=True)
        if msg.get('ms') and msg.get('dur') and end:
            self.voice_speed.append((float(msg['ms']), seconds))
        t0 = self.talker_started.pop(rid, None)
        if t0 is not None:
            print(f'[stream] first_audio rid={rid} ms={(now - t0) * 1000:.0f} '
                  f'synth_ms={msg.get("ms")} dur={msg.get("dur")}', file=sys.stderr, flush=True)
        if self.pace is not None:
            # By piece: an estimate that was wrong does not stay in the count.
            if end:
                self.pace.arrived(key, seconds, float(msg.get('ms') or 0) / 1000, now)
            else:
                self.pace.partly(key, seconds, now)
            self.reply_s_pending = self.pace.pending_s()
        else:
            self.reply_s_pending = max(0.0, self.reply_s_pending - len(pcm16) / RATE)
        for i in range(0, len(pcm16), WIRE_CHUNK):
            part = pcm16[i:i + WIRE_CHUNK]
            self.seq += 1
            self.emit({'op': 'stream_audio', 'seq': self.seq, 'tick': msg.get('tick'),
                       'response_id': rid, 'dur': round(len(part) / RATE, 3),
                       'b64': base64.b64encode(part.tobytes()).decode('ascii')})
        # The same samples, one 80 ms frame per tick, are what the thinker hears.
        x = np.concatenate([self._agent_pcm_rem, pcm16.astype(np.float32) / 32768.0])
        n = (len(x) // FRAME) * FRAME
        self.agent_fb_q.extend(x[:n].reshape(-1, FRAME))
        self._agent_pcm_rem = x[n:].copy()

    def _speech_error(self, rid, message):
        tick = int(self.tick_index)
        self.speech_failed = rid
        self._nothing_pending(rid)
        self.emit({'op': 'stream_error', 'reason': 'synth_error', 'response_id': rid,
                   'tick': tick, 'message': message[:240]})
        self.emit({'op': 'stream_done', 'reason': 'synth_error', 'response_id': rid, 'tick': tick})
        self._close_response(rid)

    def _speak(self, kind, t, **payload):
        rid = self.talker_response_id
        ok = self.speech.send({'op': kind, 'gen': self.talker_gen, 'rid': rid, 'tick': t, **payload})
        if not ok:
            with self.sp_lock:
                if rid in self.outstanding:
                    self._speech_error(rid, 'the speech process is not running')
        return ok

    def _speak_text(self, t, final=False):
        while True:
            with self.sp_lock:
                buffered = len(self.agent_fb_q) * TICK_S + self.reply_s_pending
            piece = self.chunker.take(buffered, final=final)
            if piece is None:
                return
            if self.writer is not None:
                piece = harness.normalize_for_speech(piece)
            with self.sp_lock:
                seconds = self.chunker.estimate_s(piece)
                self.reply_s_pending += seconds
                if self.pace is not None:
                    self.pace.asked((self.talker_response_id, self.chunker.pieces), seconds, time.monotonic())
            if os.environ.get('STREAM_DEBUG') == '1':
                print(f'[stream] speak t={t} buffered={buffered:.2f}s {piece!r}', file=sys.stderr, flush=True)
            if not self._speak('text', t, text=piece, last=final, n=self.chunker.pieces):
                return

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
                self.user_dropped += 1
        self.pending_pcm = x[n:].copy() if n < len(x) else np.zeros((0,), dtype=np.float32)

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
        self.ask_writer(words_text(words, text))
        return res

    def ask_writer(self, text):
        """Base backend: a complete question. Writing starts now, speaking when the thinker agrees."""
        if self.writer is None or not str(text or '').strip():
            return
        with self.writer.lock:
            if self.talker_running:          # answer it after the current answer
                self.next_question = f'{self.next_question or ""} {text}'.strip()
            else:
                self.writer.question(text)

    def queue_tool_result(self, tool: dict):
        env = tool.get('envelope') or S21.tool_envelope(tool)
        if env:
            ids = self.tok(env, add_special_tokens=False)['input_ids']
            self.tool_tokens.extend(int(i) for i in ids)
            self.emit({'op': 'stream_tool_result', 'name': tool.get('name'),
                       'tokens': len(ids)})
        if self.writer is not None:
            self.writer.tool_result(tool.get('name'), tool.get('args'), tool.get('full') or tool.get('result'))

    def request_state(self):
        return {
            'op': 'state', 'ready': self.ready, 'tick': self.tick_index,
            'floor': int(self.prev_floor), 'floor_name': FLOORS[int(self.prev_floor)],
            'probs': [round(float(x), 3) for x in self.last_floor_probs],
            'text': self.last_head_text, 'yield_run': int(self.yield_run),
            'dropping': bool(self.dropping),
            'asr_pending': self.asr_queue.pending_count,
            'speech': self.speech_backend, 'tick_ms': [round(v, 1) for v in self._tick_percentiles()],
            'late_ticks': self.late_ticks, 'mic_dropped': self.user_dropped,
            'speech_waiting': len(self.outstanding), 'own_voice_frames': len(self.agent_fb_q),
            'lora': self.lora_report,
            'answers': self.answer_backend, 'starts': dict(self.starts),
            'answering': self._answer_speed(), 'base': self._writer_state(),
        }

    @staticmethod
    def gap_settings(sync, wake):
        cuda = torch.cuda.is_available()

        def mark():
            event = torch.cuda.Event()
            event.record()
            return event
        return {'sync': torch.cuda.synchronize if cuda else None,
                'mark': mark if cuda and sync == 'events' else None, 'wake': wake == 'signal'}

    def _answer_speed(self):
        """Median and p95 in ms of the steps during answers. `step`: the step's own work.
        `done`: from its due time to its end, so waiting for the base model is included."""
        rows = list(self.answering)
        out = {'steps': len(rows), 'over_80ms': sum(d > self.tick_s for _, d in rows)}
        for i, name in enumerate(('step', 'done')):
            out[name] = [round(v, 1) for v in self._percentiles([r[i] for r in rows])]
        voice = list(self.voice_speed)
        if voice:                            # seconds of work per second of speech
            out['voice_rtf'] = round(sum(ms for ms, _ in voice) / 1000 / max(0.01, sum(s for _, s in voice)), 2)
        v = self.voice_ticks                 # since the start: what the listener gets
        out['voice'] = {'speech_s': round(v['speech'] * TICK_S, 1), 'silent_s': round(v['silent'] * TICK_S, 2),
                        'pauses': v['pauses'], 'holes_s': round(v['holes'] * TICK_S, 2),
                        'pacing': self.speech_pacing, 'stream': self.speech.info.get('stream')}
        if self.trace is not None:
            out['trace'] = self.trace.summary()
        return out

    def _writer_state(self):
        if self.writer is None:
            return None
        ms = self._percentiles([v / 1000 for v in list(self.writer.ms)])
        tokens, every = len(self.writer.ms), list(self.writer.every)
        return {**self.writer.stats, 'token_ms': [round(v, 1) for v in ms], 'forced': self.gaps.forced,
                'tokens_per_s': round(len(every) / sum(every), 2) if every else None,
                'wait_ms': round(sum(self.writer.wait_ms) / max(1, tokens), 1),
                'sync': self.base_sync, 'wake': self.base_wake,
                'web': {'read': 'short' if self.writer.brief_results else 'full',
                        'hold': 'needed' if self.writer.hold_needed else 'words',
                        'first_word': list(self.writer.times)[-5:]}}

    # ------------------------------------------------------------ tick step
    def _new_response_id(self) -> int:
        self.response_seq = int(getattr(self, 'response_seq', 0)) + 1
        self.last_response_id = self.response_seq
        return self.response_seq

    def _start_talker(self):
        """The thinker produced the first word of a spoken reply."""
        self.talker_running = True
        self.armed = self.unfinished = self.go = False    # this reply is the answer
        rid = self.public_response_id
        if rid is None:
            rid = self.public_response_id = self._new_response_id()
        self.talker_response_id = rid
        self.talker_gen = self.synth_gen
        self._reset_bridge()
        self.chunker.reset()
        with self.sp_lock:
            self.outstanding[rid] = {}
            self.talker_started[rid] = time.monotonic()
        self._speak('start', self.tick_index)

    def _finish_talker(self, t: int, reason: str = 'done'):
        """No more words: speak what is left, then let the speech process say `done`."""
        if not self.talker_running:
            return
        if self.speech_backend == 'qwen3tts':
            self._speak_text(t, final=True)
        else:
            while self.bridge_words:                 # words still waiting for a bridge step
                self._bridge_step(t, self.bridge_user_buf[-BRIDGE_MACRO_TICKS:])
        self.reply_pause = 0 if reason == 'loop' else REPLY_PAUSE_TICKS
        rid = self.talker_response_id
        final = self._reply_text() if self.reply_tokens else ''
        self.talker_running = False
        if self.public_response_id == rid:
            self.public_response_id = None
        self.reply_tokens = []
        self.silent_run = 0
        self.last_head_text = ''
        with self.sp_lock:
            if rid in self.outstanding:
                self.outstanding[rid] = {'text': final, 'reason': reason, 'tick': t}
        self._speak('finish', t)
        self.talker_response_id = None
        if self.writer is not None:
            with self.writer.lock:
                if reason == 'loop':
                    self.writer.cancel(final)
                else:
                    self.writer.finished()
                self._ask_next()

    def _reply_text(self):
        """The reply so far, as shown and spoken."""
        if self.writer is not None:          # real text with its own spaces
            return clean(self.tok.decode(self.reply_tokens))
        return dedup_text(self.reply_tokens, self.tok)

    def _ask_next(self):
        text, self.next_question = self.next_question, None
        self.armed_tick = self.tick_index
        if text:
            self.writer.question(text)

    def _cancel_writer(self):
        """The answer is cut off. Remember only the part that was heard."""
        if self.writer is None:
            return
        words = self._reply_text().split() if self.reply_tokens else []
        unheard = self.chunker.unheard_words(words, self._ahead_s())
        self.writer.cancel(' '.join(words[:max(0, len(words) - unheard)]))
        self.go = False

    def _next_audio_frames(self):
        """This tick's two 80 ms frames: microphone, and what Aiden's speaker plays."""
        user, urms = self.user_q.popleft() if self.user_q else (self.silence_frame, 0.0)
        with self.sp_lock:
            agent = self.agent_fb_q.popleft() if self.agent_fb_q else None
            waiting = bool(self.outstanding)
            if agent is not None:
                self.voice_ticks['speech'] += 1
                self.in_pause = False
            elif waiting and min(self.outstanding) not in self.talker_started:     # its audio has begun
                self.voice_ticks['silent'] += 1
                self.voice_ticks['pauses'] += not self.in_pause
                self.voice_ticks['holes'] += self.piece_open         # inside a piece: a part came too late
                self.in_pause = True
        arms = 0.0 if agent is None else float(np.sqrt(np.mean(agent ** 2)) + 1e-12)
        pair = np.stack([user, self.silence_frame if agent is None else agent])[:, None]
        with torch.no_grad():
            codes = self.mimi.encode(torch.from_numpy(pair).float().cuda())   # [2, 8, 1]
        codes = codes[:, :, 0].cpu().numpy().astype(np.int16)
        return codes[0], float(urms), codes[1], arms, agent is not None, waiting

    def _agent_inputs(self, t, codes, arms, heard, waiting):
        """(codes, valid, active) describing Aiden's own voice. AIDEN_FEEDBACK_POLICY:

        sound     exactly what its speaker plays, silence included. Default for cosyvoice2,
                  whose audio follows the thinker closely.
        activity  only whether Aiden is audible right now; the content counts as missing.
                  Default for qwen3tts. In training, its own voice came at most 4 ticks
                  (0.32 s) late, or was missing for a whole window while the full answer was
                  still expected. A text voice is later than that, and the thinker then
                  waits for itself, skips words and repeats phrases. Its own words stay in
                  its context as text in any case.
        decision  experiment: unfinished audio counts as missing, and "active" also follows
                  the thinker's own decision to speak. Worse than `sound` offline.
        """
        if arms > 0:
            self.agent_rms_hist.append(arms)
        ar = np.asarray(self.agent_rms_hist, dtype=np.float32) if self.agent_rms_hist else np.zeros(1, np.float32)
        loud = int(arms > max(0.03 * float(np.percentile(ar, 99)), 0.003)) if arms > 0 else 0
        if t == 0:
            return np.zeros_like(codes), False, 0
        if self.feedback_policy == 'activity':
            return np.zeros_like(codes), False, loud
        if self.feedback_policy != 'decision':
            return codes, True, loud
        deciding = (not self.dropping
                    and self.prev_rc in (int(SC.RESP_START), int(SC.RESP_SPEAK)))
        if not heard and (waiting or self.talker_running or deciding):
            return np.zeros_like(codes), False, int(deciding)
        return codes, True, int(loud or deciding)

    def _unmute_for_new_message(self, ids):
        """A dropped reply stays mute until the thinker decides to respond, or has read a
        complete new message: it often answers that one without a fresh RESPOND."""
        if self.dropping and self.user_end_id in ids:
            self.dropping = False

    def stop_reply(self, stop_id=None, withdraw=False):
        """Stop, or a new message that replaces the current answer.

        `withdraw`: the user had not finished the question. It comes again, complete, so it
        disappears from both memories as if it had never been asked.
        """
        with self.gpu_lock:
            cancelled_rid = (self.talker_response_id or self.public_response_id
                             or getattr(self, 'last_response_id', None))
            # The thinker may be in the middle of a sentence. Tell it that its reply was
            # dropped, as after a spoken interruption (see _unmute_for_new_message).
            # Otherwise it finishes the old sentence as a new reply.
            self.dropping = bool(self.dropping or self.talker_running or self.reply_tokens
                                 or self.prev_rc in (int(SC.RESP_START), int(SC.RESP_SPEAK)))
            if withdraw and self.writer is not None:
                self.writer.withdraw()
                self.go = False
            else:
                self._cancel_writer()
            self.next_question = None
            # Has the thinker read the beginning of the withdrawn question already?
            reread = withdraw and self.user_start_id not in self.asr_queue.tokens
            self._cancel_synth()
            self.asr_queue.clear()
            self.armed, self.reply_pause = False, 0  # Stop withdraws the question as well
            self.talker_running = False
            self.blank_speaking_run = 0
            self.yield_run = 0
            self.reply_tokens = []
            self.silent_run = 0
            self.last_head_text = ''
            self.talker_response_id = None
            self.public_response_id = None
            if self.dropping or reread:
                self._forget_reply()
            # Emit under the lock so a ticker cannot open a new response
            # before the controller receives the Stop acknowledgement.
            self.emit({'op': 'stop_ok', 'response_id': cancelled_rid, 'stop_id': stop_id})

    def _pick_token(self, logits):
        """Greedy choice, but never the same word token on two adjacent ticks.

        In the training labels a token stands only on the first frame of its word, so the
        next tick is a blank or another token. When the audio Aiden hears does not match
        what it wrote, the model breaks this rule and loops ("The The The ..."), and each
        repeat feeds the next. Real repeats ("very very", "22") are separate spoken words
        with a blank tick in between, and stay possible.
        AIDEN_ADJACENT_REPEATS=allow turns the rule off.
        """
        if self.no_adjacent_repeats and 0 <= self.prev_u < SPECIAL_TOK_START:
            logits = logits.clone()
            logits[self.prev_u] = float('-inf')
        tu = int(logits.argmax(-1).item())
        self.paced = False
        if tu >= SPECIAL_TOK_START:
            return tu
        if self.loop_hold or not self._may_speak():
            return self._no_word(logits)
        if self._ahead_s() > self.max_ahead_s > 0:
            self.paced = True                            # the word comes later, not never
            return self.blank_id
        if self.stop_loops and self._is_loop(tu):
            self._end_loop()
            return self._no_word(logits)
        self.turn_words.append(tu)
        return tu

    def _base_word(self, logits, floor_pred, p_respond):
        """AIDEN_ANSWER_BACKEND=base: the thinker decides when, the base model what.

        The thinker's decision is its RESPOND floor, or a word of its own (it often starts
        without a clear RESPOND). The word itself is not used. It gets the base model's word
        as the one it has just said, so its memory matches what is heard.
        """
        self.paced = False
        wants = (floor_pred == 1 or 0 < self.respond_thr <= p_respond
                 or int(logits.argmax(-1).item()) < SPECIAL_TOK_START)
        if self.armed and not self.go and not self.talker_running:
            late = (self.tick_index - self.armed_tick) * self.tick_s >= self.answer_timeout_s > 0
            if wants or late and not self.uact_hist[-1] and not self.asr_queue.pending_count:
                self.go = True
                self.starts['thinker' if wants else 'timeout'] += 1
        if self.dropping or not (self.go or self.talker_running):
            return self._no_word(logits)
        if self._ahead_s() > self.max_ahead_s > 0:
            self.paced = True
            return self.blank_id
        tu = self.writer.next_token()
        if tu is None:
            self.paced = self.writer.busy()              # not a pause, the next word is on its way
            return self._no_word(logits)
        if self.stop_loops and self._is_loop(tu):
            self._end_loop()
            return self._no_word(logits)
        self.turn_words.append(tu)
        return tu

    def _may_speak(self):
        """Is there a question to answer, or is an answer already under way?

        The thinker also talks into silence ("It's funny how the same atmosphere ..." 0.6 s
        after the start, with no sound at all), and its training lets most replies begin
        before the last word of the question. AIDEN_WAIT_FOR_QUESTION=0 allows both again.
        The training marks every pause inside an answer as its end (6 to 9 ticks in the
        samples), so an answer may also go on shortly after it "ended".
        """
        if self.cut_short:
            return False
        return (not self.wait_for_question or self.armed or self.talker_running
                or self.reply_pause > 0)

    def _remember(self, ids):
        """A question begins: keep a restore point of the memory for `_forget_reply`.

        Not in the middle of a reply or after an interrupted one. Then the older point is
        the right one, because the memory now contains an unfinished sentence.
        """
        if self.user_start_id in ids and not (self.talker_running or self.unfinished):
            self.before_question = fork(self.past)

    def _forget_reply(self):
        """Stop in the middle of a reply: undo it in the thinker's memory as well.

        Clearing the text, the chunker and the audio is not enough: the memory still ends in
        an unfinished sentence, and the thinker completes that one first. Its rest came out
        as the answer to the next question ("when droplets grow too heavy ..." to "What is
        the capital city of France?"). So the memory goes back to the moment before the
        question that this reply belongs to. The thinker forgets that one question.
        """
        if not self.stop_rewind:
            return
        if self.before_question is not None:
            self.past = fork(self.before_question)
        else:                            # nothing to go back to: wait for a proper new start
            self.cut_short = True
        self.unfinished = False
        self.prev_u = self.prev_tu = self.silence_id
        self.prev_tu_is_base = self.resp_running = False
        self.prev_rc, self.prev_floor = int(SC.RESP_IDLE), 0

    def _no_word(self, logits):
        return self.blank_id if logits[self.blank_id] >= logits[self.silence_id] else self.silence_id

    def _ahead_s(self):
        """Seconds of speech written but not heard yet.

        In training, words come at speaking pace. The voice is a separate process, so
        without this limit the thinker writes up to three times faster than it can be
        spoken: after a minute, 60 s of speech were waiting (RunPod, RTX GPU).
        """
        if self.speech_backend != 'qwen3tts' or not self.talker_running:
            return 0.0                                   # the bridge works in step with the ticks
        with self.sp_lock:
            voiced = len(self.agent_fb_q) * TICK_S + self.reply_s_pending
        if self.pace is not None and not voiced:
            return 0.0       # three long words can exceed the limit, and a piece needs four: never wait then
        return voiced + self.chunker.unsent_s()

    def _is_loop(self, tu):
        """Would `tu` complete a phrase that this answer already contains?"""
        n, words = LOOP_TOKENS, self.turn_words
        if len(words) < 2 * n - 1:
            return False
        tail = words[-(n - 1):] + [tu]
        return any(words[i:i + n] == tail for i in range(len(words) - n + 1))

    def _end_loop(self):
        """The thinker has started to say the same thing again: end the reply here.

        The checkpoint sometimes returns to sentences it has already said and never stops.
        It stays quiet until a new message or tool result arrives.
        """
        print(f'[stream] loop ended at tick {self.tick_index - 1}', file=sys.stderr, flush=True)
        self.loop_hold = True
        keep = max(0, len(self.reply_tokens) - (LOOP_TOKENS - 1))
        self.reply_tokens = self.reply_tokens[:keep]     # do not speak the repeated beginning
        if self.talker_running and not self.dropping:
            self.chunker.update(self._reply_text())
            self._finish_talker(self.tick_index - 1, reason='loop')

    def _new_input(self, ids):
        """Discrete input read in this tick: words of the user, or of a tool result."""
        if ids:
            self.loop_hold = False
            self.turn_words.clear()
        if self.user_end_id in ids or (self.tool_end_id in ids and not self.tool_tokens
                                       and self.writer is None):
            self.armed, self.armed_tick = True, self.tick_index

    def step_tick(self):
        if not self.ready:
            return
        self.tick_index += 1
        t = self.tick_index - 1
        t_wall = time.perf_counter()

        # ---- audio inputs & activity --------------------------------------
        t_ue = time.perf_counter()
        uc_single, urms, ac_raw, arms, heard, waiting = self._next_audio_frames()
        t_enc = time.perf_counter()
        self.lat_userenc += t_enc - t_ue
        ac_single, valid_agent, aact = self._agent_inputs(t, ac_raw, arms, heard, waiting)
        self.user_rms_hist.append(float(urms))
        ur = np.asarray(self.user_rms_hist, dtype=np.float32)
        uthr = max(0.03 * float(np.percentile(ur, 99)), 0.003)
        uact = int(urms > uthr)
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
        self._unmute_for_new_message(pre_id_list)
        self._new_input(pre_id_list)
        self.reply_pause = max(0, self.reply_pause - 1)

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
        t_thk, cpu0 = time.perf_counter(), time.thread_time()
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
            self._remember(pre_id_list)
            out = self.model.model(inputs_embeds=x, past_key_values=self.past,
                                   use_cache=True)
            self.past = out.past_key_values
            hs = out.last_hidden_state[0]
            h = hs[npre].unsqueeze(0)            # audio position
            h_self = hs[npre + 1].unsqueeze(0)   # kind4/self-text position

            floor_lg = self.heads['floor'](h)
            floor_probs_t = torch.softmax(floor_lg.float(), -1)[0]
            t_launched = time.perf_counter()
            floor_pred = int(floor_lg.argmax(-1).item())      # the first wait for the GPU
            t_ready = time.perf_counter()
            rc = int(self.heads['resp_ctrl'](h).argmax(-1).item()) if 'resp_ctrl' in self.heads else int(SC.RESP_IDLE)
            tok_logits = S21.combined_logits(
                h_self + self.fusion.slot_emb[0].unsqueeze(0), self.model, self.fusion)
            if self.cut_short and self.armed and (
                    floor_pred == 1 or 0 < self.respond_thr <= float(floor_probs_t[1])):
                self.cut_short = self.dropping = False
            if self.writer is not None:
                tu = self._base_word(tok_logits[0], floor_pred, float(floor_probs_t[1]))
            else:
                tu = self._pick_token(tok_logits[0])
            floor_probs = [float(x) for x in floor_probs_t.detach().cpu().tolist()]
        self.step_parts = {'encoder': t_enc - t_ue, 'launch': t_launched - t_thk,
                           'gpu_wait': t_ready - t_launched, 'cpu': time.thread_time() - cpu0}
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
                and self.respond_thr > 0 and floor_probs[1] >= self.respond_thr \
                and self._may_speak():
            floor_pred = 1
        if floor_pred == 3 and barge == 0:
            floor_pred = 0
        # sustained yield handling (drop unplayed audio until next RESPOND)
        if floor_pred == 3:
            self.yield_run += 1
        else:
            self.yield_run = 0
        if self.yield_run >= 2 and not self.dropping:
            self.dropping, self.go = True, False
            if self.talker_running:          # otherwise a draft may already belong to the new question
                self._cancel_writer()
            self.talker_running = False
            self.reply_pause, self.unfinished = 0, True
            self.blank_speaking_run = 0
            cancelled_rid = (self.talker_response_id or self.public_response_id
                             or getattr(self, 'last_response_id', None))
            if self.writer is not None and self.next_question:
                self._ask_next()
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
                txt = self._reply_text()
                self.last_head_text = txt
                if txt:
                    self._emit_response(rid, {'op': 'stream_text', 'text': txt, 'tick': t,
                                              'response_id': rid})
            elif tu == TOK_SILENCE:
                self.silent_run += 1
                if self.silent_run >= SILENT_TIMEOUT and self.reply_tokens and not self.talker_running:
                    rid = self.public_response_id or self._new_response_id()
                    final = dedup_text(self.reply_tokens, self.tok)
                    self._emit_response(rid, {'op': 'stream_reply', 'text': final, 'tick': t,
                                              'response_id': rid})
                    self._emit_response(rid, {'op': 'stream_done', 'reason': 'reply_done', 'tick': t,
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

        # ---- voice --------------------------------------------------------
        if self.speech_failed is not None:
            if self.talker_running and self.talker_response_id == self.speech_failed:
                self.talker_running = False
                self.talker_response_id = self.public_response_id = None
                self.reply_tokens = []
            self.speech_failed = None
        # Only start/keep the talker alive when the thinker emits REAL text
        # tokens (tu < SPECIAL_TOK_START). Starting/holding on <|text_blank|> +
        # self-fed fb_q creates an endless self-babbling loop on silence.
        is_text_tok = tu < SPECIAL_TOK_START
        if is_text_tok:
            self.blank_speaking_run = 0
            self.talker_idle = 0
        elif not self.paced:                             # waiting for the voice is not a pause
            self.blank_speaking_run += 1
            self.talker_idle += 1
        if not self.talker_running and is_text_tok and not self.dropping:
            self._start_talker()
        elif self.talker_running and self.writer is not None:
            if not is_text_tok and not self.writer.busy():
                self._finish_talker(t)
        elif self.talker_running and (
                self.blank_speaking_run >= BLANK_TIMEOUT
                or (rc == int(SC.RESP_END) and self.blank_speaking_run >= 4)):
            self._finish_talker(t, reason='resp_end' if rc == int(SC.RESP_END)
                                else 'blank_timeout')
        t_br = time.perf_counter()
        if self.talker_running and not self.dropping:
            if self.speech_backend == 'qwen3tts':
                self.chunker.update(self._reply_text(), waiting=self.paced)
                self._speak_text(t)
            else:
                # The 2B bridge was trained on 160 ms steps: two 80 ms thinker ticks each.
                self.bridge_user_buf.append(np.asarray(uc_single, dtype=np.int16).copy())
                self.bridge_last = (int(tu), h_self)
                if is_text_tok:
                    self.bridge_words.append((int(tu), h_self))
                if len(self.bridge_user_buf) >= BRIDGE_MACRO_TICKS:
                    frames, self.bridge_user_buf = self.bridge_user_buf, []
                    self._bridge_step(t, frames)
        self.lat_br += time.perf_counter() - t_br
        self.lat_tot += time.perf_counter() - t_wall
        self.lat_tick_n += 1
        self.stats.append(time.perf_counter() - t_wall)

        # ---- periodic latency log ----------------------------------------
        if self.verbose and (t + 1) % 20 == 0:
            n = max(1, self.lat_n)
            m = max(1, self.lat_tick_n)
            p50, p95 = self._tick_percentiles()
            print(f'[stream] tick={t+1} thk={self.lat_sum/n*1000:.1f}ms '
                  f'enc={self.lat_userenc/m*1000:.1f}ms voice={self.lat_br/m*1000:.1f}ms '
                  f'tot={self.lat_tot/m*1000:.1f}ms p50={p50:.1f} p95={p95:.1f} late={self.late_ticks} '
                  f'mic_dropped={self.user_dropped} '
                  f'floor={FLOORS[floor_pred]} tu={tu} barge={barge} '
                  f'uact={uact} aact={aact} valid={int(valid_agent)} state={state_t} '
                  f'user_q={len(self.user_q)} fb_q={len(self.agent_fb_q)} '
                  f'asr_q={self.asr_queue.pending_count} tool_q={len(self.tool_tokens)}',
                  file=sys.stderr, flush=True)
            self.lat_sum = 0.0; self.lat_n = 0
            self.lat_br = 0.0; self.lat_tot = 0.0; self.lat_tick_n = 0
            self.lat_userenc = 0.0
        if self.verbose and t % 10 == 0:
            dt = (time.perf_counter() - t_wall) * 1000
            if dt > 220:
                print(f'[stream] SLOW tick {t} {dt:.0f}ms', file=sys.stderr, flush=True)

    def _tick_percentiles(self):
        return self._percentiles(self.stats)

    @staticmethod
    def _percentiles(seconds):
        if not len(seconds):
            return 0.0, 0.0
        x = np.asarray(list(seconds)) * 1000
        return float(np.percentile(x, 50)), float(np.percentile(x, 95))

    @torch.no_grad()
    def _bridge_step(self, t, frames):
        """One 160 ms bridge step -> four CosyVoice2 tokens.

        In training a word and the hidden state came from the same step. Words therefore
        queue together with their own hidden state; a second word within two ticks is
        spoken one step later instead of being lost.
        """
        tu, h = self.bridge_words.popleft() if self.bridge_words else self.bridge_last
        frames = list(frames) or [self.silence_user_codes]
        while len(frames) < BRIDGE_MACRO_TICKS:
            frames.append(frames[-1])
        try:
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                tid_i, st_i = pred_tok_to_inputs(np.asarray([tu], np.int64))
                tid_val = int(tid_i[0]); st_val = int(st_i[0])
                # causal last_active/age update
                if st_val == TC.STATE_SILENCE:
                    self.cv2_last_tok = -1; self.cv2_last_age = 0
                elif tid_val >= 0:
                    self.cv2_last_tok = tid_val; self.cv2_last_age = 0
                elif self.cv2_last_tok >= 0:
                    self.cv2_last_age = min(MAX_TOK_AGE, self.cv2_last_age + 1)
                h_full = h.view(1, 1, self.d_model).to(torch.bfloat16)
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
        except Exception as exc:
            print('[stream-2b] bridge failed:', repr(exc), file=sys.stderr, flush=True)
            traceback.print_exc(file=sys.stderr)
            return
        self._speak('tokens', t, toks=new_toks)

    def route(self, text: str, system: str | None = None,
              tools: list | None = None, max_new: int = 128,
              cancel_token: int | None = None) -> dict:
        """Unforced LoRA-off native XML routing burst on the SAME s37 Qwen model.

        Runs on the original (LoRA-free) weights and takes `gpu_lock` once per token, so
        the 80 ms ticks continue in between. `cancel_token` is the Stop generation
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
        import duplex_xml_call_5090 as XML
        if not user_txt:
            return empty
        if system is None and tools is None:
            pfx = self._router_prefix()
        else:
            import duplex_prefix_only_5090 as PFX
            pfx = list(PFX.render_prefix(self.tok, self.personality if system is None else system,
                                         self.all_tools if tools is None else tools))
            pfx = list(S21.strip_forced_tool(np.asarray(pfx, np.int64), self.tok))
        tail = (f'<|im_start|>user\n{user_txt}<|im_end|>\n'
                f'<|im_start|>assistant\n<think>\n\n</think>\n\n')
        tail_ids = self.tok(tail, add_special_tokens=False)['input_ids']
        ids = torch.tensor([pfx + tail_ids], dtype=torch.long, device='cuda')
        im_end = int(self.tok.convert_tokens_to_ids('<|im_end|>'))
        t0 = time.perf_counter()
        ttft_ms = 0.0
        gen = []
        aborted = False
        call_id = int(self.tok.convert_tokens_to_ids('<tool_call>'))
        past, nxt = None, ids
        # One lock per token: a tick can run between any two of them.
        while len(gen) < max_new:
            if getattr(self, 'stop_seq', 0) != cancel_token:
                aborted = True
                break
            with self.gpu_lock, torch.no_grad():
                self.lora_on[0] = False
                try:
                    out = self.model.model(inputs_embeds=self.model.model.embed_tokens(nxt),
                                           past_key_values=past, use_cache=True)
                    nxt = self.model.lm_head(out.last_hidden_state[:, -1:]).argmax(-1)
                    tok_id = int(nxt.item())
                finally:
                    self.lora_on[0] = True
            past = out.past_key_values
            if not gen:
                ttft_ms = (time.perf_counter() - t0) * 1000.0
            gen.append(tok_id)
            # Only tool calls matter here; the reply itself is the thinker's job.
            if tok_id == im_end or (len(gen) == 16 and call_id not in gen):
                break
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

    def _router_prefix(self):
        """The stored prompt, plus the calculator it does not list.

        The prompt arrives as token ids, so there is no tool list to rebuild it from; the
        router used to run without any tools at all. The thinker's own prompt is unchanged.
        """
        if getattr(self, '_router_ids', None) is None:
            ids = list(self.prefix_ids)
            text = self.tok.decode(ids)
            if '"calculate"' not in text and '\n</tools>' in text:
                spec = {'type': 'function', 'function': {
                    'name': 'calculate', 'description': 'Evaluate an arithmetic expression.',
                    'parameters': {'type': 'object', 'properties': {'expression': {'type': 'string'}},
                                   'required': ['expression']}}}
                ids = self.tok(text.replace('\n</tools>', '\n' + json.dumps(spec) + '\n</tools>', 1),
                               add_special_tokens=False)['input_ids']
            self._router_ids = ids
        return self._router_ids

    def close(self):
        self.stop_flag.set()
        self.speech.close()
        try:
            self._mimi_ctx.__exit__(None, None, None)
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
            voice, began, self.step_parts = self.reply_s_pending > 0, now, {}
            try:
                with self.gpu_lock:
                    began = time.monotonic()
                    self.step_tick()
            except Exception:
                traceback.print_exc(file=sys.stderr)
            if self.trace is not None and self.ready:
                self.trace.add(self.tick_index - 1, next_t, began, time.monotonic(), self.step_parts, voice=voice,
                               base=self.writer is not None and self.writer.has_work(), overrun=self.gaps.overrun_s)
            if self.stats and (self.talker_running or (self.writer is not None and self.writer.has_work())):
                self.answering.append((self.stats[-1], time.monotonic() - next_t))
            if self.verbose and self.tick_index % 100 == 0:
                print('[stream] answers', json.dumps({
                    'backend': self.answer_backend, **self._answer_speed(), 'starts': self.starts,
                    'base': self._writer_state()}), file=sys.stderr, flush=True)
            next_t += max(0.0, self.tick_s)
            if time.monotonic() > next_t:
                self.late_ticks += 1
            if time.monotonic() - next_t > 1.0:
                next_t = time.monotonic() + max(0.0, self.tick_s)
            self.gaps.step_done(next_t)

    def run_writer(self):
        """Base backend: works only in the free time between two ticks, in pieces of one layer.

        A word may thus take two or three ticks, which is about the pace of speech. Only when
        no gap came for 4 ticks does it run without one; `forced` in the log counts that.
        """
        gaps = self.writer.gaps = self.gaps
        while not self.stop_flag.is_set():
            draft = self.writer.draft
            if not self.writer.has_work() or draft is not None and len(draft.out) >= BASE_RESERVE:
                self.writer.token_at = None  # a rest, not a slow word
                time.sleep(0.004)
                continue
            gaps.enter()
            try:
                self.writer.step()
            except Exception:
                traceback.print_exc(file=sys.stderr)
                self.writer.cancel()
            finally:
                gaps.leave()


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
    ap.add_argument('--speech-backend', default=os.environ.get('AIDEN_SPEECH_BACKEND', 'cosyvoice2'),
                    choices=('qwen3tts', 'cosyvoice2'))
    ap.add_argument('--speech-python', default=os.environ.get('AIDEN_SPEECH_PYTHON', ''),
                    help='interpreter for speech_worker.py; default: this one')
    ap.add_argument('--no-ticker', action='store_true')
    ap.add_argument('--selftest-wav', default=None)
    ap.add_argument('--selftest-seconds', type=float, default=0.0)
    ap.add_argument('--selftest-words', default='')
    ap.add_argument('--selftest-auto-tool', action='store_true')
    args = ap.parse_args()

    # The speech process reads these; the server passes them to this worker as arguments.
    os.environ['AIDEN_CV2_HOP'] = str(args.hop_tok)
    os.environ['AIDEN_CV2_STEPS'] = str(args.steps)
    os.environ['AIDEN_CV2_CTX'] = str(args.ctx_toks)
    rt = StreamRuntime(
        ckpt=args.ckpt, bridge_ckpt=args.bridge_ckpt,
        lora_layers=args.lora_layers, lora_r=args.lora_r, lora_alpha=args.lora_alpha,
        hop_tok=args.hop_tok, n_timesteps=args.steps, ctx_toks=args.ctx_toks,
        tick_s=args.tick_s, respond_thr=args.respond_thr,
        asr_tokens_per_tick=args.asr_tokens_per_tick,
        model_path=args.model, tok_table_path=args.tok_table,
        prefix_npy=args.prefix_npy, speech_backend=args.speech_backend,
        speech_python=args.speech_python)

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
    if rt.writer is not None:
        threading.Thread(target=rt.run_writer, daemon=True).start()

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
                rt.queue_words(text.split(), rev=msg.get('rev'))
                rt.ask_writer(text)
                rt.emit({'op': 'user_text', 'text': text})
        elif op == 'tool_pending':
            if rt.writer is not None:
                rt.writer.tool_pending(msg.get('name'))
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
            rt.stop_reply(msg.get('stop_id'), withdraw=bool(msg.get('withdraw')))
        elif op == 'reset':
            # Reset races with an in-flight tick otherwise: the ticker could
            # publish its old KV cache / mimi state after the reset and the new
            # session would silently attend to the previous history.
            rt.stop_seq = int(getattr(rt, 'stop_seq', 0)) + 1
            with rt.gpu_lock:
                rt._reset_state()
                try:
                    rt.mimi.reset_streaming()
                except Exception:
                    pass
            rt.emit({'op': 'reset_ok'})
        elif op == 'bye':
            break
    rt.close()


if __name__ == '__main__':
    main()
