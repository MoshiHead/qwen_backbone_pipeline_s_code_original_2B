"""Chunked CosyVoice2 synthesis, used by speech_worker.py (moved from stream_worker_2b.py)."""
from __future__ import annotations

import os

import numpy as np
import torch

from talker_cv2_stream_audit_5090 import (
    MEL_CACHE_LEN,
    PRE_LOOKAHEAD,
    SOURCE_CACHE_LEN,
    fade_in_out,
    flow_step,
)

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
