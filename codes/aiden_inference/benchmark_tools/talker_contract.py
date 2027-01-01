"""Thinker-agnostic contract between ANY duplex thinker and Talker v2.

Designed so the exact same Talker v2 works unchanged with:
  - the current s33_polish thinker (LoRA-bypass XML tool calling), AND
  - the planned s34_voicechat thinker (NemotronLabs VoiceChat native fc_head).

Hard invariants (from TALKER_PLAN v2):
  1. 160 ms thinker tick -> 2 x 80 ms talker audio frames.
  2. NO `word_pos`, NO final word duration, NO future-frame lookahead (`nxt`).
     Alignments are LABELS ONLY, never inference inputs.
  3. `TEXT_BLANK` (token_state=1, audible gap) is strictly distinct from
     `SILENCE` (token_state=2, not speaking).
  4. On `yield_now=True`, the runtime drops only unplayed queued audio.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

# Token states (contract 0.4)
STATE_TOKEN = 0        # a new native Qwen subword token starts on this tick
STATE_BLANK = 1        # agent speaking, no new token (TEXT_BLANK != silence)
STATE_SILENCE = 2      # agent silent

FPS_AUDIO = 12.5       # 80 ms Mimi frames per second
FRAMES_PER_TICK = 2    # 160 ms thinker tick = 2 audio frames
BOOKS = 8              # PersonaPlex Mimi 8-book target space
CODEBOOK_SIZE = 2048
LATENT_DIM = 512
PCA_DIM = 64
D_HID_PROJ = 256       # projected thinker hidden dim stored in traces / fed to talker


@dataclass
class ThinkerFrame:
    """One 160 ms thinker update emitted to the talker."""
    tick: int
    token_id: int                         # native Qwen id, or -1 for BLANK/SILENCE
    token_state: int                      # STATE_TOKEN / STATE_BLANK / STATE_SILENCE
    hidden: Optional[np.ndarray] = None   # [d_model] or [D_HID_PROJ]
    yield_now: bool = False               # floor == YIELD: drop unplayed queued audio
    user_codes: Optional[np.ndarray] = None  # [2, 8] int16 mic Mimi codes (optional)


def derive_timing_labels(tok_id_frames: np.ndarray,
                         agent_active_frames: np.ndarray) -> dict[str, np.ndarray]:
    """Derive LABEL-ONLY 80 ms targets from frame-level arrays [F = 2*T].

    Returns dict with uint8 arrays of shape [F]:
      - `stay_advance`: 1 on the first frame of a new token (advance), 0 otherwise (stay)
      - `speech_silence`: 1 if agent audio is active on this frame, 0 if silent
      - `eos`: 1 on the final active frame before a >= 4-frame (320 ms) silence gap
    """
    ids = np.asarray(tok_id_frames, dtype=np.int64).reshape(-1)
    act = (np.asarray(agent_active_frames).reshape(-1) > 0).astype(np.uint8)
    F = ids.shape[0]
    adv = np.zeros(F, dtype=np.uint8)
    prev = -1
    for f in range(F):
        v = int(ids[f])
        if v >= 0 and v != prev:
            adv[f] = 1
        prev = v
    eos = np.zeros(F, dtype=np.uint8)
    for f in range(F):
        if act[f] == 1:
            end_run = (f == F - 1) or (act[f + 1:min(F, f + 5)].sum() == 0)
            if end_run:
                eos[f] = 1
    return {
        'stay_advance': adv,
        'speech_silence': act,
        'eos': eos,
    }


def expand_tick_to_frames(tick_arr: np.ndarray,
                          frames_per_tick: int = FRAMES_PER_TICK) -> np.ndarray:
    """Repeat a [T, ...] per-tick array to [T * frames_per_tick, ...]."""
    return np.repeat(tick_arr, frames_per_tick, axis=0)
