---
license: mit
language:
- en
library_name: transformers
pipeline_tag: text-generation
tags:
- speech
- duplex
- qwen
- full-duplex
- 80ms-tick
- aiden
---

# Aiden 2B ? 80 ms full-duplex thinker + 2B CV2 talker bridge

Research release of the **2B Qwen3.5-2B duplex thinker** trained at a true
**80 ms tick** (one Qwen position per 80 ms Mimi frame) and the **previous 2B
CV2 talker bridge** (`PrimeCV2BridgeV3`, 2048-d hidden conditioning). The
server inference code in `codes/inference_server.zip` runs **only these
uploaded 2B models** (thinker + talker bridge + token table), not the older 4B
runtime.

> Research checkpoints. The 2B live worker path (`stream_worker_2b.py`) is
> included and smoke-tested on the pod (loads both checkpoints + CosyVoice2 and
> emits floor/text/audio events), but browser E2E is not yet validated and
> free-running speech content remains weak (see Limitations).

> **Corrected pipeline.** This branch fixes the live pipeline and, by default, lets
> Qwen3-TTS "Aiden" speak the thinker's text, because the published talker bridge does
> not produce understandable speech. `AIDEN_SPEECH_BACKEND=cosyvoice2` selects the
> original voice. See [CHANGES.md](CHANGES.md) for every change, the reasons and what
> has not been tested on a GPU yet.

## Repository layout

```
README.md
LICENSE
CHANGES.md                    # what this branch changes, and why
setup_venv.sh                 # create .venv and .venv-tts (Qwen3-TTS needs its own), install deps
download_models.sh            # download checkpoints + external models (Qwen, Qwen3-TTS, CosyVoice2, Mimi, Moonshine)
run_model.sh                  # run the 2B 80 ms thinker on bundled sample windows
run_server.sh                 # launch the native web server with the uploaded 2B models
codes/aiden_2b_training/      # thinker trainer / corpus builder / sequential evaluator / talker tools
codes/aiden_inference/        # server inference code + vendored CosyVoice/Moshi source
checkpoints/
  thinker/
    s2b_duplex_80ms_duplexonly_v2_step500.pt    # current duplex-only thinker (v2 on-policy step 500)
  talker/
    cv2_bridge_2b_v1_bridge_best_pred.pt        # previous 2B talker bridge (step 4,000)
    qwen_tok_full_2048.pt                       # frozen Qwen3.5-2B token embedding table for the bridge
data/
  book_C.npy                  # Mimi book matrices used by fusion and bridge
  prefix_ids.npy              # 541-token persona/tool prefix ids used at tick 0
models/
  cosyvoice2/aiden_prompt.pt  # Aiden voice prompt for the CosyVoice2 decoder
examples/
  windows/constructed/...     # small sample 80 ms windows for run_model.sh
```

## Quick start

```bash
# 1. environments (needs Python 3.12 and the system package `sox`)
bash setup_venv.sh

# 2. base + external models (all public HF repos)
bash download_models.sh

# 3a. thinker demo on bundled sample windows
bash run_model.sh

# 3b. full native duplex web server using the uploaded 2B models
bash run_server.sh
# opens http://127.0.0.1:8998
```

`run_model.sh` loads the uploaded 2B thinker checkpoint on top of the frozen
`Qwen/Qwen3.5-2B` base and runs `evaluate_sequential_80ms_5090.py` on the
bundled held-out windows. It prints reference text, teacher-forced text and
free-running text plus WER / floor / response-boundary metrics and writes
`outputs/thinker_demo.json`. Env overrides: `THINKER_CKPT`, `BASE_MODEL`,
`WINDOWS`, `AIDEN_CACHE_DIR`.

`run_server.sh` launches `server.py --engine native` with
`stream_worker_2b.py` and defaults to:
- `AIDEN_DUPLEX_CKPT=$ROOT/checkpoints/thinker/s2b_duplex_80ms_duplexonly_v2_step500.pt`
- `AIDEN_BRIDGE_CKPT=$ROOT/checkpoints/talker/cv2_bridge_2b_v1_bridge_best_pred.pt`
- `AIDEN_WORKER_MODEL=$ROOT/models/qwen3.5-2b`
- `AIDEN_WORKER_TOK_TABLE=$ROOT/checkpoints/talker/qwen_tok_full_2048.pt`
- `AIDEN_SPEECH_BACKEND=qwen3tts` with `AIDEN_TTS_MODEL=$ROOT/models/qwen3-tts-0.6b`
- `AIDEN_ANSWER_BACKEND=thinker`; `base` lets the same model without its LoRA write the answers (see `CHANGES.md`)
- `--stream-worker stream_worker_2b.py --stream-tick-s 0.08`
  (LoRA 24 / r=64 / alpha=128 read from the checkpoint)

External assets are downloaded by `download_models.sh`:
`Qwen/Qwen3.5-2B`, `UsefulSensors/moonshine-streaming-small` (ASR lane),
`kyutai/moshiko-pytorch-bf16` (Mimi tokenizer), and
`FunAudioLLM/CosyVoice2-0.5B` (flow/hift/onnx/yaml; Aiden prompt is shipped in
this repo). The inference zip vendors the CosyVoice2 and PersonaPlex/Moshi
Python source under `code/aiden_inference/vendor/` so no extra git clone is
needed.

## Thinker summary

- **Backbone:** `Qwen/Qwen3.5-2B`, frozen; LoRA on top 24 layers (`r=64`,
  `alpha=128`), plus trainable audio fusion (`stream_contract_5090`),
  `floor` head (5 classes), `emit` head, explicit `resp_ctrl` head
  (`IDLE/START/SPEAK/END`) and the speech-token head.
- **Duplex-only:** no tool-calling heads (`action`, `name`, `fc_ctrl`,
  `fc_dec` removed). All **21,683 training windows** are kept, including
  tool-event windows; tool-result tokens remain discrete context.
- **Tick contract:** `stream_v4`, derived `/workspace/fd_work/duplex_windows_v3_80ms`
  corpus: `frames_per_tick=1` (80 ms), ASR/tool drain 2 tokens/tick, final
  transcript delay 8 ticks, 160 ms max silent gap for response boundaries,
  explicit `resp_ctrl` labels.
- **Inputs:** user Mimi codes (8 books, duplicated into legacy 2-subframe
  slots), lagged agent feedback Mimi codes, final ASR transcript tokens,
  tool-result envelope tokens, state/drop/echo/activity/barge signals, and
  previous speech token. Outputs: floor, response boundaries, speech token
  (`<|text_blank|>` / `<|silence|>` / base vocab).
- **Training (v2 continuation):** `p_own=0.5`, `rollout_steps=2` predicted-text
  scheduled sampling with predicted-floor runtime state and self-derived
  activity/feedback (`--ss-self-activity --ss-self-feedback`), 50% causal
  agent-feedback augmentation (delay/missing/drop), content-weighted token
  loss approximating NemotronLabs VoiceChat relative weights (content 5,
  onset 12.5, digit 10, cap 7.5, pad 1, sil 0.5; response START 4 / END 8),
  LR 3e-5, 1,500 steps, batch 1 ? accum 4. Warm start from v1 step 1,351.

### Validation (teacher-forced, v2 step 500)

| Split | floor | false_yield | echo_fy | bc_ack | START P/R | END P/R | speech tok |
|---|---:|---:|---:|---:|---:|---:|---:|
| constructed | .9607 | .105 | .429 | 1.000 | .581/.942 | .397/.970 | .7859 |
| sampled | .9790 | .000 | ? | ? | .657/.984 | .511/.967 | .7307 |

Content token accuracy continues to improve with on-policy training (step 250:
.768/.727; step 500: .786/.731), while response START/END precision declined
(recall still high), consistent with over-generation loops in free-running
greedy output.

Content token accuracy jumped substantially with strongly on-policy rollout +
content weighting, while END precision dropped (more false END over-prediction).

### Known limitations (honest status)

- Free-running sequential probe on 37 held-out windows (v1 step 1,351, recorded
  reference agent audio feedback): no global empty-output collapse (0/37), floor
  .9816, resp_acc .9744, yield_hit 1.0, bc_ack_hit 1.0, but speech-token
  accuracy drops `.6196 ? .1584`, WER mean `.5868 ? .7345`, token ratio .652.
  `barge-continue` windows can fall silent after the first segment; backchannel
  acknowledgements keep the floor label but not the words.
- Removing oracle agent audio/activity (`--feedback self`, 7-window subset)
  collapses further: floor .714, START/END recall 0, 25/227 tokens, WER .939.
  This motivated the v2 self-activity/self-feedback training run. The uploaded step-500 checkpoint reduces repetition relative to step 250 (cleanup removes ~19% of predicted words vs ~26% on a partial common subset; cleaned F1 ~.50 vs .44), but free-running greedy output still repeats tokens in some windows and boundary precision is weak.
- The previous **2B talker bridge** (`cv2_bridge_2b_v1`, step 4,000) was trained
  on early 2B step-250 traces at **160 ms** (4 CV2 tokens/tick): val
  `pred.ce=2.5488`, `sp=.1561`, `on=.1508`, below the 4B bridge
  (`pred.ce=2.0503`), and was not browser-validated. `stream_worker_2b.py`
  therefore steps the bridge every two 80 ms thinker ticks (2 user frames,
  4 CV2 tokens per 160 ms macro tick); this pairing with 80 ms hidden states
  is an approximation until a new 80 ms bridge is trained. Talker word errors
  remain (bridge token prediction bottleneck).
- Live server/worker startup test (pod, uploaded checkpoints): full native
  server launches `stream_worker_2b.py` + Moonshine ASR, loads thinker (v2
  step 500) + 2B bridge + CosyVoice2 + Mimi, reaches `NATIVE_DUPLEX_READY` /
  `SERVER_READY`, `/health` reports the uploaded 2B checkpoints (load ~30.6 s);
  worker tick loop emits floor/text/audio events. Observed greedy text
  repetition ("Hello there there there...") and ~95?100 ms per tick while the
  GPU was shared with training (80 ms budget). Browser/WebSocket E2E and
  idle-GPU timing are not yet validated.
- No ASR model is trained here; external final transcripts are discrete input
  tokens (Moonshine backend is used by the server ASR lane).

## External dependencies / licenses

- `Qwen/Qwen3.5-2B` base weights: downloaded by `download_models.sh`; subject to
  its upstream license.
- CosyVoice2 (`FunAudioLLM/CosyVoice2-0.5B` weights + vendored source),
  PersonaPlex/Moshi (vendored source), Mimi tokenizer, Moonshine Streaming
  Small, and Qwen3-TTS: third-party works subject to their upstream licenses.
  Only `models/cosyvoice2/aiden_prompt.pt` and the fixed tokenizer/prefix data
  are redistributed here.
- Fine-tuned checkpoints and original code in this repo: MIT (see `LICENSE`).
