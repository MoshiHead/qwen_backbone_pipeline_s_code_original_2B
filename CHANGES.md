# Pipeline corrections (branch `fix/realtime-pipeline`)

Base: commit `07aa77d`. No model was retrained and no checkpoint was changed.
`L/` stands for `codes/aiden_inference/duplex/live_5090/`.

## How to undo

| To undo | Do this |
|---|---|
| Everything | `git checkout main` |
| Only the new voice | `AIDEN_SPEECH_BACKEND=cosyvoice2 bash run_server.sh` |
| The merged LoRA | `AIDEN_MERGE_LORA=0` |
| The thinker's view of its own voice | `AIDEN_FEEDBACK_POLICY=sound` |
| The rule against repeated words | `AIDEN_ADJACENT_REPEATS=allow` |
| The limit on speech written ahead | `AIDEN_MAX_AHEAD_S=0` |
| Ending a reply that repeats itself | `AIDEN_STOP_LOOPS=0` |
| The date in the prompt | `AIDEN_PREFIX_DATE=keep` |

## Root causes and corrections

| # | Problem in `07aa77d` | Evidence | Correction | Files |
|---|---|---|---|---|
| 1 | Thinker steps, speech synthesis, Stop, reset and tool routing shared one `threading.RLock`, which does not serve waiters in order. The late 80 ms loop took it again at once, so speech waited | Pod log: 9 to 21 s of waiting on an RTX 5090 | Speech runs in its own process. The remaining users share `FairLock`, first come, first served | `L/speech_worker.py`, `L/speech_client.py`, `L/rt_sync.py`, `L/stream_worker_2b.py` |
| 2 | The thinker looped: "The The The The", "it it is is partly partly". In the training labels a word stands on one tick only, never on two adjacent ticks; nothing enforced that, and each repeat fed the next. Late speech (row 1) sets the loops off | Pod log. Training label code (`duplex_thinker_s21_5090.py`, `tok_commit`); 0 adjacent repeats among 116 words in the sample windows | The same word token is not allowed on two adjacent ticks. Real repeats have a blank tick in between and stay possible. Same window, ideal feedback: word error rate 1.05 before, 0.32 after | `L/stream_worker_2b.py` `_pick_token` |
| 3 | Aiden's voice was encoded in separate pieces, the last sound was repeated while new audio was missing, and unheard audio was deleted when a reply ended. The thinker heard something other than its speaker played | Code | One Mimi encoder with two rows, microphone and Aiden's speaker; both advance every tick | `L/stream_worker_2b.py` `_next_audio_frames` |
| 4 | A text voice is heard later than anything in training (at most 0.32 s late, or missing for the whole window). Hearing itself about 0.6 s late, the thinker waits for itself, skips words and repeats phrases | Replay with the real voice: "The capital of is Paris It is located on the Seine It is a" / "on the Seine" | With `qwen3tts` the thinker is told when it is audible, but the content counts as missing, a condition it was trained on. Same question: "The capital of France is Paris". `cosyvoice2` keeps the original signal | `L/stream_worker_2b.py` `_agent_inputs` |
| 5 | The bridge runs every second tick and used whichever word came last, so the first of two words was lost. A word could also be paired with the hidden state of another tick | Training pairs a word with the hidden state of the same step | Word and hidden state are queued together; the rest is spoken at the end of the reply | `L/stream_worker_2b.py` `_bridge_step` |
| 6 | 187 LoRA layers each did two extra matrix products in every step | Code | 186 layers use a merged second copy. The original weights stay for tool routing, which runs without LoRA. Start-up compares both on the prompt and goes back if choices differ | `L/stream_worker_2b.py` `_merge_lora` |
| 7 | The published talker bridge does not give understandable speech | Speech recognition of its output: word error rate 0.75 to 1.45 | New default voice: Qwen3-TTS "Aiden" from the old repository, fed with short pieces of the thinker's text | `L/speech_worker.py`, `L/tts_engine.py`, `L/tts_fast.py` |
| 8 | The server drops a reply as soon as a newer one appears, so early text of the next reply cut off the current speech | `native_stream.py` `_is_stale_response` | Events of a later reply wait until the current one is complete | `L/stream_worker_2b.py` `_emit_response` |
| 9 | Typed messages carried no turn number: every message after the first was ignored | Reproduced | The turn number is sent | `L/native_stream.py`, `L/stream_worker_2b.py` |
| 10 | The tool router saw no tools, wrote up to 128 tokens per question and stopped the 80 ms loop meanwhile. The server also waited 0.9 s for a tool head the 2B model does not have | Reproduced | It uses the stored prompt plus the calculator, takes the lock per token, stops after 16 tokens without a tool call, and skips the wait | `L/stream_worker_2b.py` `route`, `L/native_stream.py` |
| 11 | Web results were 289 tokens long; at 2 tokens per tick that is 11.6 s before Aiden can answer | Counted | The thinker gets the answer and its first source. The page still shows everything | `L/native_stream.py` `make_envelope` |
| 12 | Clicks and tones were transcribed as words | Known from the old pipeline | The old repository's speech gate, before final transcripts | `L/speech_gate.py`, `L/voice_worker.py` |
| 13 | The stored prompt says "Today is 2026-11-21" | Decoded `data/prefix_ids.npy` | The date is replaced at start-up; the prompt keeps its length | `L/stream_worker_2b.py` `_with_date` |
| 14 | `server.py` started on its own used 4B defaults (160 ms step, 4B paths) with the 2B model | Code | `--profile 2b` is the default for the native engine, `4b` for the legacy one | `L/server.py` |
| 15 | The thinker writes no space before numbers and new sentences ("at15 degrees", "per hourIt is"), which a voice reads wrongly | Sample windows and replays | The space is put back for the page and the voice | `L/stream_worker_2b.py` `dedup_text` |
| 16 | `setup_venv.sh` forgot packages that CosyVoice2 imports; `download_models.sh` did not fetch the Aiden checkpoints; the scripts expected `code/`, GitHub has `codes/` | The server could not start from a clone | Fixed | `setup_venv.sh`, `download_models.sh`, `run_server.sh`, `run_model.sh` |
| 17 | Stop only cancelled the audio, so the thinker could finish its old sentence as a new reply. A message typed while Aiden spoke did not interrupt it | Code; replays | Stop tells the thinker that its reply was dropped, as after a spoken interruption. A typed message during a reply stops it first. Whether the thinker then answers it is not reliable, see "Known limits" | `L/stream_worker_2b.py` `stop_reply`, `L/native_stream.py` |
| 18 | The thinker wrote up to three times faster than the voice can speak. Since the voice became a separate process, nothing slowed the thinker down, and the unheard speech grew without limit | First GPU run: 37 s, then 60.8 s of speech waiting. In training, words come at speaking pace | No new word while more than 2.5 s of speech is unheard; the thinker gets a blank and says the word later. These ticks do not count as a pause. `qwen3tts` only, the bridge works in step with the ticks | `L/stream_worker_2b.py` `_ahead_s`, `L/speech_client.py` |
| 19 | The thinker went round and round through the same three sentences and never stopped. Row 2 cannot see this, because no word follows itself | First GPU run: the three rain sentences without end | When six tokens in a row come back in the same answer, the repeated start is dropped, the reply ends, and the thinker stays quiet until a new message or tool result arrives. **The cause is the model. This limits the effect and does not cure it** | `L/stream_worker_2b.py` `_is_loop`, `_end_loop` |

## Every changed file

| File | Change |
|---|---|
| `L/rt_sync.py` | New. Ordered, re-entrant lock |
| `L/speech_worker.py` | New. The voice process, with two voices: `qwen3tts` and `cosyvoice2` |
| `L/speech_client.py` | New. Starts, restarts and feeds the voice process; decides when text is ready to be spoken (row 18) |
| `L/cv2_streamer.py` | New file, old code: `CV2Streamer` moved out of `stream_worker_2b.py` unchanged |
| `L/tts_engine.py` | Copied from the old repository. Changes: the GPU logger is optional, and the length limit follows the text |
| `L/tts_fast.py` | Copied from the old repository unchanged |
| `L/speech_gate.py` | Copied from the old repository. Change: uses the `silero-vad` package when `faster-whisper` is absent |
| `L/test_realtime_fixes.py` | New. Tests for the corrections, without GPU or models |
| `L/stream_worker_2b.py` | Rows 1 to 6, 8 to 10, 13, 15 and 17 to 19. The log line now has p50, p95, late steps, lost microphone frames and first-audio delay |
| `L/native_stream.py` | Rows 9 to 11 and 17; `/health` reports the voice and the LoRA merge |
| `L/voice_worker.py` | Row 12 |
| `L/server.py` | Row 14 |
| `run_server.sh`, `setup_venv.sh`, `download_models.sh`, `run_model.sh` | Row 16, the second environment (`.venv-tts`) and the Qwen3-TTS download |
| `aiden_duplex_2b_runpod.ipynb` | Installs and tests the corrected pipeline |
| `.gitignore`, `README.md`, `CHANGES.md` | Ignore environments and weights; describe the new default; this record |

## Removed or replaced, and why

| What | Why |
|---|---|
| Speech synthesis thread inside the worker | Replaced by the voice process (row 1) |
| Repeating the last audio frame as feedback when none was available | It told the thinker about sound that was never played (row 3) |
| Stage 2 checkpoint path in `/health` | It named a file this pipeline never loads |

The bridge and CosyVoice2 path is still complete and can be selected.

## Tried and not adopted

`AIDEN_FEEDBACK_POLICY=decision` marks only unfinished speech as missing and takes the speaking flag from the thinker's own decision. It looked closest to one part of training, but on a held-out window it was worse than the original signal in every pairing: word error rate 1.42 against 1.11 with speech about 1 s late, 1.74 against 0.95 with 0.5 s, plus 12 to 14 false "yield" ticks against none.

A short "user is speaking" signal before a typed interruption was tried in a replay. The thinker did not react to it, so it was left out.

## Settings

| Variable | Default | Meaning |
|---|---|---|
| `AIDEN_SPEECH_BACKEND` | `qwen3tts` in `run_server.sh`; `cosyvoice2` when the worker is started directly | Voice |
| `AIDEN_SPEECH_PYTHON` | `.venv-tts/bin/python` for `qwen3tts` | Python of the voice process |
| `AIDEN_SPEECH_GPU` | same GPU | GPU index for the voice |
| `AIDEN_MERGE_LORA` | `1` | Merge the LoRA (about 2.7 GB more GPU memory) |
| `AIDEN_ADJACENT_REPEATS` | `block` | `allow` = previous behaviour |
| `AIDEN_MAX_AHEAD_S` | `2.5` | Seconds of unheard speech after which the thinker waits; `0` = no limit |
| `AIDEN_STOP_LOOPS` | `1` | End a reply that starts to repeat itself |
| `AIDEN_FEEDBACK_POLICY` | `activity` with `qwen3tts`, `sound` with `cosyvoice2` | What the thinker knows about its own voice |
| `AIDEN_PREFIX_DATE` | `auto` | `keep`, or a fixed `YYYY-MM-DD` |
| `AIDEN_VAD_GATE` | `1` | Speech gate |

## What has been checked

| Check | How | Result |
|---|---|---|
| New tests (`test_realtime_fixes.py`) | no model | 34 of 34 pass |
| Existing tests | no model | `test_runtime_fixes` 19, `test_native_transcript` 12, `test_transcript_stream` 16 pass. `test_live_session` (11 failures) and `test_page_runtime` (1) fail exactly as in `07aa77d` |
| LoRA merge | real weights, CPU | 45 of 45 word choices identical; 98.5 % identical choices over the whole prompt |
| Voice understandable | real Qwen3-TTS in `speech_worker.py`, CPU, one sentence in 5 pieces | word error rate 0.00 (Moonshine) |
| Loops | real weights, CPU, one held-out window | word error rate 1.05 to 0.32 |
| Spoken question, answer, spoken interruption | real thinker, CPU, simulated time, stand-in voice | answers correctly; stops about 0.3 s after the user starts speaking; answers the new question with small slips |
| Pacing and loop ending (rows 18 and 19) | real thinker, CPU, simulated time, stand-in voice: "Explain how rain forms." | the three sentences once, at speaking pace, then the reply ends after 11 s; the thinker returns to listening by itself. The next spoken question is answered badly: "The is Paris is the" |
| CosyVoice2 in the new speech process | real weights, CPU, 36 tokens | 1.44 s of audio, complete and in order |
| Web server, speech recognition, speech gate, Stop, typed messages | real server and Moonshine, stand-in thinker, CPU | works |

**First GPU run (RunPod, before rows 18 and 19):** 55 ms per step (median), 63 ms (95 %), limit 80 ms; no microphone frames lost; the thinker and the voice run together; spoken interruption works. It also showed rows 18 and 19. 111 steps were late; the number did not grow in the part of the log that was sent, and the cause is not known.

**Not checked on a GPU yet:** rows 18 and 19, the corrected live test of the notebook, and a live conversation in the browser. First-audio delay and GPU memory are printed by Sections 11 and 14, but those lines have not been seen.

## Known limits

* The thinker is an early checkpoint. It still makes wrong statements, leaves words out and starts sentences badly. It also keeps talking after the answer is complete, until it repeats itself (row 19). The first answer of a conversation is usually better than the following ones.
* A message typed while Aiden speaks stops the reply but was answered in only one of three replays: the thinker reacts to the sound of a voice. Speaking, or typing after the reply, avoids this.
* With `qwen3tts` the thinker does not hear the content of its own speech. To hear itself it needs a voice within about 0.3 s, or training with longer delays.
* The talker bridge is bypassed, not repaired.
