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
| Waiting for a complete question before speaking | `AIDEN_WAIT_FOR_QUESTION=0` |
| Going back in the thinker's memory after Stop | `AIDEN_STOP_REWIND=0` |
| Answers written by the base model | `AIDEN_ANSWER_BACKEND=thinker` (this is the default) |
| Answering without the thinker's decision, base backend only | `AIDEN_ANSWER_TIMEOUT_S=0` |
| Understanding a spoken or typed "stop" (row 24) | `AIDEN_SPOKEN_STOP=0` |
| Joining speech across a pause (row 25) | `AIDEN_JOIN_SPEECH_S=0` |
| Not starting to speak while the user speaks (row 25) | `AIDEN_HOLD_WHILE_TALKING=0` |
| A new question replaces the current answer (row 26) | `AIDEN_INTERRUPT=queue` |
| Interrupting by the first recognised words (row 26) | `AIDEN_BARGE_IN_WORDS=0` |
| Rows 24 to 26 together | all five settings above |
| Telling the base model about an interruption in a note instead of a marker in its own answer (row 27) | `AIDEN_INTERRUPTION_NOTE=0` |
| Not answering "yeah, okay" when Aiden has just finished, and not answering a lone "yeah" (row 28) | `AIDEN_IGNORE_NODS=0` |
| Checking the words twice as often over Aiden's voice (row 29) | `AIDEN_BARGE_IN_CHECK_S=0.38` |
| The base model waiting for the GPU less often (row 30) | `AIDEN_BASE_SYNC=layer` |
| Waking the base model at the end of a step (row 30) | `AIDEN_BASE_WAKE=poll` |
| The record of late steps (row 31) | `AIDEN_STEP_TRACE=0` |
| Leaving the loaded models out of Python's memory clean-up (row 32) | `AIDEN_GC_FREEZE=0` |
| Showing the words of an answer only once it can be heard (row 33) | `AIDEN_TEXT_WITH_VOICE=0` |
| Asking for the next piece of speech in time for how long it takes (row 34) | `AIDEN_SPEECH_PACING=fixed` (this is the default with the thinker's own answers) |
| Playing a piece of speech while the rest of it is made (row 35) | `AIDEN_SPEECH_STREAM=0` (this is the default with the thinker's own answers) |
| Reading only the answer and one short excerpt of a web search (row 36) | `AIDEN_WEB_READ=full` |
| Speaking the checked words of a web answer without waiting for three more (row 37) | `AIDEN_WEB_HOLD=words` |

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
| 17 | Stop only cancelled the audio. A message typed while Aiden spoke did not interrupt it | Code; replays | A typed message during a reply stops it first. Stop tells the thinker that its reply was dropped. **This alone did not fix the leak of old words into the next answer: it only muted them for a while. Row 21 has the real cause** | `L/stream_worker_2b.py` `stop_reply`, `L/native_stream.py` |
| 18 | The thinker wrote up to three times faster than the voice can speak. Since the voice became a separate process, nothing slowed the thinker down, and the unheard speech grew without limit | First GPU run: 37 s, then 60.8 s of speech waiting. In training, words come at speaking pace | No new word while more than 2.5 s of speech is unheard; the thinker gets a blank and says the word later. These ticks do not count as a pause. `qwen3tts` only, the bridge works in step with the ticks | `L/stream_worker_2b.py` `_ahead_s`, `L/speech_client.py` |
| 19 | The thinker went round and round through the same three sentences and never stopped. Row 2 cannot see this, because no word follows itself | First GPU run: the three rain sentences without end | When six tokens in a row come back in the same answer, the repeated start is dropped, the reply ends, and the thinker stays quiet until a new message or tool result arrives. **The cause is the model. This limits the effect and does not cure it** | `L/stream_worker_2b.py` `_is_loop`, `_end_loop` |
| 20 | Aiden spoke without being asked, and began answers before the question was over | Second GPU run: "It's funny how the same atmosphere ..." 1.9 s before the end of the question. Replay with pure silence: the same sentence from step 7 on, with and without the merged LoRA, the new date and the lowered RESPOND threshold, so it comes from the model. In the training samples 6 of 8 replies begin before the last word of the question | Words are blocked until `<\|user_end\|>` or a complete tool result has been read. One question allows one reply; a reply may pause for up to 12 steps, because the training marks every pause inside an answer as its end | `L/stream_worker_2b.py` `_may_speak`, `_new_input` |
| 21 | After Stop, the rest of the old sentence came out as the next answer | Reproduced with the real model: Stop at "Rain forms when", then "What is the capital city of France?" gave "when droplets grow too heavy to stay suspended". `reply_tokens`, the text chunker, the queue of the voice process and `dropping` were all cleared correctly. What remained is the thinker's own memory (key/value cache), which ended in an unfinished sentence | A restore point of the memory is kept when a question begins. Stop goes back to it, so the thinker forgets the stopped reply and its question. Same replay afterwards: "The capital of France is Paris" | `L/stream_worker_2b.py` `_remember`, `_forget_reply`, `L/kv_cache.py` |
| 22 | The tests passed an answer that began 1.9 s early and a web answer that made no sense | Second GPU run | A reply now fails if it starts before the question ends, is off topic, has the wrong number, repeats itself, or is spoken although nothing was asked. The wrong answers of that run are test cases | `L/answer_check.py`, tests, notebook |
| 23 | The thinker's answers are mostly wrong or broken; the same Qwen weights without its LoRA answer well | Second GPU run; replays | New, **off by default**: `AIDEN_ANSWER_BACKEND=base`. See the next section | `L/base_answer.py`, `L/stream_worker_2b.py`, `L/native_stream.py` |
| 24 | "Actually, stop!" was answered: "I apologize, but I don't have a human body ..." | Third GPU run (RTX 5090, base backend), server log. Nothing in the code knew a spoken stop; only the button existed | A message that is only a command to stop does what the Stop button does, and nothing is asked. Followed by a request, only the request is answered. The command must be the whole sentence, so "How do trains stop?" stays a question | `L/turn_control.py` `split_stop`, `L/native_stream.py` `_take_turn` |
| 25 | One request became two, and Aiden began to answer the first half while the user went on | Same log: the recording has a pause of 0.58 s, an utterance ends after 0.56 s | The limit stays, a longer one would delay every answer. If the user goes on before Aiden is audible (or within 0.4 s of its first sound), the first half is withdrawn from both memories and the complete request is asked. An answer that becomes ready while the user speaks waits; it is dropped if words follow, and starts if it was only a noise | `L/native_stream.py` `_continues`, `_release_held`, `_user_talking`; `L/stream_worker_2b.py` `stop_reply(withdraw)`, `L/base_answer.py` `withdraw` |
| 26 | A question asked during an answer waited until that answer was finished: first audio 10.96 s after the question | Same log. `ask_writer` put it into `next_question` | The current answer is cancelled first, with its text, audio and search. This happens with the first recognised words, not only when the thinker yields. "Yeah", "okay", a noise, and Aiden's own words from a loudspeaker do not interrupt | `L/native_stream.py` `_replace_answer`, `_barge_in`; `L/turn_control.py` `wants_floor`; `L/voice_worker.py` |
| 27 | After an interruption Aiden said "I know that [interrupted by user]" | Fourth GPU run: 8 of the 10 answers about trains. The code wrote the marker "[interrupted by user]" into the base model's memory of its own answer, and the model copied it. Reproduced on a CPU with the real weights. Without the marker it copied the habit of ending in the middle of a sentence ("I don't have a human body or") | Only whole sentences of a cut answer stay in the memory. That it was interrupted, and where, is told with the next question, in the `<ctx>` block that the persona prompt describes. Search results stay, for follow-up questions. An answer with an internal note now fails every test | `L/base_answer.py`, `L/answer_check.py` |
| 28 | "Yeah, okay." was answered: "Okay, I'm here to help. What would you like to know?" | Same run. The rule looked at whether Aiden was speaking when the transcript arrived, 0.4 s after its last word. Also, a breath in the recording was heard as "Yeah." and became part of the question, which made the answer worse | What counts is whether Aiden was audible when the user began. A lone "yeah" or "okay" later on gets no answer either, unless Aiden has just asked or offered something | `L/turn_control.py`, `L/native_stream.py` |
| 29 | Aiden spoke on for 0.6 to 1.0 s after a spoken interruption | Same run. The words were checked every 0.38 s. Real recordings through Moonshine: the command is recognised after 0.35 instead of 0.54 s in 11 of 14, never later, and "Yeah, okay." and a noise still do not interrupt | Checked every 0.19 s while Aiden is audible and has not been silenced yet. "Cancel" and "cancelled" are enough on their own. This is more work for the GPU; whether the steps stay under 80 ms has to be measured there | `L/native_stream.py`, `L/turn_control.py` |
| 30 | The base model writes about 3.1 tokens per second (2.6 words) and Aiden speaks about 2.8, so there is no reserve, and answers have pauses | Fifth GPU run: a token needs 64 ms of work but only about 23 ms of each step are free, so it takes 3 steps, or 4 while the voice is working. The tool router runs the same one-token path without waiting after every layer and needs about 35 ms (47 tokens in 4.1 to 4.3 s, alternating with steps of 52 ms, in all three GPU logs) | The code waited until the GPU was idle before each of the 24 layers, so the CPU could not prepare the next layer meanwhile. Now it leaves a marker behind each layer and waits only if the GPU is more than two layers behind, or before it gives the GPU to the thinker. Also, it no longer asks 1,000 times a second whether the step has ended (4 % of a busy Python thread on a CPU); the end of the step wakes it. The words are the same. **Measured in the sixth run: the explanation was mostly wrong.** Waiting was only a few ms per token; see there | `L/rt_sync.py` `Gaps`, `L/stream_worker_2b.py` `gap_settings` |
| 31 | 8 of 1,084 steps were late, 7 of them together, and the log did not say why | Fifth GPU run | Each step records when it began and how long the audio encoder, starting the thinker and waiting for the GPU took. A late step writes one line with its cause. `/health` and the line `[stream] answers` add up the causes, the tokens per second and the speed of the voice | `L/step_trace.py`, `L/stream_worker_2b.py` |
| 32 | 13 of the 17 late steps during answers came from two moments in which Python cleaned up its memory for 178 and 194 ms | Sixth GPU run, the record of row 31. A full clean-up looks at every object in the process, also at the hundreds of thousands that belong to the loaded libraries and models | These are left out once everything is loaded (`gc.freeze`). Nothing that is created later is affected. The record also keeps the longest clean-up (`gc_max_ms`) | `L/stream_worker_2b.py`, `L/step_trace.py` |
| 33 | "Can you explain", a pause, "how rain forms?": the page showed "Rain forms" before the user had finished. It was never spoken, and the complete answer followed | Sixth GPU run. In the fifth run the same early answer was hidden only because the user went on 0.01 s before its first word; this time the word came 0.19 s earlier than that. Speaking already waits for the user (row 25), the text did not | The words appear together with the voice, which is later than before (typically 1.8 s). If the voice fails they are shown all the same. `waited_s` in the event tells the tests when the first word was written | `L/native_stream.py` `_show_text` |
| 34 | Pauses inside answers, 6 to 10 s in every 100 s of speech | 62 answers of the GPU runs (250 pieces). A piece takes 0.25 s plus 0.49 s per second of speech to make (within 0.1 s for 95 %), but it was asked for when 1 s was left: too late for every piece longer than 1.5 s. Its length was guessed from the number of words, 0.32 s too short on average, and wrong guesses stayed in the count. The limit of row 18 (2.5 s) kept back words that the base model had already written | The length is guessed from the letters, with digits counted as they are read and time for commas. A piece is asked for when the time left is just enough to make it, plus 0.35 s; the speed of the voice is learned while it speaks. Guesses are corrected piece by piece. Up to 4.5 s may be unheard (this is now a realistic number; the old 2.5 s were about 3.3 s). The log has one line for each piece (`[stream] piece`), and the worker counts the pauses itself (`voice` in `/health`). Base answers only | `L/speech_client.py` `VoicePace`, `speech_seconds`, `TextChunker`; `L/stream_worker_2b.py` |
| 35 | Nothing of a piece was heard before all of it had been made: 0.9 s for a short first piece, up to 2.1 s for a long one. Most pauses of more than 1 s that were left after row 34 are this time, after words that came late | Seventh GPU run, every pause traced: for example "The capital city", 1.3 s of silence, "of France is Paris." | qwen-tts 0.1.1 has no streaming of its own (`non_streaming_mode=False` "only simulates" it, says its documentation). But its talker returns every 80 ms frame, and every layer of its audio decoder looks only backwards, so the first frames decoded alone are the beginning of the finished audio. The first 0.32 s are sent as soon as they will last twice as long as the next part needs, then longer and longer parts. Silence at the end is held back, so the parts together are the same audio as before. The finished piece is compared with what was sent; if they differ by more than 0.5 % of full volume at the start, or 2 % later, the audio decoder changes from bfloat16 to float32 (0.2 GB more), because bfloat16 alone rounds by up to 2 %; if they still differ, or if anything fails, pieces are sent whole again. A voice that is not clearly faster than speech is not streamed. When pieces are asked for (row 34) has not changed | `L/speech_worker.py` `PieceStream`, `_speak`; `L/tts_engine.py` `synthesize`, `decode`; `L/speech_client.py` `partly`; `L/stream_worker_2b.py` `_receive_audio` |
| 36 | A web answer needed 1.7 to 4.9 s from the search result to its first word. First the base model has to read the result, 96 tokens in each free moment between steps | Eighth GPU run. Counted with the real tokenizer and the real code: 469 to 647 tokens in 5 to 7 parts, depending on the excerpts, nearly all of it three excerpts of up to 420 letters | The model reads the answer of the search service and the first 200 letters of its best source: 250 tokens in 3 parts. The service makes its answer from the same sources. Without an answer, or if the answer says that nothing was found, all excerpts are read as before. **Numbers are still checked against everything that was found**, not only against what was read. Base answers only. A later question about the same topic can no longer be answered from the second and third source without a new search | `L/base_answer.py` `brief`, `tool_result`, `_new_draft` |
| 37 | The last three words of a web answer always waited for the checks, so the first piece of speech ("The Eiffel Tower") needed 12 tokens, and a year, which is four or five tokens, came late in the middle of an answer | Eighth GPU run: a token takes 0.25 to 0.34 s; the longest pause (1.07 s) was before "1889" | The checks are the same and still come before a word is spoken. What changed is which *checked* words wait: the first three, because an answer with a mistake there is written again and nothing of it may have been spoken, and after that only an ending that can still become a refusal ("I", "I can't", "I cannot access the ...") or a longer number ("1 083"). The first piece needs 6 tokens. If a wrong number comes later, the words before it have been spoken up to the number ("... and it has... sorry, I am not sure about that number."), before it was up to three words earlier. A refusal is now held back for as long as it can become one; three words were not always enough. Base answers only | `L/base_answer.py` `_held_from`, `MAYBE_REFUSAL` |

## The base answer backend (`AIDEN_ANSWER_BACKEND=base`)

* The thinker still listens, decides when to answer (RESPOND) and when to stop (YIELD). Its own words are not used.
* The words come from the original Qwen3.5-2B weights, which are in GPU memory anyway for tool routing. No second model. Prompt: the stored persona and tools, the conversation, and tool results.
* Writing starts as soon as the transcript arrives, speaking when the thinker has read the question and decided to answer. If it does not decide within 1.5 s, the answer starts anyway (`AIDEN_ANSWER_TIMEOUT_S`). The log counts both cases (`starts`).
* Each word is also given to the thinker as the word it has just said, one token per step, so its memory matches what is heard, and pacing (row 18), loop ending (row 19), Stop and interruption work as before.
* The base model only works in the free time between two 80 ms steps. One token takes longer than that gap, so it pauses between two layers, gives the GPU to the thinker, and continues in the middle of the token (`L/rt_sync.py` `Gaps`). Only when there was no gap for 4 steps does it run without one; the log counts that (`forced`).
* Stop, an interruption and a reset cancel it, even in the middle of a token. It remembers the part of the answer that was heard, marked as interrupted.
* Web search: no word before the result is there. The base model gets the answer and one short excerpt (row 36), the thinker only a short note. The checks from `harness.py` run on every word before it is spoken: refusal, and numbers that are in no result. Words that can still become one of these are held back (row 37). If nothing has been said yet, a failed answer is written once more, then replaced by the search engine's own answer. Otherwise Aiden says that it is not sure about the number. Results that are too old are marked as not current.
* The separate tool router does not run with this backend; the base model asks for a tool in the answer itself.
* `qwen3tts` voice only. The CosyVoice2 bridge needs the hidden states of the thinker's own words.

## Every changed file

| File | Change |
|---|---|
| `L/rt_sync.py` | New. Ordered, re-entrant lock; work in the gaps between two steps (rows 23 and 30) |
| `L/step_trace.py` | New. Where the time of a step goes, and why it was late (row 31) |
| `L/base_speed.py` | New. Measures the base model's speed on a GPU, old and new way of waiting (notebook, Section 11c, off by default) |
| `L/test_base_speed.py` | New. Tests for rows 30 to 32, with a simulated GPU queue |
| `L/speech_worker.py` | New. The voice process, with two voices: `qwen3tts` and `cosyvoice2`; sends pieces in parts (row 35) |
| `L/speech_client.py` | New. Starts, restarts and feeds the voice process; decides when text is ready to be spoken (rows 18, 34 and 35) |
| `L/cv2_streamer.py` | New file, old code: `CV2Streamer` moved out of `stream_worker_2b.py` unchanged |
| `L/tts_engine.py` | Copied from the old repository. Changes: the GPU logger is optional, the length limit follows the text, and frames are handed out while they are made (row 35) |
| `L/tts_fast.py` | Copied from the old repository unchanged |
| `L/speech_gate.py` | Copied from the old repository. Change: uses the `silero-vad` package when `faster-whisper` is absent |
| `L/kv_cache.py` | New. Cheap restore points of the model's memory (rows 21 and 23) |
| `L/answer_check.py` | New. The questions and rules for a good answer, used by the tests and the notebook (rows 22 and 27); three more web questions (rows 36 and 37) |
| `L/base_answer.py` | New. The base answer backend (row 23); taking back an unfinished question (row 25); memory of interrupted answers (row 27); counts tokens per second and waiting (row 30); what is read of a web result and which words wait (rows 36 and 37), and how long each part took |
| `L/turn_control.py` | New. Text rules: is this a command to stop, an interruption, only agreement, or an echo? (rows 24 to 26, 28 and 29) |
| `L/test_turns.py` | New. Timed conversations against the real connection code, and the phrases. The same scenarios must fail with the new settings off |
| `L/turn_check.py` | New. The same scenarios spoken to the running server with recordings, for a GPU run (notebook, Section 14c) |
| `L/test_realtime_fixes.py` | New. Tests for the corrections, without GPU or models |
| `L/test_native_transcript.py` | Five tests added for the server's side of row 23. One test changed for row 25 (two halves are now asked as one question), and one added that keeps the old result with the settings off |
| `L/stream_worker_2b.py` | Rows 1 to 6, 8 to 10, 13, 15, 17 to 21, 23, 25, 30 to 32, 34 and 35. The log line now has p50, p95, late steps, lost microphone frames and first-audio delay. A second line (`[stream] answers`) has the step times during answers, with and without waiting |
| `L/native_stream.py` | Rows 9 to 11, 17, 23 to 26, 28, 29 and 33; `/health` reports the voice and the LoRA merge |
| `L/voice_worker.py` | Row 12. Interim transcripts now say whether there was speech at all (row 26) |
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
| `AIDEN_MAX_AHEAD_S` | `4.5` with `AIDEN_SPEECH_PACING=measured`, else `2.5` | Seconds of unheard speech after which no more words are taken; `0` = no limit |
| `AIDEN_SPEECH_PACING` | `measured` with `AIDEN_ANSWER_BACKEND=base`, else `fixed` | When the next piece of speech is asked for, see row 34; `fixed` = when 1 s is left, as before |
| `AIDEN_SPEECH_STREAM` | `1` with `AIDEN_ANSWER_BACKEND=base`, else `0` | `qwen3tts` only: play a piece while the rest of it is made, see row 35; `0` = when it is complete, as before. `/health` shows whether it is on, and why not |
| `AIDEN_WEB_READ` | `short` | `base` only: what the model reads of a web result, see row 36; `full` = the answer and all three excerpts, as before |
| `AIDEN_WEB_HOLD` | `needed` | `base` only: which checked words of an answer with found facts wait, see row 37; `words` = always the last three, as before |
| `AIDEN_STOP_LOOPS` | `1` | End a reply that starts to repeat itself |
| `AIDEN_FEEDBACK_POLICY` | `activity` with `qwen3tts`, `sound` with `cosyvoice2` | What the thinker knows about its own voice |
| `AIDEN_PREFIX_DATE` | `auto` | `keep`, or a fixed `YYYY-MM-DD` |
| `AIDEN_VAD_GATE` | `1` | Speech gate |
| `AIDEN_WAIT_FOR_QUESTION` | `1` | Speak only after a complete question or tool result |
| `AIDEN_STOP_REWIND` | `1` | Stop also undoes the reply in the thinker's memory |
| `AIDEN_ANSWER_BACKEND` | `thinker` | `base` = the same model without the LoRA writes the answers |
| `AIDEN_ANSWER_TIMEOUT_S` | `1.5` | `base` only: answer this long after the question even if the thinker does not decide to; `0` = never |
| `AIDEN_SPOKEN_STOP` | `1` | "Stop", "Be quiet", "Cancel that" ... work like the Stop button; `0` = they are questions like any other |
| `AIDEN_JOIN_SPEECH_S` | `8` | Speech that goes on within this time, before Aiden is audible, completes the last request; `0` = never |
| `AIDEN_HOLD_WHILE_TALKING` | `1` | An answer does not start while the user speaks; `0` = it does |
| `AIDEN_INTERRUPT` | `replace` | A new question cancels the current answer; `queue` = it waits, as before |
| `AIDEN_BARGE_IN_WORDS` | `3` | Recognised words that silence Aiden. Two are enough for a question ("what is"), one for "actually", "wait", "no"; `0` = only the thinker's YIELD and complete utterances interrupt |
| `AIDEN_BARGE_IN_CHECK_S` | `0.19` | Seconds of speech between two checks for these words; `0.38` = as before |
| `AIDEN_IGNORE_NODS` | `1` | "Yeah", "okay" get no answer unless Aiden asked something; `0` = only while Aiden is still speaking |
| `AIDEN_INTERRUPTION_NOTE` | `1` | `base` only: see row 27; `0` = the marker in the history, as before |
| `AIDEN_BASE_SYNC` | `events` | `base` only: see row 30; `layer` = wait for the GPU after every layer, as before |
| `AIDEN_BASE_WAKE` | `signal` | `base` only: the end of a step wakes the base model; `poll` = it asks every millisecond, as before |
| `AIDEN_STEP_TRACE` | `1` | Record the parts of each step and the causes of late ones; `0` = off |
| `AIDEN_GC_FREEZE` | `1` | Memory clean-ups skip what was loaded at the start; `0` = as before |
| `AIDEN_TEXT_WITH_VOICE` | `1` | The words of an answer appear when it can be heard; `0` = as soon as they are written |

## What has been checked

| Check | How | Result |
|---|---|---|
| New tests (`test_realtime_fixes.py`) | no model; each of rows 18 to 23 and 34 to 37 has tests, and the one for row 21 also shows that it fails with the old behaviour | 99 of 99 pass, 9 of them new for rows 36 and 37 |
| Existing tests | no model | `test_runtime_fixes` 19, `test_native_transcript` 18 (6 of them new), `test_transcript_stream` 16 pass. `test_live_session` (11 failures) and `test_page_runtime` (1) fail exactly as in `07aa77d` |
| LoRA merge | real weights, CPU | 45 of 45 word choices identical; 98.5 % identical choices over the whole prompt |
| Voice understandable | real Qwen3-TTS in `speech_worker.py`, CPU, one sentence in 5 pieces | word error rate 0.00 (Moonshine) |
| Loops | real weights, CPU, one held-out window | word error rate 1.05 to 0.32 |
| Spoken question, answer, spoken interruption | real thinker, CPU, simulated time, stand-in voice | answers correctly; stops about 0.3 s after the user starts speaking; answers the new question with small slips |
| Pacing and loop ending (rows 18 and 19) | real thinker, CPU, simulated time, stand-in voice: "Explain how rain forms." | the three sentences once, at speaking pace, then the reply ends after 11 s; the thinker returns to listening by itself. The next spoken question is answered badly: "The is Paris is the" |
| CosyVoice2 in the new speech process | real weights, CPU, 36 tokens | 1.44 s of audio, complete and in order |
| Web server, speech recognition, speech gate, Stop, typed messages | real server and Moonshine, stand-in thinker, CPU | works |

Base answer backend (row 23), all on a CPU with the real weights, simulated time and a stand-in voice; the base model got one token every second step:

| Case | Result |
|---|---|
| Spoken: "Tell me what you know about trains." | silent before; first word 4 steps after the transcript: "Trains are a wonderful way to travel, especially for long distances, and they can be quite comfortable and quiet. They are also very efficient for moving large numbers of people and goods." |
| Stop in the middle of an answer, then "What is the capital city of France?" | silent after Stop; "The capital city of France is Paris." |
| Spoken interruption "Explain how rain forms." | stops 6 steps (0.5 s) after the user starts; "Rain forms when water vapor in the air cools down and turns into liquid ..." |
| Web search, canned result about the Eiffel Tower | silent until the result; first word 18 steps (1.4 s) after it: "The Eiffel Tower stands at 330 meters tall, including its antennas. It was originally built at 312 meters, but a new antenna was added in ..." |
| The real step loop and writer threads together, one step stretched to 6 s | same words with and without pauses inside a token (9 pauses); Stop works; no word afterwards |
| Who started the replies | the thinker every time, the 1.5 s timeout never |

Stop, interruptions and pauses (rows 24 to 29), all on a CPU. For the GPU see "Fourth run" below.

| Check | How | Result |
|---|---|---|
| `test_turns.py` | real connection code, timed speech, simulated recogniser and worker; with and without a thinker that yields by itself | 19 of 19 pass. With the new settings off, only "How do trains stop?" passes, and the interruption with a new question if the thinker yields |
| `turn_check.py` on the real server, rows 24 to 26 | 12 spoken scenarios, two Windows voices; real Moonshine and Silero results, recorded before and replayed with the 0.12 s delay of the GPU run, because recognition takes 3.7 s per sentence on this CPU; stand-in worker | 24 of 24 pass; silent 0.6 to 1.0 s after the command began. With the new settings off (one voice), 9 of 12 fail |
| The same, rows 24 to 29, stricter rules | 13 scenarios (new: "Yeah, okay." as Aiden finishes); the interrupted answer is checked too, and Aiden must be audible when the command comes | 26 of 26 pass; silent 0.46 to 0.65 s after the command began. With `AIDEN_IGNORE_NODS=0` the new scenario fails. Applied to the texts of the fourth GPU run, the new rules flag all 8 bad answers |
| Base model alone, real weights (row 27) | the question about trains, interrupted eight times in a row after 3 to 10 words, then asked again; then France | no marker and no broken sentence; the ninth answer is two complete sentences about trains, then "The capital city of France is Paris.". With `AIDEN_INTERRUPTION_NOTE=0` the marker comes back from the fourth time on |
| Real thinker and base model, slow motion on a CPU, base model one token every third step | "Can you explain", a pause, "how rain forms?" | the first draft ("I'd be happy to explain something") is withdrawn; then "Rain forms when water vapor in the air cools down ..." |
| | "Actually, stop!" in the middle of that answer | no word in the following 69 steps, in which the next question is also spoken |
| | then "What is the capital city of France?" | "The capital city of France is Paris." |

**Timing simulation, not a GPU measurement** (real scheduling code, sleeps instead of GPU work, steps of 57 ms as measured below): running whole tokens between steps would exceed 80 ms at the 95 % mark as soon as a token takes about 30 ms. With pauses between layers no step was late for tokens of 20 to 60 ms, and words still came at speaking pace.

**GPU runs (RunPod, RTX 5090).** First run, before rows 18 and 19: 55 ms per step (median), 63 ms (95 %). Second run, with rows 1 to 19 and the thinker writing the answers: 57 ms and 66 ms, 185 late steps (most of them while the tool router ran), no microphone frames lost, 10.8 to 11.7 GB of GPU memory, 1.6 s from the first word to audio (worst 2.9 s), at most 5.0 s of speech waiting, voice word error rate 0 to 0.11. Stop worked. The answers were wrong; see rows 20 to 23.

Third run, commit `c4a7ca3`, rows 1 to 23: with the base model all four questions were answered on topic and none too early; during answers a step took 55 ms (median) and 64 ms (95 %), and none of 1,206 steps exceeded 80 ms; 11.7 to 12.1 GB of GPU memory. First audio 2.4 to 3.0 s after the question, 7.9 s with a web search, 11.0 s after "Actually, stop! Can you explain how rain forms?" (rows 24 to 26). The thinker alone answered one of four on topic.

Fourth run, commit `5d8a388`, rows 1 to 26, Section 14c: all commands were recognised and silenced Aiden after 0.4 to 1.0 s, none was answered, no text or sound of a cancelled answer followed, and split questions were joined. The script reported 11 of 12 passed, but 8 of the 10 interrupted answers contained "[interrupted by user]" (row 27), and "Yeah, okay." was answered (row 28). Steps during answers 56 ms (median) and 65 ms (95 %), none of 1,135 above 80 ms; 11.7 GB when ready. First audio 2.6 to 3.2 s after the question; silences of up to 1.18 s inside answers.

Fifth run, commit `08c1422`, rows 1 to 29, Section 14c: all 13 scenarios behaved correctly, checked against the raw events as well. Silent 0.34 to 0.72 s after the command or question began; no marker in any answer; "Yeah, okay." ignored twice. Steps during answers finished after 57 ms (median) and 68 ms (95 %); 8 of 1,084 above 80 ms, 7 of them in a row at the time of the noise. First audio 2.65 to 3.44 s after the question; 20 pauses inside answers, 6.6 s together, longest 1.29 s. 12.1 GB after the test. Base model 3.1 tokens per second.

Rows 30 and 31, on a CPU with a simulated GPU queue (`test_base_speed.py`): each step still finds the GPU free, also when the GPU is slower than the CPU; reading a prompt never queues more than two layers; with equal shares of CPU and GPU work, more than 1.25 times as many words fit into the same gaps. A small random model with the real step and writer loops writes the same words in both ways, with pauses in the middle of words.

Sixth run, commit `955b9ea`, rows 1 to 31.

| | 13 scenarios: fifth run, this run | Four questions in this run: row 30 off, on |
|---|---|---|
| Steps during answers, finished after (median / 95 %) | 56.9 / 68.2 ms, 55.1 / 64.7 ms | 57.6 / 68.4 ms, 54.5 / 63.0 ms |
| Steps above 80 ms | 8 of 1,084, 11 of 1,064 | 0 of 1,337, 6 of 1,217 |
| Silence inside answers (longest) | 6.55 s (1.29 s), 3.65 s (0.91 s) | 11.41 s (1.51 s), 7.70 s (1.28 s) |
| GPU memory | 12.1 GB, 12.1 GB | 12.1 GB, 12.1 GB |

* Words reached the answers only slightly faster (3.0 to 3.2, and 2.7 to 2.8 tokens per second), and first audio is not clearly earlier. The number in the log (`tokens_per_s`, 3.3 to 5.0) is how fast the base model writes while it writes; the limit of row 18 holds the words back.
* Row 30 was based on a wrong idea. Alone, a token needs 26 ms, and waiting after every layer costs 0.4 ms of that, or 7 ms while the voice works. Between two steps the same token needs 50 to 80 ms, with either way of waiting. Why is not known.
* In the separate benchmark (Section 11c) one of four runs with the new way reached 137 ms at the 95 % mark, and one of four with the old way 172 ms. The CPU was slow for a moment, and the steps behind it had to catch up.
* 12 of 13 scenarios passed. The pause inside a question failed (row 33).
* The answer about the moon is wrong ("a very old and large planet that orbits our sun"), with either way; the check looks for the topic only.

Row 32 on a CPU: with PyTorch, transformers and the tokenizer loaded (194,000 objects), a full clean-up takes 101 to 117 ms, and less than 0.1 ms once they are left out. Row 33: `test_turns.py` has the case; it shows two answers with the setting off and one with it on.

Row 34, **a simulation on a CPU, not a GPU measurement.** It runs the real code that cuts and requests the pieces, with the real answers, and draws the lengths and synthesis times from the 250 pieces of the GPU runs. With the old setting it gives what was measured:

| Silence per 100 s of speech | Old | New |
|---|---|---|
| Measured on the RTX 5090, five tests | 6.2 to 9.6 s | not run yet |
| Simulated, base model 250 to 290 ms per token (as measured when nothing holds it back) | 8.5 to 9.0 s | 3.3 to 3.4 s |
| Simulated, slower base model (350 to 450 ms) | 13 s | 11 s |
| Simulated, voice 1.5 times slower | 22 s | 9 s |

Pieces become longer (4.7 instead of 3.6 words), first audio stays the same. Most of the silence that is left comes after the very first piece. Pieces of two words there would remove much of it, but one piece in five would then have only one or two words, so this was not adopted. Simply asking when 2 s are left, with the 4.5 s limit, is as good in the simulation; the measured way was chosen because it follows numbers, long words and the speed of the voice.

Seventh run, commit `da701bb`, rows 1 to 34.

| Four questions, each setting once | Rows 32 and 34 off | Row 32 on | Rows 32 and 34 on |
|---|---|---|---|
| Steps during answers, finished after (median / 95 %) | 57.3 / 66.0 ms | 59.0 / 69.0 ms | 57.5 / 66.6 ms |
| Steps above 80 ms | 0 of 1,360 | 7 of 1,379 | 0 of 1,126 |
| Silence inside answers (longest) | 11.0 s (1.35 s) | 12.6 s (1.77 s) | 6.9 s (1.27 s) |
| Silence per 100 s of speech, pauses | 11.5 s, 25 | 13.1 s, 24 | 8.0 s, 11 |
| First audio: trains, moon, rain, web search | 3.2, 2.4, 2.2, 7.9 s | 2.9, 2.4, 2.4, 6.6 s | 3.0, 2.8, 2.2, 3.6 s |
| Base model, tokens per second while writing | 3.5 | 3.2 | 3.7 |
| GPU memory | 12.1 GB | 12.1 GB | 12.1 GB |

* Row 34 works, but less than simulated (8.0 s instead of 3.3 s per 100 s). The base model wrote more slowly than in the simulation, so often the words were missing, not the request.
* Row 32 cannot be judged by this run: no late step came from a memory clean-up in any of the three, also not with the row off. The seven late steps came from a slow start of the thinker on the CPU.
* The web answer was faster in the last column because the search took 0.35 instead of 0.8 to 0.9 s and the first word came sooner after it. Nothing shows that row 34 is the reason.
* 13 scenarios (Section 14c): 11 passed, 2 warnings, checked against the raw events. Silent after 0.32 to 0.61 s. Row 33 works. "The capital city / of France is Paris." had a pause of 1.31 s. Steps 58.1 / 66.0 ms, none of 1,035 above 80 ms.
* The answer about the moon is still wrong, and late in the session "Tell me what you know about trains" was answered with how trains brake.

Row 35, **on a CPU, not a GPU measurement.**

* Is the audio the same? The real Qwen3-TTS 0.6B, through the real `speech_worker.py` and `tts_engine.py` (talker in bfloat16, audio decoder in float32): three pieces spoken streamed and whole with the same random numbers have the same length and differ by at most 1 of 32,768. At the joins the signal moves less than it does elsewhere. Recorded speech of Aiden, decoded from its first 5 to 50 frames: the same to 0.1 of 32,768. Decoded without its past it differs by 16 % of full volume, so the past must always be included, and it is.
* In bfloat16, as on the GPU, rounding alone is up to 1.9 % of full volume (0.2 % typical). Whether a GPU rounds differently for different lengths has to be seen there; the check at the start decides.
* Through the two real processes, with a voice that only waits as long as the RTX 5090 needs: first sound of a piece after 0.39 instead of 0.95 s; after Stop no further part.
* Simulation as for row 34, but with a slower base model (300 to 380 ms per token), which gives 7.0 s of silence per 100 s of speech where the seventh run had 8.0 s. Streamed: 2.6 to 3.3 s, and first audio 0.3 to 0.5 s earlier. Words that come late still cause pauses, and with a base model as slow as 350 to 450 ms per token most of the silence stays (11.3 s, then 8.2 to 10.1 s). Asking for pieces later, because the sound now comes sooner, brought nothing and was not adopted.
* Each part costs one more run of the audio decoder, about four per piece. What that does to the 80 ms steps can only be measured on the GPU.

Eighth run, commit `d046ca3`, rows 1 to 35.

| Four questions, each way twice | Row 35 off | Row 35 on |
|---|---|---|
| First audio, median without the web question | 2.19 s, 2.50 s | 1.61 s, 1.97 s |
| Work until a piece is first heard | 1,142 ms, 1,224 ms | 403 ms, 403 ms |
| Steps during answers, finished after (median / 95 %) | 56.1 / 68.5 ms, 54.3 / 62.5 ms | 55.3 / 63.3 ms, 58.0 / 68.0 ms |
| Steps above 80 ms | 0 of 1,070, 0 of 1,023 | 0 of 1,066, 0 of 1,204 |
| Silence per 100 s of speech | 3.8 s, 2.9 s | 2.3 s, 3.8 s |
| Base model, tokens per second while writing | 3.8, 4.5 | 3.5, 3.0 |
| Voice, work per second of speech | 0.64 s, 0.61 s | 0.70 s, 0.69 s |
| First audio of the web question | 6.3 s, 3.1 s | 6.7 s, 9.1 s |
| GPU memory | 12.1 GB, 12.1 GB | 12.5 GB, 12.6 GB |

* Row 35 works: first audio is about 0.5 s earlier, as simulated. No part came late inside any of the 104 pieces, and the early parts differ from the whole by at most 0.28 % of full volume. bfloat16 differed by 1.6 % at the start, so the decoder runs in float32, as planned.
* Less silence is **not** shown: the two runs with the same setting differ more than the two settings. Tokens per second were lower with streaming in both runs.
* 13 scenarios (Section 14c, row 35 on): 13 passed, no warning, checked against the raw events. Silent after 0.36 to 0.61 s. 2 pauses, 0.56 s together. Steps 55 / 65 ms, none of 781 above 80 ms.
* The pauses that are left come from words that are missing, not from the voice.
* The web answer is the slowest part: search 0.1 to 2.1 s, then 1.7 to 4.9 s until the first word, then 1.3 to 2.2 s until it is heard. Why some runs are 2 s faster is only partly known: in the fastest one a token needed less work (55 instead of 70 ms). The log did not say how long reading took; it does now (`[base] result to first word`).
* The answer about the moon is still wrong.

Rows 36 and 37, **counted on a CPU, not a GPU measurement** (real tokenizer and code, the Eiffel Tower result, a scripted model instead of Qwen):

| | Before | Row 36 | Row 37 | Both |
|---|---|---|---|---|
| Tokens to read after the result (parts) | 647 (7) | 250 (3) | 647 (7) | 250 (3) |
| Tokens to write until the first piece of speech | 12 | 12 | 6 | 6 |
| Tokens to write until "330 meters" | 16 | 16 | 12 | 12 |

Six tokens less are 1.5 to 2 s at the measured 0.25 to 0.34 s per token. What four parts less are worth was never measured. Eight faults put into the new code on purpose (no number check, nothing held back, numbers checked only against what was read, ...) are all found by the tests.

**Not run on a GPU yet:** rows 36 and 37. Section 14d of the notebook asks the four questions and three more web questions, twice before and twice after, and shows reading and writing separately. Whether the answers stay as good with the shorter result can only be seen there. Section 14c repeats the spoken scenarios.

## Known limits

* The thinker is an early checkpoint. It still makes wrong statements, leaves words out and starts sentences badly. It also keeps talking after the answer is complete, until it repeats itself (row 19). The first answer of a conversation is usually better than the following ones.
* A message typed while Aiden speaks stops the reply but was answered in only one of three replays: the thinker reacts to the sound of a voice. Speaking, or typing after the reply, avoids this.
* With `qwen3tts` the thinker does not hear the content of its own speech. To hear itself it needs a voice within about 0.3 s, or training with longer delays.
* Interruptions are recognised from interim transcripts about every 0.2 s, so Aiden needs about half a second to fall silent (CPU measurement). The Stop button is immediate.
* "Yes" after a statement that is no question and no offer gets no answer (row 28).
* A misheard command is not a command: "Stop" heard as "Stuff" becomes a question.
* "Stop" in quotes at the end of a request ("What does the red sign say? Stop.") takes the request back.
* After Stop the thinker forgets the stopped question as well (row 21).
* `base`: it is a 2B model. Answers are sensible but not always right, and it sometimes says it cannot check something instead of using a tool ("What is the weather in Paris tomorrow?" in one test).
* `base`: numbers are only checked against tool results. Facts from the model's own memory are not checked.
* "On topic" in the tests is a keyword check, not a check of facts.
* The talker bridge is bypassed, not repaired.
