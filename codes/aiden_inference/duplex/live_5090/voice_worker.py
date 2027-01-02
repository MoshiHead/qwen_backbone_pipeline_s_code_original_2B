"""Voice worker: Aiden TTS + ASR with per-word causal prosody (codec_bench/env).

JSONL protocol on stdin/stdout.

  TTS  in : {"op":"tts","id":3,"text":"Sure, let me check."}
       out: {"id":3,"sr":24000,"ms":412,"dur":1.8,"audio_b64":"<wav>"}

  ASR  in : {"op":"asr","id":4,"wav_b64":"<16k mono wav>"}
       out: {"id":4,"text":"check the weather in berlin",
             "words":[{"w":"check","t0":0.12,"t1":0.41,"vec_b64":"<512 f16>"}], "ms":310}

The words carry the pooled causal Mimi vector over exactly the span the trainer uses
(word_start-0.08 .. word_end+0.16). That is what lets a live voice turn use the same
PROSODY-marker prompt shape as training instead of a clean-text fallback.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

TTS_MODEL = os.environ.get('AIDEN_TTS_MODEL', '/workspace/chroma_duplex_demo/models/qwen3_tts_1.7b_customvoice')
ASR_PATH = os.environ.get('AIDEN_ASR_MODEL', '/workspace/speech_comparison/models/asr_evaluation/models--mobiuslabsgmbh--faster-whisper-large-v3-turbo/snapshots/0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf')
MIMI_CKPT = os.environ.get('AIDEN_MIMI_CKPT', '/workspace/speech_comparison/models/personaplex/tokenizer-e351c8d8-checkpoint125.safetensors')
MOSHI_SRC = os.environ.get('AIDEN_MOSHI_SRC', '/workspace/speech_comparison/src/personaplex')
MOONSHINE_MODEL = os.environ.get('AIDEN_MOONSHINE_MODEL', '/workspace/fd_work/models/moonshine-streaming-small')
SR = 24000
FRAME_RATE = 12.5
MIMI_CHUNK = 1920 * 10
INSTRUCT = ('Lively, warm, conversational American English. Natural pacing, '
            'a slight smile in the voice, clear articulation.')


def wav_bytes(w, sr):
    buf = io.BytesIO()
    sf.write(buf, np.asarray(w, dtype=np.float32).reshape(-1), sr,
             format='WAV', subtype='PCM_16')
    return buf.getvalue()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('lane', choices=('tts', 'input'))
    parser.add_argument('--asr-backend', choices=('faster-whisper', 'moonshine'),
                        default='faster-whisper')
    parser.add_argument('--no-prosody', action='store_true',
                        help='skip native-unused Mimi word prosody vectors')
    args = parser.parse_args()
    t0 = time.time()
    asr = ms_model = ms_proc = mimi = None
    if args.lane == 'tts':
        from qwen_tts import Qwen3TTSModel
        tts = Qwen3TTSModel.from_pretrained(TTS_MODEL, device_map='cuda:0',
                                            dtype=torch.bfloat16,
                                            attn_implementation='sdpa', local_files_only=True)
    else:
        if args.asr_backend == 'moonshine':
            from transformers import (AutoProcessor,
                                      MoonshineStreamingForConditionalGeneration)
            ms_proc = AutoProcessor.from_pretrained(MOONSHINE_MODEL,
                                                    local_files_only=True)
            ms_model = MoonshineStreamingForConditionalGeneration.from_pretrained(
                MOONSHINE_MODEL, local_files_only=True, dtype=torch.float16).cuda().eval()
        else:
            from faster_whisper import WhisperModel
            asr = WhisperModel(ASR_PATH, device='cuda', compute_type='int8_float16')
        if not args.no_prosody:
            sys.path.insert(0, MOSHI_SRC)
            from moshi.models.loaders import get_mimi
            mimi = get_mimi(Path(MIMI_CKPT), device='cuda')
            mimi.set_num_codebooks(8)
            mimi.eval()

    @torch.no_grad()
    def moonshine_text(mono):
        feats = ms_proc(mono.astype('float32'), sampling_rate=16000,
                        return_tensors='pt')
        feats = {k: (v.cuda().to(torch.float16) if v.is_floating_point()
                     else v.cuda()) for k, v in feats.items()}
        max_length = max(16, int(len(mono) * 6.5 / 16000.0) + 8)
        ids = ms_model.generate(**feats, max_length=max_length)
        return ms_proc.decode(ids[0], skip_special_tokens=True).strip()

    def synthesize(text):
        return tts.generate_custom_voice(text=text, language='English', speaker='Aiden',
                                         instruct=INSTRUCT, max_new_tokens=256,
                                         do_sample=False)

    def synth_batch(texts):
        n = len(texts)
        return tts.generate_custom_voice(text=list(texts), language='English',
                                         speaker=['Aiden'] * n,
                                         instruct=[INSTRUCT] * n,
                                         max_new_tokens=256, do_sample=False)

    @torch.no_grad()
    def prosody(x16):
        """Causal Mimi latents for a finished utterance -> (frames, n)."""
        import librosa
        x24 = librosa.resample(x16, orig_sr=16000, target_sr=SR, res_type='soxr_hq')
        x24 = np.ascontiguousarray(x24, dtype=np.float32)
        try:
            mimi.reset_streaming()
        except ValueError:
            pass
        mimi.streaming_forever(1)
        outs = []
        for i in range(0, len(x24), MIMI_CHUNK):
            c = x24[i:i + MIMI_CHUNK]
            if len(c) < MIMI_CHUNK:
                c = np.pad(c, (0, MIMI_CHUNK - len(c)))
            outs.append(mimi.encode_to_latent(
                torch.from_numpy(np.ascontiguousarray(c))[None, None].cuda(),
                quantize=False)[0].float().cpu())
        try:
            mimi.reset_streaming()
        except ValueError:
            pass
        lat = torch.cat(outs, dim=-1)
        keep = int(len(x16) // 1280)  # only complete 80 ms frames
        return lat[:, :keep].numpy()

    if args.lane == 'tts':
        synthesize('Hello.')
    else:
        silence = np.zeros(8000, dtype=np.float32)
        if args.asr_backend == 'moonshine':
            moonshine_text(silence)
        else:
            list(asr.transcribe(silence, beam_size=1, language='en', word_timestamps=True)[0])
        if not args.no_prosody:
            prosody(silence)
    gate, gate_status = None, 'not used'
    if args.lane == 'input':
        import speech_gate
        gate, gate_status = speech_gate.load()
    print(json.dumps({'ready': True, 'lane': args.lane, 'speech_gate': gate_status,
                      'asr_backend': args.asr_backend if args.lane == 'input' else None,
                      'prosody': bool(mimi is not None),
                      'warm_s': round(time.time() - t0, 2)}), flush=True)

    def vector(lat):
        return base64.b64encode(lat.mean(axis=1).astype(np.float16).tobytes()).decode()

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except ValueError:
            continue
        op, rid = req.get('op'), req.get('id')
        t0 = time.time()
        try:
            if args.lane == 'tts' and op == 'tts':
                texts = req.get('texts')
                if texts is None:
                    texts = [req.get('text') or '']
                texts = [t.strip() for t in texts if t and t.strip()]
                if not texts:
                    print(json.dumps({'id': rid, 'error': 'empty'}), flush=True)
                    continue
                # One batched call: the model is slow per sentence (~1x real time),
                # so batching is what lets audio arrive ahead of playback.
                try:
                    if len(texts) == 1:
                        # single-clause path is ~2x faster than the list API
                        wavs, sr = synthesize(texts[0])
                    else:
                        wavs, sr = synth_batch(texts)
                except Exception:
                    wavs, sr = [synthesize(t)[0][0] for t in texts], SR
                audios = []
                for w in wavs:
                    w = np.asarray(w, dtype=np.float32).reshape(-1)
                    if sr != SR:
                        import torchaudio
                        w = torchaudio.functional.resample(
                            torch.from_numpy(w), sr, SR).numpy()
                    audios.append({'dur': round(len(w) / SR, 3),
                                   'audio_b64': base64.b64encode(wav_bytes(w, SR)).decode()})
                out = {'id': rid, 'sr': SR, 'audios': audios,
                       'ms': round((time.time() - t0) * 1000, 1)}
                if len(audios) == 1:
                    out.update(audio_b64=audios[0]['audio_b64'], dur=audios[0]['dur'])
                print(json.dumps(out), flush=True)
            elif args.lane == 'input' and op in ('asr', 'onset', 'partial'):
                raw = base64.b64decode(req.get('wav_b64') or '')
                w, sr = sf.read(io.BytesIO(raw), dtype='float32', always_2d=True)
                mono = w.mean(axis=1) if w.shape[1] > 1 else w[:, 0]
                if sr != 16000:
                    import librosa
                    mono = librosa.resample(mono, orig_sr=sr, target_sr=16000)
                mono = np.ascontiguousarray(mono, dtype=np.float32)
                # Bound the buffer: a barge-in can leave minutes of audio queued and
                # the decoder's memory grows with length. 30 s is far beyond any turn.
                mono = mono[-30 * 16000:]
                if op == 'onset':
                    if mimi is None:
                        print(json.dumps({'id': rid, 'vec': None}), flush=True)
                        continue
                    lat = prosody(mono)
                    print(json.dumps({'id': rid, 'vec': vector(lat) if lat.shape[1] else None}),
                          flush=True)
                    continue
                # A click or a tone also passes the server's loudness check, and a recogniser
                # then invents a word for it. Final transcripts start turns, so check first.
                if op == 'asr' and gate is not None:
                    info = gate.check(mono)
                    if not info['speech']:
                        print(json.dumps({'id': rid, 'text': '', 'words': [], 'vad': info,
                                          'ms': round((time.time() - t0) * 1000, 1)}), flush=True)
                        continue
                if args.asr_backend == 'moonshine':
                    text = moonshine_text(mono)
                    out = {'id': rid, 'text': text,
                           'ms': round((time.time() - t0) * 1000, 1),
                           'backend': 'moonshine'}
                    if op == 'asr':
                        out['words'] = []
                    elif gate is not None:       # only real speech may interrupt Aiden
                        out['speech'] = gate.check(mono)['speech']
                    print(json.dumps(out), flush=True)
                    continue
                segs, _ = asr.transcribe(mono, beam_size=1, language='en',
                                          vad_filter=True,
                                          condition_on_previous_text=False,
                                          word_timestamps=op == 'asr')
                # Whisper's decoder allocates per utterance; on a 32 GB card shared with
                # the thinker and TTS that peak was enough to OOM the lane.
                torch.cuda.empty_cache()
                if op == 'partial':
                    text = ' '.join(s.text.strip() for s in segs if s.no_speech_prob < .6)
                    print(json.dumps({'id': rid, 'text': text,
                                      'ms': round((time.time() - t0) * 1000, 1)}), flush=True)
                    continue
                words, pieces = [], []
                for s in segs:
                    if s.no_speech_prob >= 0.6 or s.avg_logprob < -1.0:
                        continue
                    for wd in s.words or []:
                        txt = (wd.word or '').strip()
                        if txt:
                            pieces.append(txt)
                            words.append({'w': txt, 't0': float(wd.start),
                                          't1': float(wd.end)})
                text = ' '.join(pieces)
                if words and mimi is not None:
                    lat = prosody(mono)
                    nf = lat.shape[1]
                    for wd in words:
                        f0 = max(0, int((wd['t0'] - 0.08) * FRAME_RATE))
                        f1 = min(nf, int((wd['t1'] + 0.16) * FRAME_RATE))
                        if f1 > f0:
                            wd['vec_b64'] = vector(lat[:, f0:f1])
                print(json.dumps({'id': rid, 'text': text, 'words': words,
                                  'ms': round((time.time() - t0) * 1000, 1)}), flush=True)
            elif op == 'ping':
                print(json.dumps({'pong': True}), flush=True)
            else:
                print(json.dumps({'id': rid, 'error': f'unknown op {op}'}), flush=True)
        except Exception as exc:
            print(json.dumps({'id': rid, 'error': repr(exc)[:400]}), flush=True)


if __name__ == '__main__':
    main()

