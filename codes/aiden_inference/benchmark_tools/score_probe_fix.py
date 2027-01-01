import json, re
from pathlib import Path
import numpy as np, soundfile as sf, librosa
from faster_whisper import WhisperModel

ASR_PATH = '/workspace/speech_comparison/models/asr_evaluation/models--mobiuslabsgmbh--faster-whisper-large-v3-turbo/snapshots/0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf'
asr = WhisperModel(ASR_PATH, device='cpu', compute_type='int8', cpu_threads=24)


def norm(s):
    s = str(s or '').lower().replace('\u2019', "'").replace('\u2014', '-').replace('\u2013', '-')
    s = re.sub(r"[^a-z0-9'\- ]+", ' ', s)
    s = re.sub(r'\s+', ' ', s).strip()
    return s


def words(s):
    return [w for w in norm(s).replace("'", '').split() if w]


def wer(ref, hyp):
    r, h = words(ref), words(hyp)
    if not r:
        return 0.0 if not h else 1.0
    dp = list(range(len(h) + 1))
    for i, rw in enumerate(r, 1):
        cur = [i] + [0] * len(h)
        for j, hw in enumerate(h, 1):
            cur[j] = min(dp[j] + 1, cur[j - 1] + 1, dp[j - 1] + (rw != hw))
        dp = cur
    return dp[-1] / len(r)


def tr(path):
    w, sr = sf.read(path, dtype='float32')
    if w.ndim > 1:
        w = w.mean(1)
    if sr != 16000:
        w = librosa.resample(w, orig_sr=sr, target_sr=16000, res_type='soxr_hq')
    ss, _ = asr.transcribe(np.ascontiguousarray(w, dtype=np.float32), beam_size=5,
                           language='en', condition_on_previous_text=False, vad_filter=False)
    return ' '.join(s.text.strip() for s in ss).strip()


root = Path('/workspace/fd_work/validation/talker_fix_probe')
WIN = Path('/workspace/fd_work/duplex_windows_v2/constructed/test')


def expected(wid):
    ev = json.loads((WIN / f'{wid}.events.json').read_text())
    return ' '.join(t['text'] for t in ev.get('turns', [])
                    if t.get('role') == 'agent' and t.get('kind') in ('final', 'pre_tool') and t.get('text')).strip()


rep = json.loads((root / 'report.json').read_text())
for wid, rec in rep.items():
    exp = expected(wid)
    print('WINDOW', wid, 'EXPECTED:', exp)
    for mode, m in rec['modes'].items():
        h = tr(m['wav'])
        print(' ', mode, 'WER', round(wer(exp, h), 3), 'ASR:', h)
    for mode in ('gt_tokens_clip', 'gt_tokens_fixed'):
        p = root / f'{wid}__{mode}.wav'
        if p.exists():
            h = tr(str(p))
            print(' ', mode, 'WER', round(wer(exp, h), 3), 'ASR:', h)
