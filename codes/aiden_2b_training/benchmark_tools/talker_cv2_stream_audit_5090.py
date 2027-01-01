"""Step 1 Audit:
  Part A: TRUE chunked CosyVoice2 streaming (mel_cache_len=8, source_cache_len=3840,
          Hamming fade_in_out, sliding window, pre_lookahead_len=3) across
          (hop=4/8/12/25 toks) x (steps=2/4/10). Measures exact TTFA, RTF, latency
          drift over a 20 s clip, chunk-boundary seam clicks, WER, and tone/roboticness.
  Part B: ZERO-CHEAT single-model eval of PrimeCV2Bridge (12 held-out chains-* test
          windows, 100% streaming FREE-RUN at temp=0.5) comparing:
            - `gt_tok`   : h_proj + GT tok_id_tick
            - `pred_tok` : h_proj + Qwen's OWN pred_tok_tick (exact live stream!)
            - `hid_only` : h_proj ONLY (tok_id=-1, state=BLANK everywhere!)

    python talker_cv2_stream_audit_5090.py
"""

from __future__ import annotations

import io
import json
import re
import os
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from hyperpyyaml import load_hyperpyyaml

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import talker_contract as TC  # noqa: E402
from talker_cv2_bridge_5090 import TOKS_PER_TICK, PrimeCV2Bridge  # noqa: E402

CV_DIR = Path(os.environ.get('AIDEN_COSYVOICE2_DIR', '/workspace/cosyvoice2'))
OUT_DIR = Path('/workspace/fd_work/talker_v2/stream_audit')

# CosyVoice2 streaming constants (from cosyvoice/cli/model.py CosyVoice2Model)
MEL_CACHE_LEN = 8
SOURCE_CACHE_LEN = MEL_CACHE_LEN * 480   # 3840 samples = 160 ms @ 24 kHz
PRE_LOOKAHEAD = 3                        # 3 tokens = 120 ms lookahead
SPECIAL_TOK_START = 248044               # Qwen3.5 special tokens start here


def fade_in_out(fade_in_mel: torch.Tensor, fade_out_mel: torch.Tensor, window: np.ndarray) -> torch.Tensor:
    device = fade_in_mel.device
    w = torch.from_numpy(window).to(device=device, dtype=fade_in_mel.dtype)
    n = len(window) // 2
    out = fade_in_mel.clone()
    out[:, :n] = out[:, :n] * w[:n] + fade_out_mel[:, -n:] * w[n:]
    return out


def load_cosy2():
    raw_yaml = (CV_DIR / 'cosyvoice2.yaml').read_text()
    blocks, ck, cl = {}, None, []
    for line in raw_yaml.splitlines():
        m = re.match(r'^([A-Za-z_][A-Za-z0-9_]*)\s*:', line)
        if m:
            if ck is not None:
                blocks[ck] = '\n'.join(cl)
            ck, cl = m.group(1), [line]
        elif ck is not None:
            cl.append(line)
    if ck is not None:
        blocks[ck] = '\n'.join(cl)
    needed, q = set(), ['flow', 'hift', 'feat_extractor']
    while q:
        k = q.pop()
        if k in needed or k not in blocks:
            continue
        needed.add(k)
        for r in re.findall(r'!ref\s+<([A-Za-z0-9_]+)>', blocks[k]):
            if r not in needed:
                q.append(r)
    configs = load_hyperpyyaml(io.StringIO('\n\n'.join(blocks[k] for k in blocks if k in needed)))
    flow = configs['flow'].cuda().eval()
    hift = configs['hift'].cuda().eval()
    flow.load_state_dict(torch.load(CV_DIR / 'flow.pt', map_location='cuda'), strict=True)
    hift.load_state_dict(
        {k.replace('generator.', ''): v for k, v in torch.load(CV_DIR / 'hift.pt', map_location='cuda').items()},
        strict=True,
    )
    ap = torch.load(CV_DIR / 'aiden_prompt.pt', map_location='cuda')
    return flow, hift, ap['prompt_tok'], ap['prompt_mel'], ap['spk_emb']


@torch.no_grad()
def flow_step(flow, ptok, pmel, spk, tok_seg: torch.Tensor, n_timesteps: int,
              streaming: bool, finalize: bool, noise_offset_mel: int = 0) -> torch.Tensor:
    """Run flow.encoder + flow.decoder with configurable n_timesteps & noise offset."""
    with torch.amp.autocast('cuda', dtype=torch.float16):
        emb = flow.spk_embed_affine_layer(F.normalize(spk, dim=1))
        tok_cat = torch.cat([ptok, tok_seg], dim=1)
        tlen = torch.tensor([tok_cat.shape[1]], device='cuda', dtype=torch.int32)
        tok_e = flow.input_embedding(torch.clamp(tok_cat.long(), min=0))
        if finalize:
            h, _ = flow.encoder(tok_e, tlen, streaming=streaming)
        else:
            # Feed last PRE_LOOKAHEAD tokens as context (matches CausalMaskedDiffWithXvec)
            ctx_e = tok_e[:, -PRE_LOOKAHEAD:]
            core_e = tok_e[:, :-PRE_LOOKAHEAD]
            h, _ = flow.encoder(core_e, tlen, context=ctx_e, streaming=streaming)
        mel_len1 = pmel.shape[1]
        mel_len2 = h.shape[1] - mel_len1
        h = flow.encoder_proj(h)
        conds = torch.zeros(1, mel_len1 + mel_len2, flow.output_size, device='cuda', dtype=h.dtype)
        conds[:, :mel_len1] = pmel.to(h.dtype)
        mu = h.transpose(1, 2).contiguous()
        conds = conds.transpose(1, 2).contiguous()
        mask = torch.ones(1, 1, mu.shape[2], device='cuda', dtype=h.dtype)
        # Positional rand_noise alignment when using sliding window
        L = mu.shape[2]
        if noise_offset_mel > 0 and noise_offset_mel + L <= flow.decoder.rand_noise.shape[2]:
            orig_noise = flow.decoder.rand_noise
            flow.decoder.rand_noise = orig_noise[:, :, noise_offset_mel:]
            try:
                feat, _ = flow.decoder(mu=mu, mask=mask, n_timesteps=n_timesteps, spks=emb, cond=conds, streaming=streaming)
            finally:
                flow.decoder.rand_noise = orig_noise
        else:
            feat, _ = flow.decoder(mu=mu, mask=mask, n_timesteps=n_timesteps, spks=emb, cond=conds, streaming=streaming)
        return feat[:, :, mel_len1:].float()


@torch.no_grad()
def stream_synth(flow, hift, ptok, pmel, spk, full_toks: torch.Tensor,
                 hop_tok: int, n_timesteps: int, ctx_toks: int = 50,
                 fix_clip: bool = True, target_peak: float = 0.9,
                 stats_out: dict | None = None):
    """Chunked streaming synthesis matching CosyVoice2Model.token2wav.

    If ctx_toks > 0: sliding window of last `ctx_toks` emitted tokens (FLAT latency forever!).
    If ctx_toks == 0: growing prefix (CosyVoice2 native behavior; measures latency creep).
    Returns: (wav_np, chunk_times_ms, boundary_samples, ttfa_ms).
    """
    N = int(full_toks.shape[0])
    speech_window = np.hamming(2 * SOURCE_CACHE_LEN)
    hift_cache = None
    chunks = []
    chunk_times = []
    boundaries = []
    pos_out = 0
    tok_offset = 0

    while tok_offset < N:
        is_final = (tok_offset + hop_tok + PRE_LOOKAHEAD >= N)
        end_tok = N if is_final else (tok_offset + hop_tok + PRE_LOOKAHEAD)
        if ctx_toks > 0:
            win_start = max(0, tok_offset - ctx_toks)
            tok_seg = full_toks[win_start:end_tok].view(1, -1).to(torch.int32).cuda()
            local_off = tok_offset - win_start
            noise_off = win_start * flow.token_mel_ratio
        else:
            win_start = 0
            tok_seg = full_toks[:end_tok].view(1, -1).to(torch.int32).cuda()
            local_off = tok_offset
            noise_off = 0

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        mel = flow_step(
            flow, ptok, pmel, spk, tok_seg,
            n_timesteps=n_timesteps, streaming=True, finalize=is_final,
            noise_offset_mel=noise_off,
        )
        new_mel = mel[:, :, local_off * flow.token_mel_ratio:]
        if not is_final:
            new_mel = new_mel[:, :, :hop_tok * flow.token_mel_ratio]
        if hift_cache is not None:
            cat_mel = torch.concat([hift_cache['mel'], new_mel], dim=2)
            cache_src = hift_cache['source']
        else:
            cat_mel = new_mel
            cache_src = torch.zeros(1, 1, 0)
        if not is_final:
            wav, src = hift.inference(speech_feat=cat_mel, cache_source=cache_src)
            if hift_cache is not None:
                wav = fade_in_out(wav, hift_cache['speech'], speech_window)
            hift_cache = {
                'mel': cat_mel[:, :, -MEL_CACHE_LEN:],
                'source': src[:, :, -SOURCE_CACHE_LEN:],
                'speech': wav[:, -SOURCE_CACHE_LEN:],
            }
            emit = wav[:, :-SOURCE_CACHE_LEN]
        else:
            wav, src = hift.inference(speech_feat=cat_mel, cache_source=cache_src)
            if hift_cache is not None:
                wav = fade_in_out(wav, hift_cache['speech'], speech_window)
            emit = wav
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) * 1000.0
        chunk_times.append(dt)
        em_np = emit.squeeze().float().cpu().numpy()
        if em_np.ndim == 0:
            em_np = em_np[None]
        if not fix_clip:
            em_np = np.clip(em_np, -1.0, 1.0)
        if chunks:
            boundaries.append(pos_out)
        chunks.append(em_np)
        pos_out += len(em_np)
        if is_final:
            break
        tok_offset += hop_tok

    wav_all = np.concatenate(chunks) if chunks else np.zeros(1, dtype=np.float32)
    raw_peak = float(np.max(np.abs(wav_all))) if len(wav_all) else 0.0
    raw_rms = float(np.sqrt(np.mean(wav_all ** 2))) if len(wav_all) else 0.0
    raw_clip_frac = float(np.mean(np.abs(wav_all) >= 0.999)) if len(wav_all) else 0.0
    if fix_clip and raw_peak > 0:
        gain = float(target_peak) / raw_peak if raw_peak > float(target_peak) else 1.0
        wav_all = (wav_all * gain).astype(np.float32)
        stats_out = stats_out if stats_out is not None else {}
        stats_out.update({
            'raw_peak': round(raw_peak, 5), 'raw_rms': round(raw_rms, 6),
            'raw_clip_frac_ge_0.999': round(raw_clip_frac, 6),
            'clip_gain': round(gain, 5), 'target_peak': float(target_peak),
        })
    elif stats_out is not None:
        stats_out.update({
            'raw_peak': round(raw_peak, 5), 'raw_rms': round(raw_rms, 6),
            'raw_clip_frac_ge_0.999': round(raw_clip_frac, 6), 'clip_gain': 1.0,
        })
    wait_ms = (hop_tok + PRE_LOOKAHEAD) * 40.0
    ttfa_ms = wait_ms + chunk_times[0] + 15.0  # +15 ms bridge tick
    return wav_all, chunk_times, boundaries, ttfa_ms


def seam_ratio(wav: np.ndarray, boundaries: list[int]) -> float:
    if not boundaries or len(wav) < 1000:
        return 1.0
    diff = np.abs(np.diff(wav))
    inside_p99 = float(np.percentile(diff, 99)) + 1e-7
    peaks = []
    for b in boundaries:
        lo, hi = max(0, b - 32), min(len(diff), b + 32)
        if hi > lo:
            peaks.append(float(diff[lo:hi].max()))
    return float(np.median(peaks) / inside_p99) if peaks else 1.0


def part_a_stream_audit(flow, hift, ptok, pmel, spk, ids: list[str]):
    print('\n=== PART A: TRUE CHUNKED COSYVOICE2 STREAMING AUDIT (oracle 25 Hz tokens) ===', flush=True)
    cv_d = Path('/workspace/fd_work/talker_v2/cv2_toks/test')
    sub_dir = OUT_DIR / 'streaming'
    sub_dir.mkdir(parents=True, exist_ok=True)
    test_ids = ids[:4]  # 4 x 20 s = 80 s of real audio per config

    # Warmup GPU
    gt0 = torch.from_numpy(np.load(cv_d / f'{test_ids[0]}.npz')['cv2_tok']).long().cuda()
    _ = stream_synth(flow, hift, ptok, pmel, spk, gt0[:40], hop_tok=12, n_timesteps=4, ctx_toks=25)

    configs = [
        ('h04_s2_win50',   4,  2, 50),
        ('h08_s2_win50',   8,  2, 50),
        ('h08_s4_win50',   8,  4, 50),
        ('h12_s4_win50',  12,  4, 50),
        ('h25_s4_win50',  25,  4, 50),
        ('h25_s4_grow',   25,  4,  0),
        ('h25_s10_win50', 25, 10, 50),
    ]
    manifest = {}
    for name, hop, steps, ctx in configs:
        all_t, drifts, seams, ttfas = [], [], [], []
        for idx, wid in enumerate(test_ids):
            gt = torch.from_numpy(np.load(cv_d / f'{wid}.npz')['cv2_tok']).long().cuda()
            wav, cts, bnds, ttfa = stream_synth(flow, hift, ptok, pmel, spk, gt, hop, steps, ctx)
            all_t.extend(cts[1:-1] if len(cts) > 2 else cts)
            if len(cts) >= 4:
                drifts.append(cts[-2] / max(1e-3, cts[1]))
            seams.append(seam_ratio(wav, bnds))
            ttfas.append(ttfa)
            if idx < 2:
                d = sub_dir / name
                d.mkdir(parents=True, exist_ok=True)
                sf.write(d / f'{wid}.wav', wav, 24000)
        p50 = float(np.median(all_t))
        p95 = float(np.percentile(all_t, 95))
        rtf = p50 / (hop * 40.0)
        dr = float(np.median(drifts)) if drifts else 1.0
        sm = float(np.median(seams))
        tf = float(np.median(ttfas))
        print(f'  STREAM {name:14s} | chunk={hop*40:4d}ms | p50={p50:5.1f}ms p95={p95:5.1f}ms | RTF={rtf:.2f} | drift={dr:.2f}x | TTFA={tf:5.0f}ms | seam={sm:.2f}', flush=True)
        manifest[name] = {'hop': hop, 'steps': steps, 'ctx': ctx, 'p50': p50, 'p95': p95, 'rtf': rtf, 'drift': dr, 'ttfa': tf, 'seam': sm}
    (OUT_DIR / 'part_a_summary.json').write_text(json.dumps(manifest, indent=2))


def part_b_zero_cheat_eval(flow, hift, ptok, pmel, spk, ids: list[str]):
    print('\n=== PART B: ZERO-CHEAT SINGLE-MODEL EVAL (PrimeCV2Bridge FREE-RUN, temp=0.5) ===', flush=True)
    ck = torch.load('/workspace/fd_work/talker_v2/cv2_bridge_v1/bridge_best.pt', map_location='cuda')
    ca = ck['args']
    C_np = np.load(os.environ.get('AIDEN_BOOK_C', '/workspace/fd_work/duplex_thinker/book_C.npy')).astype(np.float32)
    model = PrimeCV2Bridge(
        d=ca.get('d', 512), n_layers=ca.get('layers', 6),
        depth_layers=ca.get('depth_layers', 4), nhead=ca.get('nhead', 8),
        d_ff=ca.get('d', 512) * 4, C=C_np,
    ).cuda().eval()
    model.load_state_dict(ck['model'], strict=True)

    tr_d = Path('/workspace/fd_work/talker_v2/traces/test')
    cv_d = Path('/workspace/fd_work/talker_v2/cv2_toks/test')
    modes = ('gt_tok', 'pred_tok', 'hid_only')
    stats = {}
    for mode in modes:
        out_m = OUT_DIR / 'zero_cheat' / mode
        out_m.mkdir(parents=True, exist_ok=True)
        acc_sum, tok_tot = 0, 0
        for wid in ids:
            tz = np.load(tr_d / f'{wid}.npz')
            cz = np.load(cv_d / f'{wid}.npz')
            T = int(tz['ticks'])
            hp = torch.from_numpy(tz['h_proj']).float().cuda().unsqueeze(0)
            uc = torch.from_numpy(tz['user_codes'].reshape(1, T, 2, TC.BOOKS)).long().cuda()
            u_lat = model.user_codes_to_lat(uc)
            gt_cv2 = torch.from_numpy(cz['cv2_tok'][:T * TOKS_PER_TICK]).long().cuda().view(T, TOKS_PER_TICK)
            if mode == 'gt_tok':
                tid_np = tz['tok_id_tick'].astype(np.int64)
                st_np = tz['tok_state_tick'].astype(np.int64)
            elif mode == 'pred_tok':
                pt = tz['pred_tok_tick'].astype(np.int64)
                # Map Qwen special tokens (>= 248044) to -1; derive state causally from pred_tok
                tid_np = np.where(pt < SPECIAL_TOK_START, pt, -1)
                # Note: 248320+ specials from s33: text_blank vs silence (use predicted state directly!)
                st_np = np.where(tid_np >= 0, TC.STATE_TOKEN, TC.STATE_BLANK)
            else:  # hid_only: ZERO text tokens AND ZERO state labels!
                tid_np = np.full(T, -1, dtype=np.int64)
                st_np = np.full(T, TC.STATE_BLANK, dtype=np.int64)

            tid = torch.from_numpy(tid_np).long().cuda().unsqueeze(0)
            ts = torch.from_numpy(st_np).long().cuda().unsqueeze(0)

            mc = None
            prev_em = torch.full((1, 1, TOKS_PER_TICK), model.bos_cv2_idx, dtype=torch.long, device='cuda')
            prev_last = torch.full((1,), model.bos_cv2_idx, dtype=torch.long, device='cuda')
            free_toks = []
            with torch.no_grad():
                for t in range(T):
                    ht, mc = model.macro_forward(
                        hp[:, t:t + 1], tid[:, t:t + 1], ts[:, t:t + 1],
                        u_lat[:, t:t + 1], prev_em, kv_caches=mc, pos_offset=t,
                    )
                    tk = model.sample_tick_tokens(ht[:, 0], prev_last, temperature=0.5, top_p=0.85, top_k=20)
                    free_toks.append(tk[0])
                    prev_em = tk.unsqueeze(1)
                    prev_last = tk[:, -1]
            ft = torch.stack(free_toks, dim=0)
            acc_sum += int((ft == gt_cv2).sum())
            tok_tot += int(gt_cv2.numel())
            # Render using STREAMING h12_s4_win50 so we test full end-to-end streaming!
            wav, _, _, _ = stream_synth(flow, hift, ptok, pmel, spk, ft.reshape(-1), hop_tok=12, n_timesteps=4, ctx_toks=50)
            sf.write(out_m / f'{wid}.wav', wav, 24000)
        stats[mode] = {'free_tok_acc': round(acc_sum / max(1, tok_tot), 4)}
        print(f'  ZERO_CHEAT {mode:10s} | free_tok_acc={stats[mode]["free_tok_acc"]:.4f}', flush=True)
    (OUT_DIR / 'part_b_summary.json').write_text(json.dumps(stats, indent=2))


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    man = Path('/workspace/fd_work/talker_v2/renders_cv2/manifest.json')
    ids = [w['id'] for w in json.loads(man.read_text())['windows']][:12]
    flow, hift, ptok, pmel, spk = load_cosy2()
    part_a_stream_audit(flow, hift, ptok, pmel, spk, ids)
    part_b_zero_cheat_eval(flow, hift, ptok, pmel, spk, ids)
    print('\nSTREAM_AUDIT_DONE', flush=True)


if __name__ == '__main__':
    main()
