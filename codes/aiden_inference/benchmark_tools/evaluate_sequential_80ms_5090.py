"""Sequential free-running evaluator for the 80 ms stream_v4 duplex thinker.

This mirrors ``evaluate_sequential_v5_5090.py`` but targets the derived 80 ms
``duplex_windows_v3_80ms`` corpus and the stream_v4 / fpt=1 contract:

* one 80 ms tick per Qwen position (``frames_per_tick=1``);
* scaled wall-clock contract constants (ASR/tool 2 tokens per tick, final
  delay 8 ticks, blank timeout 16 ticks, user run gap 6 ticks, barge gap 6 /
  lookback 2 ticks);
* duplex-only checkpoints with no action/name/fc_ctrl/fc_dec heads;
* LoRA rank/size and the model path are read from the checkpoint.

The model generates its own speech token, floor, and explicit response-control
boundary tick by tick from the KV cache.  Recorded user acoustic codes and
recorded agent feedback codes (conditioned on the feedback policy) remain the
acoustic inputs, exactly like the v5 sequential evaluator.  Every window is
also scored teacher-forced with the same metric code so free-running
degradation is directly visible.

Run modes:
  --sanity <one window>   force reference prev-u and reference state; the
                          sequential KV-cache forward must reproduce the
                          teacher-forced argmax stream.
  default                 free-running generation plus teacher-forced
                          side-by-side on a curated probe set.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import stream_contract_5090 as SC  # noqa: E402
import duplex_thinker_s21_5090 as S21  # noqa: E402
import duplex_thinker_s34_5090 as S34  # noqa: E402
from thinker_metrics_5090 import (  # noqa: E402
    add_match, empty_match, match_events, positive_events, ratio,
)

ROOT_DEFAULT = Path('/workspace/fd_work/duplex_windows_v3_80ms')
CKPT_DEFAULT = '/workspace/fd_work/duplex_thinker/s2b_duplex_80ms_duplexonly_v1/ckpt.pt'

# Curated held-out probe set (constructed/test + sampled/test).  Includes the
# four windows used by the earlier v5 sequential probe (bread/weather/homewalk/
# funny equivalents) plus barge-in, backchannel, correction, echo, structure
# and natural sampled conversations.
DEFAULT_PROBE = [
    ('constructed/test/min-14051ccc-cont_w0', 'continuity'),
    ('constructed/test/sup-06ac78c0_w0', 'continuity'),
    ('constructed/test/warmup-07a63db5_w0', 'continuity'),
    ('constructed/test/bc-27e4c59c-silent_w0', 'continuity'),
    ('constructed/test/barge-1709e09d-yield_w0', 'barge-yield'),
    ('constructed/test/barge-1709e09d-continue_w0', 'barge-continue'),
    ('constructed/test/barge-1d84704d-yield_w0', 'barge-yield'),
    ('constructed/test/barge-1d84704d-continue_w0', 'barge-continue'),
    ('constructed/test/conf-1fc2b4c1-yield_w0', 'barge-yield'),
    ('constructed/test/conf-1fc2b4c1-continue_w0', 'barge-continue'),
    ('constructed/test/min-14051ccc-yield_w0', 'barge-yield'),
    ('constructed/test/bc-27e4c59c-ack_w0', 'bc-ack'),
    ('constructed/test/bc-52e08f71-ack_w0', 'bc-ack'),
    ('constructed/test/bc-52e08f71-silent_w0', 'bc-silent'),
    ('constructed/test/bc-5aecc653-ack_w0', 'bc-ack'),
    ('constructed/test/corr-0151bd68-before_w0', 'corr-before'),
    ('constructed/test/corr-0444ae84-after_w0', 'corr-after'),
    ('constructed/test/corr-14b9e9b3-at_w0', 'corr-at'),
    ('constructed/test/corr-19cb0f70-at_w0', 'corr-at'),
    ('constructed/test/echo-2e9b9ba5_w0', 'echo'),
    ('constructed/test/echo-2f6fc08c_w0', 'echo'),
    ('constructed/test/chains-0de1312e_w0', 'chains'),
    ('constructed/test/chains-0de1312e_w1', 'chains'),
    ('constructed/test/long-031b6cf9_w0', 'long'),
    ('constructed/test/stale-15fe9dbf-expired_w0', 'stale'),
    ('constructed/test/cln-0409a197_w0', 'cln'),
    ('constructed/test/rec-5b638412_w0', 'rec'),
    ('sampled/test/d50014_w0', 'sampled'),
    ('sampled/test/g50014_w0', 'sampled'),
    ('sampled/test/t50035_w0', 'sampled'),
    ('sampled/test/oto_00009_w0', 'sampled'),
    ('sampled/test/rb_00003_w0', 'sampled'),
    ('sampled/test/pc_00031_w0', 'sampled'),
    ('sampled/test/rp0004_w0', 'sampled'),
    ('sampled/test/rprof0010_w0', 'sampled'),
    ('sampled/test/rc0017_w0', 'sampled'),
    ('sampled/test/dg50054_w0', 'sampled'),
]


def token_emb(model, fusion, ids, device) -> torch.Tensor:
    if not ids:
        return torch.zeros((0, model.config.hidden_size), dtype=torch.bfloat16,
                           device=device)
    t = torch.tensor(ids, dtype=torch.long, device=device)
    e = model.model.embed_tokens(t.clamp(max=fusion.base_vocab - 1)).to(torch.bfloat16)
    sp = t >= fusion.base_vocab
    if sp.any():
        e = e.clone()
        e[sp] = fusion.special_emb[t[sp] - fusion.base_vocab].to(e.dtype)
    return e


def decode_ids(ids, tok) -> str:
    return tok.decode([int(x) for x in ids if 0 <= int(x) < SC.SPECIAL_TOK_START],
                      skip_special_tokens=True).strip()


def _norm_words(s: str) -> list[str]:
    return [w for w in re.sub(r"[^a-z0-9' ]+", ' ', str(s).lower()).split() if w]


def wer_words(ref: str, hyp: str) -> float:
    r, h = _norm_words(ref), _norm_words(hyp)
    n, m = len(r), len(h)
    if n == 0 and m == 0:
        return 0.0
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, m + 1):
            cur = dp[j]
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + (0 if r[i - 1] == h[j - 1] else 1))
            prev = cur
    return round(dp[m] / max(1, n), 4)


def _has_run(b: np.ndarray, k: int) -> bool:
    run = 0
    for v in b:
        run = run + 1 if v else 0
        if run >= k:
            return True
    return False


def load_model(ckpt: str, model_path: str = ''):
    C = S21.book_C()
    ck = torch.load(ckpt, map_location='cpu', weights_only=False)
    cargs = ck.get('args') or {}
    mpath = (model_path or ck.get('model_path')
             or '/workspace/chroma_duplex_demo/models/qwen3.5-2b')
    model, tok, fusion, heads, d_model = S21.make_model('both', C, model_path=mpath)
    fusion.no_type_shift = True
    S34.S22.apply_lora(model, int(cargs.get('lora_layers', 24)),
                       int(cargs.get('lora_r', 64)), int(cargs.get('lora_alpha', 128)))
    heads['resp_ctrl'] = S34.make_resp_head(d_model)
    duplex_only = 'action' not in (ck.get('heads') or {})
    if duplex_only:
        heads.pop('action', None)
        heads.pop('name', None)
        fc_dec = None
    else:
        heads['fc_ctrl'] = torch.nn.Linear(d_model, 4, device='cuda', dtype=torch.bfloat16)
        fc_dec = S34.FCPayloadDecoder(d_model=d_model, d=512, n_layers=2, nhead=8).to(
            'cuda', dtype=torch.bfloat16)
    S34.load_s33_into_s34(ckpt, model, fusion, heads, fc_dec)
    del ck
    model.eval(); fusion.eval()
    if fc_dec is not None:
        fc_dec.eval()
    for h in heads.values():
        h.eval()
    return model, tok, fusion, heads, fc_dec, d_model, cargs, duplex_only


def configure_contract(root: Path):
    ns = argparse.Namespace(
        tool_tokens_per_tick=2, asr_tokens_per_tick=2, final_delay_ticks=8,
        frames_per_tick=1)
    S34.configure_tick_contract(root, ns)
    return False  # retime_final stays True (training default)


def build_window(p: Path, tok, cargs: dict):
    contract = str(cargs.get('stream_contract') or SC.STREAM_CONTRACT_VERSION)
    return S21.build_batch(
        [p], tok, True, True,
        stream_contract=contract,
        final_delay_ticks=int(cargs.get('final_delay_ticks', 8)),
        asr_tokens_per_tick=int(cargs.get('asr_tokens_per_tick', 2)),
        retime_final=bool(cargs.get('retime_final', True)),
        tool_tokens_per_tick=int(cargs.get('tool_tokens_per_tick', 2)),
        duplex_only=bool(cargs.get('duplex_only', False)),
    )[0]


def segments_from_stream(resp, tu, tok, blank_id=None):
    """Build response segments from resp_ctrl boundaries and speech tokens."""
    T = len(tu)
    segments = []
    cur = None
    running = False
    for t in range(T):
        rc = int(resp[t])
        v = int(tu[t])
        if rc == int(SC.RESP_START):
            if cur is not None:
                segments.append(cur)
            cur = {'start': t, 'end': None, 'tokens': []}
            running = True
        elif rc == int(SC.RESP_SPEAK):
            if cur is None:
                cur = {'start': t, 'end': None, 'tokens': []}
            running = True
        elif rc == int(SC.RESP_END):
            if cur is not None:
                cur['end'] = t
                segments.append(cur)
                cur = None
            running = False
        else:
            if cur is None and v < SC.SPECIAL_TOK_START:
                cur = {'start': t, 'end': None, 'tokens': []}
            running = cur is not None
        if v < SC.SPECIAL_TOK_START:
            if cur is None:
                cur = {'start': t, 'end': None, 'tokens': []}
            cur['tokens'].append(v)
    if cur is not None:
        segments.append(cur)
    out = []
    for s in segments:
        out.append({
            'start': int(s['start']),
            'end': None if s.get('end') is None else int(s['end']),
            'start_s': round(int(s['start']) * 0.08, 2),
            'end_s': None if s.get('end') is None else round(int(s['end']) * 0.08, 2),
            'n_tokens': len(s.get('tokens') or []),
            'text': decode_ids(s.get('tokens') or [], tok),
        })
    return out


def sequential_run(w, model, tok, fusion, heads, feedback: str = 'reference',
                   delay: int = 0, drop_prob: float = 0.0,
                   max_ticks: int = 0, seed: int = 2026,
                   force_prev=None, force_state: bool = False,
                   consistency: str = 'none'):
    T = int(w['ticks'])
    if max_ticks:
        T = min(T, int(max_ticks))
    blank_id = int(tok.convert_tokens_to_ids('<|text_blank|>'))
    silence_id = int(tok.convert_tokens_to_ids('<|silence|>'))
    by_tick = defaultdict(list)
    for t, kind, i in w.get('discrete', []):
        if 0 <= int(t) < T and int(kind) in (1, 2, 3):
            by_tick[int(t)].append(int(i))

    u_codes = np.asarray(w['u_codes'])[:T]
    a_codes = np.asarray(w['a_codes'])[:T]
    a_valid = np.asarray(w.get('agent_valid_seq',
                               np.ones(T, dtype=bool)), dtype=bool)[:T]
    if feedback in ('silence', 'self'):
        a_valid = np.zeros(T, dtype=bool)
        a_codes = a_codes.copy()
        a_codes[:] = 0
    elif feedback == 'delay':
        d = max(0, int(delay))
        sh = np.zeros_like(a_codes)
        sv = np.zeros(T, dtype=bool)
        if 0 < d < T:
            sh[d:] = a_codes[:T - d]
            sv[d:] = a_valid[:T - d]
        a_codes, a_valid = sh, sv
    elif feedback == 'drop':
        rng = np.random.default_rng(seed)
        drop = rng.random(T) < float(drop_prob)
        a_valid = a_valid & (~drop)
        a_codes = a_codes.copy()
        a_codes[drop] = 0

    uact = np.asarray(w['uact'], dtype=np.int64)[:T]
    aact = np.asarray(w['aact'], dtype=np.int64)[:T]
    barge_ref = np.asarray(w['barge'], dtype=np.int64)[:T]
    if feedback == 'silence':
        aact = np.zeros_like(aact)
        barge_ref = np.zeros_like(barge_ref)
    elif feedback == 'delay' or feedback == 'drop':
        # input activity describes the feedback tick actually delivered
        aact_in = np.zeros(T, dtype=np.int64)
        if T > 1:
            aact_in[1:] = np.where(a_valid[:-1], (aact[:T - 1] > 0), 0)
        aact = aact_in
        barge_ref = SC.takeover_latch(uact, aact,
                                      gap=SC.BARGE_GAP_TICKS,
                                      lookback=SC.BARGE_LOOKBACK_TICKS)
    elif feedback == 'self':
        # No oracle agent audio or activity: derive agent activity and the
        # takeover latch causally from the model's own predicted response state.
        aact = np.zeros(T, dtype=np.int64)
        barge_ref = np.zeros(T, dtype=np.int64)
    self_prev_rc = 0
    drop_vals = (np.asarray(w.get('drop', np.zeros(T, dtype=np.int64)),
                            dtype=np.int64)[:T])
    echo_vals = (np.asarray(w.get('echo', np.zeros(T, dtype=np.int64)),
                            dtype=np.int64)[:T])
    ref_state = np.asarray(w['state'], dtype=np.int64)[:T]
    aact_hist = np.zeros(T, dtype=np.int64)

    past = None
    prev_u = blank_id
    prev_floor = 0
    prev_u_base = False
    running = False
    pred_floor, pred_resp, pred_tu = [], [], []
    with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.bfloat16):
        for t in range(T):
            uc = torch.from_numpy(np.asarray(u_codes[t], np.int64)[None, None]).cuda()
            if t > 0 and bool(a_valid[t - 1]):
                ac = torch.from_numpy(np.asarray(a_codes[t - 1], np.int64)[None, None]).cuda()
                valid = True
            else:
                ac = torch.zeros((1, 1, 2, 8), dtype=torch.long, device='cuda')
                valid = False
            uact_t = int(uact[t])
            if feedback == 'self':
                aact_t = 1 if self_prev_rc in (int(SC.RESP_START),
                                               int(SC.RESP_SPEAK)) else 0
                aact_hist[t] = aact_t
                barge_t = int(SC.takeover_latch(
                    uact[:t + 1], aact_hist[:t + 1],
                    gap=SC.BARGE_GAP_TICKS,
                    lookback=SC.BARGE_LOOKBACK_TICKS)[-1])
            else:
                aact_t = int(aact[t])
                barge_t = int(barge_ref[t])
            if force_state:
                state_t = int(ref_state[t])
            elif prev_u_base and prev_floor in (1, 2):
                state_t = 0
            elif running and prev_floor in (1, 2):
                state_t = 1
            else:
                state_t = 2
            st_t = torch.tensor([[state_t]], dtype=torch.long, device='cuda')
            dur_t = torch.tensor([[int(drop_vals[t])]], dtype=torch.long, device='cuda')
            ec_t = torch.tensor([[int(echo_vals[t])]], dtype=torch.long, device='cuda')
            va_t = torch.tensor([[valid]], dtype=torch.bool, device='cuda')
            ua_t = torch.tensor([[uact_t]], dtype=torch.long, device='cuda')
            aa_t = torch.tensor([[aact_t]], dtype=torch.long, device='cuda')
            bg_t = torch.tensor([[barge_t]], dtype=torch.long, device='cuda')
            audio_emb = fusion(uc, ac, va_t, st_t, dur_t, ec_t,
                               uact=ua_t, aact=aa_t, barge=bg_t)
            embs = []
            pre_ids = by_tick.get(t, [])
            npre = len(pre_ids)
            if pre_ids:
                embs.append(token_emb(model, fusion, pre_ids, 'cuda').unsqueeze(0))
            embs.append(audio_emb)
            prev_tok = int(force_prev[t]) if force_prev is not None else int(prev_u)
            self_emb = token_emb(model, fusion, [prev_tok], 'cuda')
            embs.append(self_emb.unsqueeze(0))
            x = torch.cat(embs, dim=1)
            out = model.model(inputs_embeds=x, past_key_values=past, use_cache=True)
            past = out.past_key_values
            hs = out.last_hidden_state[0]
            h = hs[npre].unsqueeze(0)
            h_self = hs[npre + 1].unsqueeze(0)
            raw_fl = int(heads['floor'](h).argmax(-1).item())
            fl = 0 if (raw_fl == 3 and barge_t == 0) else raw_fl
            rc = int(heads['resp_ctrl'](h).argmax(-1).item())
            logits = S21.combined_logits(h_self + fusion.slot_emb[0], model, fusion)
            speaking = rc in (int(SC.RESP_START), int(SC.RESP_SPEAK))
            if consistency == 'force' and not speaking:
                tu = silence_id
            else:
                if consistency in ('speak', 'force') and speaking:
                    logits = logits.clone()
                    logits[0, silence_id] = -1e9
                tu = int(logits.argmax(-1).item())
            pred_floor.append(fl)
            pred_resp.append(rc)
            pred_tu.append(tu)
            self_prev_rc = rc
            prev_u = tu
            prev_floor = fl
            prev_u_base = bool(tu < SC.SPECIAL_TOK_START)
            # running/segment state updates (live-like)
            if rc in (int(SC.RESP_START), int(SC.RESP_SPEAK)):
                running = True
            elif rc == int(SC.RESP_END):
                running = False
            elif not prev_u_base:
                running = False
    return {
        'ticks': T,
        'pred_floor': pred_floor,
        'pred_resp': pred_resp,
        'pred_tu': pred_tu,
        'silence_id': silence_id,
        'blank_id': blank_id,
    }


def score_stream(w, tok, pred_floor, pred_resp, pred_tu, T, teacher_forcing=False,
                 is_echo=False, is_bc_ack=False, tol_resp=2):
    fl_g = np.asarray(w['floor'], dtype=np.int64)[:T]
    fl_p = np.asarray(pred_floor, dtype=np.int64)[:T]
    rg = np.asarray(w['resp_ctrl'], dtype=np.int64)[:T]
    rp = np.asarray(pred_resp, dtype=np.int64)[:T]
    tu_g = np.asarray(w['text_u'], dtype=np.int64)[:T]
    tu_p = np.asarray(pred_tu, dtype=np.int64)[:T]
    base_mask = tu_g < SC.SPECIAL_TOK_START
    tok_ok = int((tu_p[base_mask] == tu_g[base_mask]).sum()) if base_mask.any() else 0
    tok_n = int(base_mask.sum())
    tok_all = int((tu_p == tu_g).sum())

    start_m = match_events(
        [(int(t), 1) for t in np.flatnonzero(rg == SC.RESP_START)],
        [(int(t), 1) for t in np.flatnonzero(rp == SC.RESP_START)],
        tolerance=tol_resp)
    end_m = match_events(
        [(int(t), 1) for t in np.flatnonzero(rg == SC.RESP_END)],
        [(int(t), 1) for t in np.flatnonzero(rp == SC.RESP_END)],
        tolerance=tol_resp)
    fl_m = match_events(positive_events(fl_g), positive_events(fl_p),
                        tolerance=4)
    y_gt = bool((fl_g == 3).any())
    y_hit = _has_run(fl_p == 3, 2) if y_gt else None
    y_fp = None if y_gt else _has_run(fl_p == 3, 2)
    echo_fy = _has_run(fl_p == 3, 2) if is_echo else None
    bc_ack = None
    if is_bc_ack and (fl_g == 4).any():
        bc_ack = bool((fl_p[fl_g == 4] == 4).any())

    ref_ids = [int(x) for x in tu_g[base_mask]]
    pred_ids = [int(x) for x in tu_p[tu_p < SC.SPECIAL_TOK_START]]
    ref_text = decode_ids(ref_ids, tok)
    pred_text = decode_ids(pred_ids, tok)
    silence_id = int(tok.convert_tokens_to_ids('<|silence|>'))
    pred_sil = tu_p == silence_id
    # longest run of non-base predictions (silence/blank/special)
    special = tu_p >= SC.SPECIAL_TOK_START
    best_run = cur = 0
    for v in special:
        cur = cur + 1 if v else 0
        best_run = max(best_run, cur)

    ref_segs = segments_from_stream(rg, tu_g, tok)
    pred_segs = segments_from_stream(rp, tu_p, tok)
    empty_pred_segs = sum(1 for s in pred_segs if s['n_tokens'] == 0)
    speak_ticks = (rp == SC.RESP_START) | (rp == SC.RESP_SPEAK)
    speak_silence_ticks = int((speak_ticks & (tu_p == silence_id)).sum())
    return {
        'ticks': int(T),
        'pred_segments_count': len(pred_segs),
        'empty_pred_segments': int(empty_pred_segs),
        'resp_speak_silence_ticks': speak_silence_ticks,
        'floor': round(float((fl_p == fl_g).mean()), 4),
        'floor_event_precision': ratio(fl_m['tp'], fl_m['tp'] + fl_m['fp'], 3),
        'floor_event_recall': ratio(fl_m['tp'], fl_m['tp'] + fl_m['fn'], 3),
        'yield_gt': y_gt,
        'yield_hit': y_hit,
        'false_yield': y_fp,
        'echo_false_yield': echo_fy,
        'bc_ack_hit': bc_ack,
        'resp_acc': round(float((rp == rg).mean()), 4),
        'resp_start_precision': ratio(start_m['tp'], start_m['tp'] + start_m['fp'], 3),
        'resp_start_recall': ratio(start_m['tp'], start_m['tp'] + start_m['fn'], 3),
        'resp_end_precision': ratio(end_m['tp'], end_m['tp'] + end_m['fp'], 3),
        'resp_end_recall': ratio(end_m['tp'], end_m['tp'] + end_m['fn'], 3),
        'resp_start_tp': start_m['tp'],
        'resp_start_fp': start_m['fp'],
        'resp_start_fn': start_m['fn'],
        'resp_end_tp': end_m['tp'],
        'resp_end_fp': end_m['fp'],
        'resp_end_fn': end_m['fn'],
        'tok_sp_acc': ratio(tok_ok, tok_n, 4),
        'tok_all_acc': round(tok_all / max(1, T), 4),
        'ref_tokens': len(ref_ids),
        'pred_tokens': len(pred_ids),
        'token_ratio': round(len(pred_ids) / max(1, len(ref_ids)), 3) if ref_ids else None,
        'wer': wer_words(ref_text, pred_text),
        'pred_silence_frac': round(float(pred_sil.mean()), 4),
        'longest_no_token_run': int(best_run),
        'empty_pred': bool(len(pred_ids) == 0 and len(ref_ids) > 0),
        'ref_text': ref_text,
        'pred_text': pred_text,
        'ref_segments': ref_segs,
        'pred_segments': pred_segs,
    }


def teacher_predictions(w, model, tok, fusion, heads, T):
    with torch.no_grad():
        o = S21.forward_batch([w], model, tok, fusion, heads)
        h, h_self = o[0], o[7]
        fl = heads['floor'](h).argmax(-1).cpu().numpy()[:T]
        rc = heads['resp_ctrl'](h).argmax(-1).cpu().numpy()[:T]
        tu = S21.combined_logits(h_self + fusion.slot_emb[0], model, fusion).argmax(-1).cpu().numpy()[:T]
    return fl, rc, tu


def resolve_probe(root: Path, windows_arg: str, limit: int = 0):
    if windows_arg:
        out = []
        for item in [x.strip() for x in windows_arg.split(',') if x.strip()]:
            p = Path(item)
            if not p.exists():
                cands = list(root.glob(f'constructed/test/{item}.npz')) + \
                        list(root.glob(f'sampled/test/{item}.npz')) + \
                        list(root.glob(f'{item}.npz'))
                if not cands:
                    raise SystemExit(f'window not found: {item}')
                p = cands[0]
            rel = p.relative_to(root).as_posix() if p.is_relative_to(root) else p.name
            name = p.stem
            if name.startswith('barge-'):
                cat = 'barge'
            elif name.startswith('bc-'):
                cat = 'bc-ack' if '-ack' in name else 'bc-silent'
            elif name.startswith('corr-'):
                cat = 'corr'
            elif name.startswith('conf-'):
                cat = 'conf'
            elif name.startswith('min-'):
                cat = 'min'
            else:
                cat = name.split('-')[0]
            out.append((rel, cat))
    else:
        out = list(DEFAULT_PROBE)
    sel = []
    for rel, cat in out:
        stem = Path(rel).stem
        if rel.startswith('sampled/'):
            p = root / (rel + '.npz')
        else:
            p = root / (rel + '.npz')
        if not p.exists():
            # try without cohort
            cands = list(root.glob(f'constructed/test/{stem}.npz')) + \
                    list(root.glob(f'sampled/test/{stem}.npz'))
            if cands:
                p = cands[0]
            else:
                print('MISSING_WINDOW', rel, flush=True)
                continue
        sel.append((p, cat))
    if limit:
        sel = sel[:limit]
    return sel


def aggregate(records, metric_key):
    n = len(records)
    agg = defaultdict(float)
    cnt = defaultdict(int)
    wers = []
    ratios = []
    echo_n = echo_fy = bc_gt = bc_hit = y_gt = y_hit = y_fp_n = y_fp = 0
    empty = 0
    for r in records:
        m = r[metric_key]
        agg['ticks'] += m['ticks']
        agg['floor'] += m['floor'] * m['ticks']
        agg['resp_acc'] += m['resp_acc'] * m['ticks']
        agg['tok_all_acc'] += m['tok_all_acc'] * m['ticks']
        if m['tok_sp_acc'] is not None:
            agg['tok_sp_acc'] += m['tok_sp_acc'] * m['ref_tokens']
            cnt['tok_sp_n'] += m['ref_tokens']
        for k in ('resp_start_tp', 'resp_start_fp', 'resp_start_fn',
                  'resp_end_tp', 'resp_end_fp', 'resp_end_fn'):
            agg[k] += m[k]
        if m['yield_gt']:
            y_gt += 1
            if m['yield_hit']:
                y_hit += 1
        else:
            y_fp_n += 1
            if m['false_yield']:
                y_fp += 1
        if m['echo_false_yield'] is not None:
            echo_n += 1
            echo_fy += int(bool(m['echo_false_yield']))
        if m['bc_ack_hit'] is not None:
            bc_gt += 1
            bc_hit += int(bool(m['bc_ack_hit']))
        if m['wer'] is not None:
            wers.append(m['wer'])
        if m['token_ratio'] is not None:
            ratios.append(m['token_ratio'])
        empty += int(bool(m['empty_pred']))
        agg['ref_tokens'] += m['ref_tokens']
        agg['pred_tokens'] += m['pred_tokens']
        agg['longest_no_token_run'] += m['longest_no_token_run']
        agg['pred_silence_frac'] += m['pred_silence_frac']
        agg['pred_segments_count'] += m['pred_segments_count']
        agg['empty_pred_segments'] += m['empty_pred_segments']
        agg['resp_speak_silence_ticks'] += m['resp_speak_silence_ticks']
    out = {
        'windows': n,
        'ticks': int(agg['ticks']),
        'floor': round(agg['floor'] / max(1, agg['ticks']), 4),
        'resp_acc': round(agg['resp_acc'] / max(1, agg['ticks']), 4),
        'tok_all_acc': round(agg['tok_all_acc'] / max(1, agg['ticks']), 4),
        'tok_sp_acc': ratio(agg['tok_sp_acc'], cnt['tok_sp_n'], 4),
        'resp_start_precision': ratio(agg['resp_start_tp'],
                                      agg['resp_start_tp'] + agg['resp_start_fp'], 3),
        'resp_start_recall': ratio(agg['resp_start_tp'],
                                   agg['resp_start_tp'] + agg['resp_start_fn'], 3),
        'resp_end_precision': ratio(agg['resp_end_tp'],
                                    agg['resp_end_tp'] + agg['resp_end_fp'], 3),
        'resp_end_recall': ratio(agg['resp_end_tp'],
                                 agg['resp_end_tp'] + agg['resp_end_fn'], 3),
        'yield_hit': ratio(y_hit, y_gt, 3),
        'false_yield': ratio(y_fp, y_fp_n, 3),
        'echo_fy': ratio(echo_fy, echo_n, 3),
        'bc_ack_hit': ratio(bc_hit, bc_gt, 3),
        'wer_mean': round(float(np.mean(wers)), 4) if wers else None,
        'wer_median': round(float(np.median(wers)), 4) if wers else None,
        'wer_le_0.25': sum(1 for x in wers if x <= 0.25),
        'token_ratio_mean': round(float(np.mean(ratios)), 3) if ratios else None,
        'ref_tokens': int(agg['ref_tokens']),
        'pred_tokens': int(agg['pred_tokens']),
        'empty_pred_windows': int(empty),
        'mean_pred_silence_frac': round(agg['pred_silence_frac'] / max(1, n), 3),
        'mean_longest_no_token_run': round(agg['longest_no_token_run'] / max(1, n), 1),
        'pred_segments': int(agg['pred_segments_count']),
        'empty_pred_segments': int(agg['empty_pred_segments']),
        'resp_speak_silence_ticks': int(agg['resp_speak_silence_ticks']),
    }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default=CKPT_DEFAULT)
    ap.add_argument('--model', default='')
    ap.add_argument('--root', default=str(ROOT_DEFAULT))
    ap.add_argument('--windows', default='',
                    help='comma-separated cohort/split/stem, stem, or path; empty = built-in probe set')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--max-ticks', type=int, default=0)
    ap.add_argument('--feedback',
                    choices=('reference', 'silence', 'delay', 'drop', 'self'),
                    default='reference',
                    help='agent feedback condition; self = no oracle agent audio, '
                         'agent activity/barge derived from own predicted resp_ctrl')
    ap.add_argument('--feedback-delay', type=int, default=2)
    ap.add_argument('--feedback-drop-prob', type=float, default=0.15)
    ap.add_argument('--head-consistency', choices=('none', 'speak', 'force'),
                    default='none',
                    help='tie token decoding to predicted resp_ctrl: speak blocks '
                         '<|silence|> on START/SPEAK ticks; force also emits silence '
                         'on IDLE/END ticks')
    ap.add_argument('--out', default='')
    ap.add_argument('--sanity', action='store_true')
    ap.add_argument('--no-teacher', action='store_true')
    args = ap.parse_args()

    root = Path(args.root)
    configure_contract(root)
    model, tok, fusion, heads, fc_dec, d_model, cargs, duplex_only = load_model(
        args.ckpt, args.model)
    ck = torch.load(args.ckpt, map_location='cpu', weights_only=False)
    print(f'SEQ80_LOADED ckpt={args.ckpt} step={ck.get("step")} '
          f'contract={ck.get("contract_version")} duplex_only={duplex_only} '
          f'heads={sorted(heads)} lora_r={cargs.get("lora_r")} '
          f'd_model={d_model}', flush=True)
    del ck

    probe = resolve_probe(root, args.windows, args.limit)
    if not probe:
        raise SystemExit('no windows selected')

    if args.sanity:
        p, cat = probe[0]
        w = build_window(p, tok, cargs)
        T = min(int(w['ticks']), int(args.max_ticks)) if args.max_ticks else int(w['ticks'])
        fl_tf, rc_tf, tu_tf = teacher_predictions(w, model, tok, fusion, heads, T)
        r = sequential_run(w, model, tok, fusion, heads, feedback='reference',
                           max_ticks=T,
                           force_prev=np.asarray(w['prev_u'], dtype=np.int64),
                           force_state=True)
        fl = np.asarray(r['pred_floor'])
        rc = np.asarray(r['pred_resp'])
        tu = np.asarray(r['pred_tu'])
        mism = {
            'ticks': int(T),
            'floor_mismatch': int((fl != fl_tf).sum()),
            'resp_mismatch': int((rc != rc_tf).sum()),
            'tu_mismatch': int((tu != tu_tf).sum()),
            'floor_mismatch_rate': round(float((fl != fl_tf).mean()), 5),
            'resp_mismatch_rate': round(float((rc != rc_tf).mean()), 5),
            'tu_mismatch_rate': round(float((tu != tu_tf).mean()), 5),
        }
        print('SEQ80_SANITY', p.name, json.dumps(mism), flush=True)
        bad = np.flatnonzero((fl != fl_tf) | (rc != rc_tf) | (tu != tu_tf))[:10]
        for t in bad:
            print(' sanity_mismatch_tick', int(t), 'tf', int(fl_tf[t]), int(rc_tf[t]), int(tu_tf[t]),
                  'seq', int(fl[t]), int(rc[t]), int(tu[t]), flush=True)
        return

    result = {
        'ckpt': args.ckpt,
        'step': int((torch.load(args.ckpt, map_location='cpu', weights_only=False)
                     or {}).get('step', 0)),
        'duplex_only': bool(duplex_only),
        'feedback': args.feedback,
        'head_consistency': args.head_consistency,
        'windows': {},
    }
    t0 = time.time()
    records = []
    for i, (p, cat) in enumerate(probe, 1):
        w = build_window(p, tok, cargs)
        T = int(w['ticks'])
        if args.max_ticks:
            T = min(T, int(args.max_ticks))
        stem = p.stem
        is_echo = stem.startswith('echo-')
        is_bc_ack = stem.startswith('bc-') and '-ack' in stem
        rec = {'path': str(p), 'category': cat, 'ticks': T}
        if not args.no_teacher:
            fl_tf, rc_tf, tu_tf = teacher_predictions(w, model, tok, fusion, heads, T)
            rec['teacher'] = score_stream(w, tok, fl_tf, rc_tf, tu_tf, T,
                                          teacher_forcing=True,
                                          is_echo=is_echo, is_bc_ack=is_bc_ack)
        r = sequential_run(w, model, tok, fusion, heads,
                           feedback=args.feedback,
                           delay=args.feedback_delay,
                           drop_prob=args.feedback_drop_prob,
                           max_ticks=T,
                           consistency=args.head_consistency)
        rec['free'] = score_stream(w, tok, r['pred_floor'], r['pred_resp'],
                                   r['pred_tu'], T, teacher_forcing=False,
                                   is_echo=is_echo, is_bc_ack=is_bc_ack)
        records.append(rec)
        result['windows'][stem] = rec
        f = rec['free']
        tf = rec.get('teacher', {})
        print('SEQ80_WINDOW', i, '/', len(probe), stem, cat,
              json.dumps({
                  'free_wer': f['wer'],
                  'free_tok_sp': f['tok_sp_acc'],
                  'free_floor': f['floor'],
                  'free_resp_start_p': f['resp_start_precision'],
                  'free_resp_end_p': f['resp_end_precision'],
                  'pred_tokens': f['pred_tokens'],
                  'ref_tokens': f['ref_tokens'],
                  'empty_pred': f['empty_pred'],
                  'teacher_wer': tf.get('wer'),
                  'teacher_tok_sp': tf.get('tok_sp_acc'),
              }, ensure_ascii=False), flush=True)
        if f['pred_text'] or f['ref_text']:
            print('   REF :', f['ref_text'][:240], flush=True)
            print('   PRED:', f['pred_text'][:240], flush=True)
        elapsed = time.time() - t0
        print(f'   elapsed={elapsed:.1f}s eta={elapsed / i * (len(probe) - i):.0f}s',
              flush=True)

    summary = {'all': {}, 'by_category': {}}
    if not args.no_teacher:
        summary['all']['teacher'] = aggregate(records, 'teacher')
    summary['all']['free'] = aggregate(records, 'free')
    cats = sorted({r['category'] for r in records})
    for cat in cats:
        sub = [r for r in records if r['category'] == cat]
        summary['by_category'][cat] = {
            'windows': len(sub),
            **({'teacher': aggregate(sub, 'teacher')} if not args.no_teacher else {}),
            'free': aggregate(sub, 'free'),
        }
    result['summary'] = summary
    print('SEQ80_SUMMARY', json.dumps(summary, ensure_ascii=False), flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2),
                                  encoding='utf-8')
        print('SEQ80_WROTE', args.out, flush=True)


if __name__ == '__main__':
    main()
