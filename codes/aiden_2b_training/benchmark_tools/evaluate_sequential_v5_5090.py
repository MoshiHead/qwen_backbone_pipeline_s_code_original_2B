"""Sequential free-running evaluator for the aligned v5 duplex thinker contract.

Unlike the teacher-forced evaluator, this runs one 160 ms tick at a time with
the cached Qwen forward and the model's own previous text/floor/response
decisions.  It supports causal feedback-availability interventions (reference,
delayed, per-tick drop, missing) while keeping the reference score targets
outside the model input for metric computation only.

This evaluator still supplies recorded reference acoustic content (or its
masked/delayed version).  It does not synthesize audio; a generated-feedback
rollout cache is a separate Phase C gate.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict, deque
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
    empty_match, add_match, match_events, positive_events, ratio,
)

ROOT = Path('/workspace/fd_work/duplex_windows_v3')
WINDOWS = {
    'bread': ROOT / 'constructed/test/min-14051ccc-cont_w0.npz',
    'weather': ROOT / 'constructed/test/sup-06ac78c0_w0.npz',
    'homewalk': ROOT / 'constructed/test/warmup-07a63db5_w0.npz',
    'funny': ROOT / 'constructed/test/bc-27e4c59c-silent_w0.npz',
}


def token_emb(model, fusion, ids, device) -> torch.Tensor:
    if not ids:
        return torch.zeros((0, model.config.hidden_size), dtype=torch.bfloat16, device=device)
    t = torch.tensor(ids, dtype=torch.long, device=device)
    e = model.model.embed_tokens(t.clamp(max=fusion.base_vocab - 1)).to(torch.bfloat16)
    sp = t >= fusion.base_vocab
    if sp.any():
        e = e.clone()
        e[sp] = fusion.special_emb[t[sp] - fusion.base_vocab].to(e.dtype)
    return e


def load_model(ckpt: str, model_path: str):
    C = S21.book_C()
    model, tok, fusion, heads, d_model = S21.make_model('both', C, model_path=model_path)
    fusion.no_type_shift = True
    S34.S22.apply_lora(model, 24, 128, 128)
    heads['fc_ctrl'] = torch.nn.Linear(d_model, 4, device='cuda', dtype=torch.bfloat16)
    heads['resp_ctrl'] = S34.make_resp_head(d_model)
    fc_dec = S34.FCPayloadDecoder(d_model=d_model, d=512, n_layers=2, nhead=8).to(
        'cuda', dtype=torch.bfloat16)
    ck = torch.load(ckpt, map_location='cpu', weights_only=False)
    has_resp = 'resp_ctrl' in ((ck.get('heads') or {}).keys())
    S34.load_s33_into_s34(ckpt, model, fusion, heads, fc_dec)
    del ck
    model.eval(); fusion.eval(); fc_dec.eval()
    for h in heads.values():
        h.eval()
    return model, tok, fusion, heads, fc_dec, d_model, has_resp


def decode_ids(ids, tok) -> str:
    return tok.decode([int(x) for x in ids if 0 <= int(x) < SC.SPECIAL_TOK_START],
                      skip_special_tokens=True).strip()


def run_sequential(w, model, tok, fusion, heads, fc_dec, policy: str,
                   delay: int = 0, drop_prob: float = 0.0, has_resp: bool = True,
                   seed: int = 2026, max_ticks: int = 0,
                   generated_feedback_path: str | None = None):
    if generated_feedback_path:
        SC.apply_generated_feedback(w, generated_feedback_path)
    else:
        SC.apply_feedback_policy(w, policy, delay=delay, drop_prob=drop_prob,
                                 rng=np.random.default_rng(seed))
    T = int(w['ticks'])
    if max_ticks:
        T = min(T, int(max_ticks))
    blank_id = int(tok.convert_tokens_to_ids('<|text_blank|>'))
    by_tick = defaultdict(list)
    for t, kind, i in w.get('discrete', []):
        if 0 <= t < T and int(kind) in (1, 2, 3):
            by_tick[int(t)].append(int(i))
    past = None
    prev_u = blank_id
    prev_floor = 0
    prev_u_base = False
    running = False
    uact_hist, aact_hist = deque(maxlen=125), deque(maxlen=125)
    pred_text, pred_floor, pred_action, pred_resp, pred_fc = [], [], [], [], []
    segments = []
    cur_seg = None
    fallback_blank = 0
    tool_events = []
    last_tool_tick = -999
    with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.bfloat16):
        for t in range(T):
            uc = torch.from_numpy(np.asarray(w['u_codes'][t], np.int64)[None, None]).cuda()
            if t > 0 and bool(w['agent_valid_seq'][t - 1]):
                ac = torch.from_numpy(np.asarray(w['a_codes'][t - 1], np.int64)[None, None]).cuda()
                valid = True
            else:
                ac = torch.zeros((1, 1, 2, 8), dtype=torch.long, device='cuda')
                valid = False
            uact_t = int(w['uact'][t])
            aact_t = int(w['aact'][t])
            uact_hist.append(uact_t)
            aact_hist.append(aact_t)
            barge_arr = S21.takeover_latch(np.asarray(uact_hist), np.asarray(aact_hist),
                                           gap=3, lookback=1)
            barge_t = int(barge_arr[-1]) if len(barge_arr) else 0
            if prev_u_base and prev_floor in (1, 2):
                state_t = 0
            elif running and prev_floor in (1, 2):
                state_t = 1
            else:
                state_t = 2
            st_t = torch.tensor([[state_t]], dtype=torch.long, device='cuda')
            dur_t = torch.tensor([[int(w['drop'][t]) if 'drop' in w else 0]],
                                 dtype=torch.long, device='cuda')
            ec_t = torch.zeros((1, 1), dtype=torch.long, device='cuda')
            va_t = torch.tensor([[valid]], dtype=torch.bool, device='cuda')
            ua_t = torch.tensor([[uact_t]], dtype=torch.long, device='cuda')
            aa_t = torch.tensor([[aact_t]], dtype=torch.long, device='cuda')
            bg_t = torch.tensor([[barge_t]], dtype=torch.long, device='cuda')
            audio_emb = fusion(uc, ac, va_t, st_t, dur_t, ec_t,
                               uact=ua_t, aact=aa_t, barge=bg_t)
            embs = []
            pre_ids = by_tick.get(t, [])
            npre = 0
            if pre_ids:
                epre = token_emb(model, fusion, pre_ids, 'cuda')
                embs.append(epre.unsqueeze(0))
                npre += len(pre_ids)
            embs.append(audio_emb)
            self_emb = token_emb(model, fusion, [int(prev_u)], 'cuda')
            embs.append(self_emb.unsqueeze(0))
            x = torch.cat(embs, dim=1) if len(embs) > 1 else embs[0]
            out = model.model(inputs_embeds=x, past_key_values=past,
                              use_cache=True)
            past = out.past_key_values
            hs = out.last_hidden_state[0]
            h = hs[npre].unsqueeze(0)
            h_self = hs[npre + 1].unsqueeze(0)
            fl_lg = heads['floor'](h)
            raw_fl = int(fl_lg.argmax(-1).item())
            fl = 0 if (raw_fl == 3 and barge_t == 0) else raw_fl
            act = int(heads['action'](h).argmax(-1).item())
            nm = int(heads['name'](h).argmax(-1).item())
            fc = int(heads['fc_ctrl'](h).argmax(-1).item())
            rc = int(heads['resp_ctrl'](h).argmax(-1).item()) if has_resp else -1
            tu = int(S21.combined_logits(h_self + fusion.slot_emb[0], model, fusion).argmax(-1).item())
            pred_floor.append(fl); pred_action.append(act); pred_fc.append(fc)
            pred_text.append(tu); pred_resp.append(rc)

            if has_resp:
                if rc == int(SC.RESP_START):
                    if cur_seg is not None:
                        segments.append(cur_seg)
                    cur_seg = {'start': t, 'end': None, 'tokens': []}
                    running = True
                elif rc == int(SC.RESP_SPEAK):
                    if cur_seg is None:
                        cur_seg = {'start': t, 'end': None, 'tokens': []}
                    running = True
                elif rc == int(SC.RESP_END):
                    if cur_seg is not None:
                        cur_seg['end'] = t
                        segments.append(cur_seg); cur_seg = None
                    running = False
                else:
                    if cur_seg is None and tu < SC.SPECIAL_TOK_START:
                        cur_seg = {'start': t, 'end': None, 'tokens': []}
                    running = bool(cur_seg is not None)
            else:
                # Legacy checkpoints have no boundary head: use the old blank
                # rule only to display comparable segments.
                if tu < SC.SPECIAL_TOK_START:
                    fallback_blank = 0
                    running = True
                else:
                    fallback_blank += 1
                    if fallback_blank >= 8:
                        running = False
            if tu < SC.SPECIAL_TOK_START:
                if cur_seg is None:
                    cur_seg = {'start': t, 'end': None, 'tokens': []}
                cur_seg['tokens'].append(tu)
            if (not has_resp) and cur_seg is not None and not running:
                cur_seg['end'] = t
                segments.append(cur_seg)
                cur_seg = None
            # A live-like action event: dispatch only on action>0, then decode
            # the schema payload at h_self (not the audio-position h).
            if act > 0 and t - last_tool_tick >= 8:
                last_tool_tick = t
                raw = ''
                try:
                    raw = fc_dec.generate(h_self, tok, model.model.embed_tokens,
                                          model.lm_head, max_new=64)
                except Exception as exc:
                    raw = f'ERROR {exc!r}'
                tool_events.append({'t': t, 'action': act, 'name_head': nm,
                                    'fc_ctrl': fc, 'raw': raw[:300]})
            # update runtime inputs for next tick
            prev_u = tu
            prev_floor = fl
            prev_u_base = bool(tu < SC.SPECIAL_TOK_START)
            prev_resp = rc
            if has_resp:
                if prev_resp in (int(SC.RESP_START), int(SC.RESP_SPEAK)):
                    running = True
                elif prev_resp == int(SC.RESP_END):
                    running = False
            if cur_seg is not None and not cur_seg['tokens']:
                pass
    if cur_seg is not None:
        segments.append(cur_seg)

    # Reference event metrics from the same expanded window.
    ref_floor = np.asarray(w['floor'], dtype=np.int64)[:T]
    ref_resp = np.asarray(w.get('resp_ctrl', []), dtype=np.int64)[:T]
    ref_action = np.asarray(w['action'], dtype=np.int64)[:T]
    # use train-time fc targets for matching, without mutating window tensors
    try:
        fy, _ = S34.build_fc_targets(w, tok)
    except Exception:
        fy = np.zeros(T, dtype=np.int64)
    ref_fc = fy[:T]
    fl_m = match_events(positive_events(ref_floor), positive_events(pred_floor))
    ac_m = match_events([(t, c) for t, c in positive_events(ref_action) if c == 1],
                        [(t, c) for t, c in positive_events(pred_action) if c == 1])
    fc_m = match_events([(t, 1) for t in np.flatnonzero(ref_fc == S34.FC_SOTC)],
                        [(t, 1) for t in np.flatnonzero(np.asarray(pred_fc) == S34.FC_SOTC)])
    s_m = empty_match(); e_m = empty_match()
    if len(ref_resp) == T:
        s_m = match_events([(int(t), 1) for t in np.flatnonzero(ref_resp == SC.RESP_START)],
                           [(int(t), 1) for t in np.flatnonzero(np.asarray(pred_resp) == SC.RESP_START)], tolerance=2)
        e_m = match_events([(int(t), 1) for t in np.flatnonzero(ref_resp == SC.RESP_END)],
                           [(int(t), 1) for t in np.flatnonzero(np.asarray(pred_resp) == SC.RESP_END)], tolerance=2)
    pred_segments = []
    for seg in segments:
        pred_segments.append({'start': seg['start'], 'end': seg.get('end'),
                              'text': decode_ids(seg.get('tokens', []), tok)})
    ref_tools = []
    for tc in (w.get('tools') or []):
        dt = tc.get('tick') if tc.get('tick') is not None else tc.get('dispatch_tick')
        if dt is not None and 0 <= int(dt) < T:
            ref_tools.append({'t': int(dt), 'name': tc.get('name'),
                              'args': tc.get('args'), 'superseded': bool(tc.get('superseded'))})
    trigger_exact = 0
    for ev in tool_events:
        hit = sorted((abs(ev['t'] - r['t']), r) for r in ref_tools
                     if abs(ev['t'] - r['t']) <= 3)
        if hit:
            ref = hit[0][1]
            ok, pn, pa = S34.parse_fc_json(ev['raw'])
            if ok and pn == ref['name'] and isinstance(pa, dict) and pa == (ref.get('args') or {}):
                trigger_exact += 1
    return {
        'ticks_evaluated': T,
        'feedback': {'policy': policy, 'delay': int(delay), 'drop_prob': float(drop_prob)},
        'segments': pred_segments,
        'pred_text': decode_ids(pred_text, tok),
        'pred_resp_classes': [int(x) for x in pred_resp],
        'tool_events': tool_events,
        'metrics': {
            'floor_event_precision': ratio(fl_m['tp'], fl_m['tp'] + fl_m['fp'], 3),
            'floor_event_recall': ratio(fl_m['tp'], fl_m['tp'] + fl_m['fn'], 3),
            'call_event_precision': ratio(ac_m['tp'], ac_m['tp'] + ac_m['fp'], 3),
            'call_event_recall': ratio(ac_m['tp'], ac_m['tp'] + ac_m['fn'], 3),
            'call_false_positives': ac_m['fp'],
            'fc_sotc_precision': ratio(fc_m['tp'], fc_m['tp'] + fc_m['fp'], 3),
            'fc_sotc_recall': ratio(fc_m['tp'], fc_m['tp'] + fc_m['fn'], 3),
            'resp_start_precision': ratio(s_m['tp'], s_m['tp'] + s_m['fp'], 3),
            'resp_start_recall': ratio(s_m['tp'], s_m['tp'] + s_m['fn'], 3),
            'resp_end_precision': ratio(e_m['tp'], e_m['tp'] + e_m['fp'], 3),
            'resp_end_recall': ratio(e_m['tp'], e_m['tp'] + e_m['fn'], 3),
            'trigger_payload_n': len(tool_events),
            'trigger_payload_exact': trigger_exact,
            'trigger_payload_exact_rate': ratio(trigger_exact, len(tool_events), 3),
        },
        'reference_tools': ref_tools,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--model', default='/workspace/chroma_duplex_demo/models/qwen3.5-4b')
    ap.add_argument('--windows', default=','.join(WINDOWS))
    ap.add_argument('--out', default='')
    ap.add_argument('--feedback', choices=('reference', 'delay', 'drop', 'silence'),
                    default='reference')
    ap.add_argument('--generated-feedback-root', default='',
                    help='optional root with generated feedback caches; when set, '
                         '--feedback generated uses real-talker cache instead of recorded codes')
    ap.add_argument('--feedback-delay', type=int, default=2)
    ap.add_argument('--feedback-drop-prob', type=float, default=0.15)
    ap.add_argument('--seed', type=int, default=2026)
    ap.add_argument('--max-ticks', type=int, default=0)
    ap.add_argument('--aligned-audio-root', default='/workspace/fd_work/duplex_audio_v5')
    args = ap.parse_args()
    model, tok, fusion, heads, fc_dec, _, has_resp = load_model(args.ckpt, args.model)
    print(f'SEQ_LOADED {args.ckpt} has_resp_ctrl={has_resp}', flush=True)
    names = [x.strip() for x in args.windows.split(',') if x.strip()]
    result = {'ckpt': args.ckpt, 'has_resp_ctrl': bool(has_resp), 'windows': {}}
    for name in names:
        p = WINDOWS[name] if name in WINDOWS else Path(name)
        w = S21.build_batch([p], tok, True, True,
                            stream_contract=SC.STREAM_ALIGNED_CONTRACT_VERSION,
                            aligned_audio_root=args.aligned_audio_root)[0]
        gen_path = None
        if args.generated_feedback_root:
            g = Path(args.generated_feedback_root) / p.parent.parent.name / p.parent.name / p.name
            if not g.exists():
                raise SystemExit(f'generated feedback cache missing for {p}: {g}')
            gen_path = str(g)
        r = run_sequential(w, model, tok, fusion, heads, fc_dec, args.feedback,
                           delay=args.feedback_delay, drop_prob=args.feedback_drop_prob,
                           has_resp=has_resp, seed=args.seed, max_ticks=args.max_ticks,
                           generated_feedback_path=gen_path)
        result['windows'][name] = r
        print('SEQ_WINDOW', name, json.dumps({
            'segments': [(s['start'], s['end'], s['text'][:100]) for s in r['segments']],
            'tools': len(r['tool_events']), 'metrics': r['metrics'],
        }, ensure_ascii=False), flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2))
        print('SEQ_WROTE', args.out, flush=True)


if __name__ == '__main__':
    main()
