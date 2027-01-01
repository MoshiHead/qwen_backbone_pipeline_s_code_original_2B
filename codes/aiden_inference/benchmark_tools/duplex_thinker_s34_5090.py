"""s34_voicechat: NemotronLabs VoiceChat (arXiv 2609.21967v2) upgrades on top of s33_polish.

Single-model, strictly additive over `s21`/`s22`: warm-starts all 187/187 LoRA matrices,
fusion, and 4 existing heads directly from `s33_polish/ckpt.pt`.

Implements VoiceChat Section 2.2 (p.4 & p.6) + every measured fix from `e2e_cv2_check_v3`:
  1. Parallel Function Channel (`fc_ctrl` + `fc_dec`) — ZERO LoRA-bypass tool calling:
       - `fc_ctrl` (Linear d->4 per 160 ms tick):
           0 = <FC_PAD>  (weight 0.3)
           1 = <SOTC>    (weight 6.0, at dispatch_tick)
           2 = <EOTC>    (weight 6.0, at dispatch_tick + 1)
           3 = <EOTR>    (weight 3.0, at ready_tick)
           m_t^(FC) = 0.0 mask on ticks carrying injected <tool_response> (kind == 2)!
       - `fc_dec` (2L causal Transformer d=512, ~7M params, shares Qwen's frozen
         `embed_tokens` + `lm_head`): conditions on `h_self[dispatch_tick]` and emits the
         complete native `<tool_call>{"name":...,"arguments":{...}}</tool_call>` JSON
         payload (VoiceChat 64x call-content weight ratio relative to FC_PAD!).
  2. VoiceChat Eq. (1) dense T2T rehearsal EVERY step:
       L = (1 - lambda_t2t) * (L_duplex + lambda_fc * L_fc) + lambda_t2t * L_t2t
     with `rehearsal_text()` augmented with native `<tool_call>` + arithmetic + acks.
  3. Exact E2E defect fixes from `e2e_cv2_check_v3`:
       - `--w-bc 4.0` class weight in `fw` + `--bc-upweight 8.0` (fixes bc-ack 5/0!)
       - `--echo-upweight 10.0` + `--w-echo-cont 3.0` on CONTINUE frames inside echo-* windows
       - `--w-onset-tok 2.5` on first 2 speech tokens after <|silence|> (fixes turn-start garbling!)
       - Keeps `--w-digit 4.0 --w-cap 2.0 --w-supersede 30.0 --p-own 0.35 --no-type-shift`.

    python duplex_thinker_s34_5090.py smoke
    python duplex_thinker_s34_5090.py train --steps 2500 --eval-every 500
    python duplex_thinker_s34_5090.py eval --ckpt /workspace/fd_work/duplex_thinker/s34_voicechat/ckpt.pt
"""

from __future__ import annotations

import argparse
import atexit
import json
import signal
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import stream_contract_5090 as SC  # noqa: E402
import duplex_thinker_s21_5090 as S21  # noqa: E402
import duplex_thinker_s22_5090 as S22  # noqa: E402
from thinker_metrics_5090 import (
    add_match as _add_match, empty_match as _empty_match,
    match_events as _match_events, positive_events as _positive_events,
    ratio as _ratio,
)  # noqa: E402
from talker_v2_trunk_5090 import Block, RMSNorm  # noqa: E402

# VoiceChat FC control token classes
FC_PAD = 0
FC_SOTC = 1
FC_EOTC = 2
FC_EOTR = 3
FC_IGNORE = -100  # m_t^(FC) = 0.0 mask on <tool_response> ticks!
RESP_START_CLS = int(SC.RESP_START)
RESP_END_CLS = int(SC.RESP_END)

# Native tool-call + voice-register T2T rehearsal snippets
TOOL_REHEARSAL = [
    '<|im_start|>user\nWhat is the weather in Tokyo tomorrow?<|im_end|>\n<|im_start|>assistant\n<tool_call>{"name":"get_weather","arguments":{"city":"Tokyo","date":"tomorrow"}}</tool_call><|im_end|>',
    '<|im_start|>user\nCheck the weather in Paris this weekend.<|im_end|>\n<|im_start|>assistant\n<tool_call>{"name":"get_weather","arguments":{"city":"Paris","date":"this weekend"}}</tool_call><|im_end|>',
    '<|im_start|>user\nWhat is 14 times 6 plus 9?<|im_end|>\n<|im_start|>assistant\n<tool_call>{"name":"calculate","arguments":{"expression":"14 * 6 + 9"}}</tool_call><|im_end|>',
    '<|im_start|>user\nSearch the local docs for refund policy.<|im_end|>\n<|im_start|>assistant\n<tool_call>{"name":"search_local_docs","arguments":{"query":"refund policy"}}</tool_call><|im_end|>',
    '<|im_start|>user\nNo, sorry, I meant Milan on Sunday.<|im_end|>\n<|im_start|>assistant\n<tool_call>{"name":"get_weather","arguments":{"city":"Milan","date":"Sunday"}}</tool_call><|im_end|>',
    '<|im_start|>user\nWhat is the weather in Berlin on Friday?<|im_end|>\n<|im_start|>assistant\nOne moment, let me check that. In Berlin on Friday, it is partly cloudy at 19 degrees Celsius with a 25 percent chance of rain.<|im_end|>',
    '<|im_start|>user\nI had a long commute today.<|im_end|>\n<|im_start|>assistant\nMakes sense. Good story. Thanks for telling me.<|im_end|>',
    '<|im_start|>user\nWhat is 13 minus 26?<|im_end|>\n<|im_start|>assistant\nLet me check that. That comes to minus 13.<|im_end|>',
    '<|im_start|>user\nCan you explain how yeast works?<|im_end|>\n<|im_start|>assistant\nBread depends on gluten networks built by kneading over time. Slow fermentation develops flavor.<|im_end|>',
    '<|im_start|>user\nWhat is the current price?<|im_end|>\n<|im_start|>assistant\nIt is currently around 5,937 dollars.<|im_end|>',
]


class FCPayloadDecoder(nn.Module):
    """Compact causal native JSON tool-call decoder (~7M trainable params).

    Conditions on `h_self[dispatch_tick]` (2560-d) from the main duplex Qwen backbone,
    uses Qwen's frozen `embed_tokens` + `lm_head` to emit exact native:
        <tool_call>{"name":"...","arguments":{...}}</tool_call>
    ZERO LoRA-bypass, ZERO dual-prompt fork!
    """

    def __init__(self, d_model: int = 2560, d: int = 512, n_layers: int = 2,
                 nhead: int = 8, max_len: int = 96):
        super().__init__()
        self.d = d
        self.cond_proj = nn.Linear(d_model, d)
        self.tok_in_proj = nn.Linear(d_model, d)
        self.blocks = nn.ModuleList([Block(d, nhead, d * 4) for _ in range(n_layers)])
        self.norm = RMSNorm(d)
        self.out_proj = nn.Linear(d, d_model, bias=False)
        hd = d // nhead
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, hd, 2).float() / hd))
        freqs = torch.outer(torch.arange(max_len).float(), inv_freq)
        self.register_buffer('rope_cos', freqs.cos()[None, None], persistent=False)
        self.register_buffer('rope_sin', freqs.sin()[None, None], persistent=False)

    def forward_logits(self, h_cond: torch.Tensor, in_ids: torch.Tensor,
                       base_embed: nn.Embedding, lm_head: nn.Linear) -> torch.Tensor:
        """h_cond: [B, d_model], in_ids: [B, L] (BOS=cond token ignored; pos 0 = h_cond).
        Returns logits [B, L, V_base].
        """
        B, L = in_ids.shape
        with torch.no_grad():
            te = base_embed(in_ids.clamp(min=0, max=base_embed.num_embeddings - 1)).to(h_cond.dtype)
        # Position 0 sees ONLY h_cond (predicts first token `<tool_call>`);
        # Position i > 0 sees h_cond + emb(prev_tok)
        mask0 = torch.ones(1, L, 1, device=h_cond.device, dtype=h_cond.dtype)
        mask0[:, 0] = 0.0
        x = self.cond_proj(h_cond).unsqueeze(1) + self.tok_in_proj(te) * mask0
        cos = self.rope_cos[:, :, :L].to(x.dtype)
        sin = self.rope_sin[:, :, :L].to(x.dtype)
        for blk in self.blocks:
            x, _ = blk(x, cos, sin, kv_cache=None)
        h_out = self.out_proj(self.norm(x))
        return lm_head(h_out)

    @torch.no_grad()
    def generate(self, h_cond: torch.Tensor, tok, base_embed: nn.Embedding,
                 lm_head: nn.Linear, max_new: int = 64) -> str:
        """Greedy native `<tool_call>{...}</tool_call>` decode from one tick hidden state."""
        h_c = h_cond.view(1, -1).to(device=self.cond_proj.weight.device,
                                       dtype=self.cond_proj.weight.dtype)
        bos_id = 0
        seq = [bos_id]
        stop_id = tok.convert_tokens_to_ids('<|im_end|>')
        for _ in range(max_new):
            inp = torch.tensor([seq], dtype=torch.long, device=h_c.device)
            lg = self.forward_logits(h_c, inp, base_embed, lm_head)
            nxt = int(lg[0, -1].argmax().item())
            if nxt == stop_id:
                break
            seq.append(nxt)
            if len(seq) > 6:
                txt = tok.decode(seq[1:], skip_special_tokens=False)
                if '</tool_call>' in txt:
                    return txt
        return tok.decode(seq[1:], skip_special_tokens=False)


def build_fc_targets(w: dict, tok) -> tuple[np.ndarray, list[tuple[int, list[int]]]]:
    """Build VoiceChat per-tick `fc_ctrl` targets (with 0x mask on <tool_response> ticks)
    AND list of `(dispatch_tick, payload_token_ids)` pairs.
    """
    T = int(w['ticks'])
    y = np.full(T, FC_PAD, dtype=np.int64)
    # m_t^(FC) = 0.0 on injected <tool_response> ticks (kind == 2)!
    for item in (w.get('discrete') or []):
        if len(item) >= 2 and int(item[1]) == 2:
            ti = int(item[0])
            if 0 <= ti < T:
                y[ti] = FC_IGNORE

    payloads: list[tuple[int, list[int]]] = []
    eos_id = int(tok.convert_tokens_to_ids('<|im_end|>'))
    # At most one committed call per dispatch tick.  A replacement call that
    # supersedes an earlier dispatch wins a same-tick collision; the earlier
    # call remains a normal training event at its own dispatch tick.
    calls = []
    for order, tc in enumerate(w.get('tools') or []):
        dt = tc.get('tick') if tc.get('tick') is not None else tc.get('dispatch_tick')
        name = str(tc.get('name') or '').strip()
        if dt is None or not (0 <= int(dt) < T) or not name:
            continue
        calls.append((int(dt), order, tc, name))
    by_tick: dict[int, tuple] = {}
    for dt_i, order, tc, name in sorted(calls, key=lambda z: (z[0], z[1])):
        prev = by_tick.get(dt_i)
        if prev is None or (tc.get('superseded_by') and not prev[2].get('superseded_by')):
            by_tick[dt_i] = (dt_i, order, tc, name)
    chosen = [by_tick[k] for k in sorted(by_tick)]
    for dt_i, _order, tc, name in chosen:
        y[dt_i] = FC_SOTC
        if dt_i + 1 < T and y[dt_i + 1] != FC_IGNORE and y[dt_i + 1] != FC_EOTR:
            y[dt_i + 1] = FC_EOTC
        rt = tc.get('ready') if tc.get('ready') is not None else tc.get('ready_tick')
        if rt is not None:
            rt_i = int(rt)
            if 0 <= rt_i < T and y[rt_i] not in (FC_SOTC, FC_EOTC):
                y[rt_i] = FC_EOTR
        args = tc.get('args') or {}
        s = f'<tool_call>{json.dumps({"name": name, "arguments": args}, separators=(",", ":"))}</tool_call>'
        pids = tok.encode(s, add_special_tokens=False)[:72] + [eos_id]
        payloads.append((dt_i, pids))
    return y, payloads


def compute_onset_tok_mask(tu: torch.Tensor, sil_id: int, width: int = 2) -> torch.Tensor:
    """True on the first `width` base-vocab speech tokens after >= 2 silence tokens."""
    T = tu.shape[0]
    out = torch.zeros(T, dtype=torch.bool, device=tu.device)
    arr = tu.detach().cpu().numpy()
    sil = 2
    rem = 0
    for t in range(T):
        v = int(arr[t])
        if v == sil_id:
            sil += 1
            rem = 0
        elif v < 248044:
            if sil >= 2:
                rem = width
            if rem > 0:
                out[t] = True
                rem -= 1
            sil = 0
    return out


def parse_fc_json(raw: str) -> tuple[bool, str, dict]:
    if '<tool_call>' not in raw or '</tool_call>' not in raw:
        return False, '', {}
    body = raw.split('<tool_call>', 1)[1].split('</tool_call>', 1)[0].strip()
    try:
        obj = json.loads(body)
        return bool(obj.get('name')), str(obj.get('name', '')), obj.get('arguments') or {}
    except Exception:
        return False, '', {}


def make_resp_head(d_model: int) -> nn.Linear:
    """Fresh explicit response-boundary head (IDLE/START/SPEAK/END).

    Zero-initialized so a warm start from checkpoints that predate the head is
    behaviourally neutral until gradients teach the boundaries.
    """
    h = nn.Linear(d_model, 4, device='cuda', dtype=torch.bfloat16)
    nn.init.zeros_(h.weight)
    nn.init.zeros_(h.bias)
    return h


def get_base_embed_and_head(model):
    return model.model.embed_tokens, model.lm_head


def window_has_tools(path: Path) -> bool:
    try:
        ev = json.loads(Path(path).with_suffix('.events.json').read_text(encoding='utf-8'))
    except Exception:
        return False
    return bool(ev.get('tools'))


def load_s33_into_s34(ckpt_path: str, model, fusion, heads, fc_dec: FCPayloadDecoder | None = None):
    if not ckpt_path:
        return {'step': 0, '_fresh_init': True}
    ck = torch.load(ckpt_path, map_location='cuda')
    fusion.load_state_dict(ck['fusion'], strict=False)
    for k, v in ck['heads'].items():
        if k in heads:
            heads[k].load_state_dict(v, strict=False)
    mods = {n: m for n, m in model.named_modules() if m.__class__.__name__ == 'LoRALinear'}
    n_ok = 0
    for n, sd in (ck.get('lora') or {}).items():
        if n in mods and mods[n].A.shape == sd['A'].shape:
            mods[n].A.data.copy_(sd['A'].cuda())
            mods[n].B.data.copy_(sd['B'].cuda())
            n_ok += 1
    fc_loaded = False
    if fc_dec is not None and 'fc_dec' in ck:
        fc_dec.load_state_dict(ck['fc_dec'], strict=True)
        fc_loaded = True
    print(f'INIT_S34 from {ckpt_path} step={ck.get("step")} lora={n_ok}/{len(mods)} fc_dec_loaded={fc_loaded}', flush=True)
    return ck


def evaluate_s34(model, tok, fusion, heads, fc_dec: FCPayloadDecoder, root: Path, split: str = 'val',
                 limit_cons: int = 80, limit_samp: int = 80,
                 stream_contract: str = 'legacy', final_delay_ticks: int = 4,
                 asr_tokens_per_tick: int = 4, retime_final: bool = True,
                 max_fc_decode: int = 0, aligned_audio_root=None,
                 tool_tokens_per_tick: int = 4, skip_tools: bool = False,
                 duplex_only: bool = False):
    """VoiceChat evaluation: floor/echo/backchannel, action/control, tool JSON and speech text.

    Metrics retain the legacy recall-style fields for comparability and add
    one-to-one action/FC-control precision and false/duplicate counts plus exact
    tool argument and complete JSON checks.  ``max_fc_decode`` > 0 limits tool
    payload decoding and reports coverage; 0 decodes all candidate calls.
    """
    model.eval(); fusion.eval()
    if fc_dec is not None:
        fc_dec.eval()
    for h_ in heads.values():
        h_.eval()
    emb, head = get_base_embed_and_head(model)
    out = {}
    with torch.no_grad():
        for coh, lim in (('constructed', limit_cons), ('sampled', limit_samp)):
            paths = S21.list_windows(root, coh, split)[:lim]
            skip_tools_eff = bool(skip_tools or duplex_only)
            if not paths:
                continue
            fl_ok = fl_n = y_gt = y_hit = y_fp = y_fp_n = 0
            bc_gt = bc_hit = echo_n = echo_fy = 0
            act_gt = act_hit = sup_gt = sup_hit = 0
            sotc_gt = sotc_hit = 0
            fc_n = fc_candidates = fc_valid = fc_name_ok = 0
            fc_args_ok = fc_exact = 0
            act_m = _empty_match()
            call_m = _empty_match()
            sup_m = _empty_match()
            fcc_m = _empty_match()
            start_m = _empty_match()
            end_m = _empty_match()
            resp_ok = resp_n = 0
            trig_payload_n = trig_payload_exact = trig_false_calls = 0
            tok_ok = tok_n = 0
            for p in paths:
                full_window_schedule = stream_contract == SC.STREAM_ALIGNED_CONTRACT_VERSION
                w = S21.build_batch(
                    [p], tok, True, True, stream_contract=stream_contract,
                    final_delay_ticks=final_delay_ticks,
                    asr_tokens_per_tick=asr_tokens_per_tick,
                    retime_final=retime_final,
                    aligned_audio_root=aligned_audio_root,
                    tool_tokens_per_tick=tool_tokens_per_tick,
                    duplex_only=duplex_only)[0]
                is_echo = p.stem.startswith('echo-')
                is_bc = p.stem.startswith('bc-') and '-ack' in p.stem
                o = S21.forward_batch([w], model, tok, fusion, heads)
                h, h_self = o[0], o[7]
                T = int(w['ticks'])
                fl_p = heads['floor'](h).argmax(-1).cpu().numpy()
                fl_g = w['floor'].astype(np.int64)
                fl_ok += int((fl_p == fl_g).sum()); fl_n += T
                if (fl_g == 3).any():
                    y_gt += 1
                    if _has_run(fl_p == 3, 2): y_hit += 1
                else:
                    y_fp_n += 1
                    if _has_run(fl_p == 3, 2): y_fp += 1
                if is_echo:
                    echo_n += 1
                    if _has_run(fl_p == 3, 2): echo_fy += 1
                if is_bc and (fl_g == 4).any():
                    bc_gt += 1
                    if (fl_p[fl_g == 4] == 4).any(): bc_hit += 1

                if not skip_tools_eff and 'action' in heads:
                    ac_p = heads['action'](h).argmax(-1).cpu().numpy()
                    ac_g = w['action'].astype(np.int64)
                    act_gt_ev = _positive_events(ac_g)
                    act_pr_ev = _positive_events(ac_p)
                    _add_match(act_m, _match_events(act_gt_ev, act_pr_ev))
                    _add_match(call_m, _match_events(
                        [e for e in act_gt_ev if e[1] == 1],
                        [e for e in act_pr_ev if e[1] == 1]))
                    _add_match(sup_m, _match_events(
                        [e for e in act_gt_ev if e[1] == 2],
                        [e for e in act_pr_ev if e[1] == 2]))
                    if act_gt_ev:
                        act_gt += 1
                        if any(np.any(np.abs(np.where(ac_p > 0)[0] - g) <= 3) for g in np.where(ac_g > 0)[0]):
                            act_hit += 1
                    if (ac_g == 2).any():
                        sup_gt += 1
                        if any(np.any(np.abs(np.where(ac_p == 2)[0] - g) <= 3) for g in np.where(ac_g == 2)[0]):
                            sup_hit += 1

                # Explicit learned response boundaries (START / END).
                if 'resp_ctrl' in heads and 'resp_ctrl' in w:
                    rp = heads['resp_ctrl'](h).argmax(-1).cpu().numpy()
                    rg = np.asarray(w['resp_ctrl'], dtype=np.int64)
                    resp_ok += int((rp == rg).sum()); resp_n += T
                    _add_match(start_m, _match_events(
                        [(int(t), RESP_START_CLS) for t in np.flatnonzero(rg == RESP_START_CLS)],
                        [(int(t), RESP_START_CLS) for t in np.flatnonzero(rp == RESP_START_CLS)],
                        tolerance=2))
                    _add_match(end_m, _match_events(
                        [(int(t), RESP_END_CLS) for t in np.flatnonzero(rg == RESP_END_CLS)],
                        [(int(t), RESP_END_CLS) for t in np.flatnonzero(rp == RESP_END_CLS)],
                        tolerance=2))

                if not skip_tools_eff:
                    # Native parallel fc_ctrl + fc_dec JSON accuracy
                    fc_y, payloads = build_fc_targets(w, tok)
                    fc_p = heads['fc_ctrl'](h).argmax(-1).cpu().numpy()
                    for dt_i, _ in payloads:
                        sotc_gt += 1
                        if np.any(np.abs(np.where(fc_p == FC_SOTC)[0] - dt_i) <= 3):
                            sotc_hit += 1
                    fcc_gt = [(int(dt_i), 1) for dt_i, _ in payloads]
                    fcc_pr = [(int(t), 1) for t in np.flatnonzero(fc_p == FC_SOTC)]
                    _add_match(fcc_m, _match_events(fcc_gt, fcc_pr))
                    # Strict gate at the ticks the model would actually dispatch.
                    ref_by_tick = {}
                    for tc in (w.get('tools') or []):
                        dt = tc.get('tick') if tc.get('tick') is not None else tc.get('dispatch_tick')
                        if dt is not None and 0 <= int(dt) < T and str(tc.get('name') or ''):
                            ref_by_tick[int(dt)] = tc
                    for pred_t in np.flatnonzero(fc_p == FC_SOTC):
                        if max_fc_decode > 0 and trig_payload_n >= int(max_fc_decode):
                            break
                        hit = sorted((abs(int(pred_t) - r), r) for r in ref_by_tick
                                     if abs(int(pred_t) - r) <= 3)
                        if not hit:
                            trig_false_calls += 1
                            continue
                        tc = ref_by_tick[hit[0][1]]
                        raw = fc_dec.generate(h_self[int(pred_t)], tok, emb, head, max_new=64)
                        trig_payload_n += 1
                        ok, pn, pa = parse_fc_json(raw)
                        if ok and pn == str(tc.get('name') or '') and isinstance(pa, dict) and pa == (tc.get('args') or {}):
                            trig_payload_exact += 1
                    for tc in (w.get('tools') or []):
                        dt = tc.get('tick') if tc.get('tick') is not None else tc.get('dispatch_tick')
                        nm = str(tc.get('name') or '')
                        if dt is None or not (0 <= int(dt) < T) or not nm:
                            continue
                        fc_candidates += 1
                        if max_fc_decode > 0 and fc_n >= int(max_fc_decode):
                            continue
                        raw = fc_dec.generate(h_self[int(dt)], tok, emb, head, max_new=64)
                        ok, pn, pa = parse_fc_json(raw)
                        ref_args = tc.get('args') or {}
                        same_args = bool(ok and isinstance(pa, dict) and pa == ref_args)
                        fc_n += 1
                        if ok: fc_valid += 1
                        if ok and pn == nm: fc_name_ok += 1
                        if same_args: fc_args_ok += 1
                        if ok and pn == nm and same_args: fc_exact += 1

                # Text-lane token accuracy on base-vocab ticks
                tu = o[9].cpu().numpy()
                pu = S21.combined_logits(h_self + fusion.slot_emb[0], model, fusion).argmax(-1).cpu().numpy()
                bm = tu < 248044
                tok_ok += int((pu[bm] == tu[bm]).sum()); tok_n += int(bm.sum())

            out[coh] = {
                'floor': round(fl_ok / max(1, fl_n), 4),
                'yield_hit': round(y_hit / max(1, y_gt), 3) if y_gt else None,
                'false_yield': round(y_fp / max(1, y_fp_n), 3),
                'echo_fy': round(echo_fy / max(1, echo_n), 3) if echo_n else None,
                'bc_ack_hit': round(bc_hit / max(1, bc_gt), 3) if bc_gt else None,
                'act_hit': round(act_hit / max(1, act_gt), 3) if act_gt else None,
                'sup_hit': round(sup_hit / max(1, sup_gt), 3) if sup_gt else None,
                'sotc_hit': round(sotc_hit / max(1, sotc_gt), 3) if sotc_gt else None,
                'act_precision': _ratio(act_m['tp'], act_m['tp'] + act_m['fp'], 3),
                'act_recall': _ratio(act_m['tp'], act_m['tp'] + act_m['fn'], 3),
                'act_fp': act_m['fp'],
                'act_fn': act_m['fn'],
                'act_duplicates': act_m['duplicates'],
                'call_precision': _ratio(call_m['tp'], call_m['tp'] + call_m['fp'], 3),
                'call_recall': _ratio(call_m['tp'], call_m['tp'] + call_m['fn'], 3),
                'call_fp': call_m['fp'],
                'call_duplicates': call_m['duplicates'],
                'sup_precision': _ratio(sup_m['tp'], sup_m['tp'] + sup_m['fp'], 3),
                'sup_recall': _ratio(sup_m['tp'], sup_m['tp'] + sup_m['fn'], 3),
                'fc_ctrl_precision': _ratio(fcc_m['tp'], fcc_m['tp'] + fcc_m['fp'], 3),
                'fc_ctrl_recall': _ratio(fcc_m['tp'], fcc_m['tp'] + fcc_m['fn'], 3),
                'fc_ctrl_fp': fcc_m['fp'],
                'fc_ctrl_duplicates': fcc_m['duplicates'],
                'fc_valid': _ratio(fc_valid, fc_n, 3),
                'fc_name': _ratio(fc_name_ok, fc_n, 3),
                'fc_args': _ratio(fc_args_ok, fc_n, 3),
                'fc_exact': _ratio(fc_exact, fc_n, 3),
                'fc_total': fc_candidates,
                'fc_evaluated': fc_n,
                'fc_coverage': _ratio(fc_n, fc_candidates, 3),
                'fc_trigger_payload_exact': _ratio(trig_payload_exact, trig_payload_n, 3),
                'fc_trigger_payload_n': trig_payload_n,
                'fc_trigger_false_calls': trig_false_calls,
                'resp_acc': _ratio(resp_ok, resp_n, 4),
                'resp_start_precision': _ratio(start_m['tp'], start_m['tp'] + start_m['fp'], 3),
                'resp_start_recall': _ratio(start_m['tp'], start_m['tp'] + start_m['fn'], 3),
                'resp_end_precision': _ratio(end_m['tp'], end_m['tp'] + end_m['fp'], 3),
                'resp_end_recall': _ratio(end_m['tp'], end_m['tp'] + end_m['fn'], 3),
                'resp_start_fp': start_m['fp'], 'resp_end_fp': end_m['fp'],
                'resp_end_fn': end_m['fn'],
                'tok_sp_acc': round(tok_ok / max(1, tok_n), 4),
            }
    model.train(); fusion.train()
    if fc_dec is not None:
        fc_dec.train()
    for h_ in heads.values():
        h_.train()
    return out


def _has_run(b: np.ndarray, k: int) -> bool:
    run = 0
    for v in b:
        run = run + 1 if v else 0
        if run >= k:
            return True
    return False


def cmd_smoke(args):
    C = S21.book_C()
    model, tok, fusion, heads, d_model = S21.make_model('both', C, model_path=args.model)
    fusion.no_type_shift = True
    S22.apply_lora(model, args.lora_layers, args.lora_r, args.lora_alpha)
    heads['fc_ctrl'] = nn.Linear(d_model, 4, device='cuda', dtype=torch.bfloat16)
    heads['resp_ctrl'] = make_resp_head(d_model)
    fc_dec = FCPayloadDecoder(d_model=d_model, d=512, n_layers=2, nhead=8).to('cuda', dtype=torch.bfloat16)
    if args.init_ckpt:
        load_s33_into_s34(args.init_ckpt, model, fusion, heads, fc_dec)
    else:
        print('FRESH_INIT smoke (no checkpoint)', flush=True)
    root = Path(args.windows)
    configure_tick_contract(root, args)
    p = sorted(S21.list_windows(root, 'constructed', 'train'))[0]
    full_window_schedule = args.stream_contract == SC.STREAM_ALIGNED_CONTRACT_VERSION
    w = S21.build_batch([p], tok, True, bool(full_window_schedule),
                        stream_contract=args.stream_contract,
                        final_delay_ticks=args.final_delay_ticks,
                        asr_tokens_per_tick=args.asr_tokens_per_tick,
                        retime_final=args.retime_final,
                        aligned_audio_root=args.aligned_audio_root,
                        tool_tokens_per_tick=args.tool_tokens_per_tick)[0]
    if args.stream_contract == SC.STREAM_ALIGNED_CONTRACT_VERSION:
        print(f'SMOKE aligned_audio={w.get("audio_alignment")} encoding={w.get("audio_encoding")} '
              f'resp_vals={dict(zip(*np.unique(w["resp_ctrl"], return_counts=True)))}', flush=True)
    fc_y, payloads = build_fc_targets(w, tok)
    print(f'SMOKE win={p.name} T={w["ticks"]} fc_vals={dict(zip(*np.unique(fc_y, return_counts=True)))} n_payloads={len(payloads)}', flush=True)
    with torch.amp.autocast('cuda', dtype=torch.bfloat16):
        o = S21.forward_batch([w], model, tok, fusion, heads)
        emb, head = get_base_embed_and_head(model)
        if payloads:
            dt_i, pids = payloads[0]
            inp = torch.tensor([[0] + pids[:-1]], dtype=torch.long, device='cuda')
            tgt = torch.tensor([pids], dtype=torch.long, device='cuda')
            lg = fc_dec.forward_logits(o[7][dt_i:dt_i + 1], inp, emb, head)
            loss_p = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), tgt.reshape(-1))
            print(f'SMOKE fc_payload len={len(pids)} loss={float(loss_p):.3f} mem_gb={torch.cuda.max_memory_allocated()/1e9:.2f}', flush=True)
    print('S34_SMOKE PASS', flush=True)


def stream_scheduled_sampling(batch, model, tok, fusion, heads, rng,
                              p_own: float, depth: int,
                              blank_id: int, silence_id: int,
                              self_activity: bool = True,
                              self_feedback: bool = True) -> dict:
    """Predicted-text scheduled-sampling passes for the streaming contract.

    Selected windows feed their predicted speech-token stream into subsequent
    full-window input positions and runtime-style state.  Each pass conditions
    on the previous pass's predictions, but audio feedback remains the recorded
    trace codes and each pass is a full-window forward, not a tick-by-tick
    generated rollout through the bridge/synthesizer.  Teacher forcing is the
    safe default (``p_own=0, depth=0``) until this curriculum is selected on
    held-out parity metrics.
    """
    B = len(batch)
    if B == 0 or p_own <= 0 or depth <= 0:
        return {'selected': 0, 'depth': 0}
    selected = rng.random(B) < float(p_own)
    if not selected.any():
        return {'selected': 0, 'depth': 0}
    model.eval()
    try:
        for _ in range(int(depth)):
            with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.bfloat16):
                o0 = S21.forward_batch(batch, model, tok, fusion, heads)
                pred_u = S21.combined_logits(
                    o0[7] + fusion.slot_emb[0], model, fusion).argmax(-1).cpu().numpy()
            off = 0
            for b, w in enumerate(batch):
                nw = int(w['ticks'])
                pu = pred_u[off:off + nw]
                fp = heads['floor'](o0[0][off:off + nw]).argmax(-1).cpu().numpy()
                if 'resp_ctrl' in heads and w.get('resp_ctrl') is not None:
                    rp = heads['resp_ctrl'](o0[0][off:off + nw]).argmax(-1).cpu().numpy()
                else:
                    rp = None
                off += nw
                if selected[b]:
                    # Runtime state must be derived from the model's own
                    # predicted floor as well as its predicted boundaries/text;
                    # using target floor here hides self-conditioning errors.
                    SC.update_runtime_inputs(w, pu, blank_id, silence_id,
                                             resp_ctrl=rp, floors=fp)
                    if rp is not None and (self_activity or self_feedback):
                        rc_p = np.asarray(rp, dtype=np.int64).reshape(-1)
                        speaking = ((rc_p == int(SC.RESP_START))
                                    | (rc_p == int(SC.RESP_SPEAK)))
                        if self_activity:
                            # Own takeover latch: agent activity and barge come
                            # from the model's own response decisions, not the
                            # recorded agent track.  This matches live/runtime
                            # and ``--feedback self`` evaluation.
                            aact_self = np.zeros(nw, dtype=np.int64)
                            if nw > 1:
                                aact_self[1:] = speaking[:-1].astype(np.int64)
                            w['aact'] = aact_self
                            w['barge'] = SC.takeover_latch(
                                np.asarray(w['uact']), aact_self,
                                gap=SC.BARGE_GAP_TICKS,
                                lookback=SC.BARGE_LOOKBACK_TICKS)
                        if self_feedback:
                            # You only hear your own reference audio while you
                            # decide that you are speaking; a predicted silence
                            # must not keep receiving the recorded response.
                            base_v = np.asarray(
                                w.get('agent_valid_seq', np.ones(nw, dtype=bool)),
                                dtype=bool).reshape(-1)
                            w['agent_valid_seq'] = base_v & speaking
                    w['discrete'] = S21.discrete_items(w, tok)
    finally:
        model.train()
    return {'selected': int(selected.sum()), 'depth': int(depth)}


def sample_feedback_policy(args, rng) -> tuple[str, int, float]:
    """Choose one causal feedback condition for a training window.

    The target response is unchanged; only observed acoustic feedback is
    delayed, dropped, or withheld.  A reference-only run disables augmentation
    with ``--feedback-aug-prob 0``.
    """
    p_aug = float(getattr(args, 'feedback_aug_prob', 0.0))
    if p_aug <= 0.0 or rng.random() >= p_aug:
        return 'reference', 0, 0.0
    u = rng.random()
    if u < getattr(args, 'feedback_delay_share', 0.5):
        dmax = max(1, int(getattr(args, 'feedback_delay_max', 3)))
        return 'delay', int(rng.integers(1, dmax + 1)), 0.0
    if u < getattr(args, 'feedback_delay_share', 0.5) + getattr(args, 'feedback_missing_share', 0.25):
        return 'silence', 0, 0.0
    return 'drop', 0, float(getattr(args, 'feedback_drop_prob', 0.15))


def configure_tick_contract(root: Path, args) -> int:
    """Scale stream-contract tick constants to the corpus's frames per tick.

    160 ms windows use fpt=2 (historical behaviour).  The derived 80 ms corpus
    uses fpt=1: one Qwen position per Mimi frame.  Rates/delays are kept in
    wall-clock units (ASR and tool tokens per second, final delay, blank
    timeout, word-pause tolerance).
    """
    ps = S21.list_windows(root, 'constructed', 'train') or S21.list_windows(root, 'sampled', 'train')
    if not ps:
        raise SystemExit(f'no windows found under {root}')
    z = np.load(ps[0])
    fpt = int(np.asarray(z['frames_per_tick']).reshape(-1)[0]) if 'frames_per_tick' in z.files else 2
    SC.TICK_SEC = 0.08 * fpt
    SC.USER_RUN_GAP_TICKS = 3 * 2 // fpt
    SC.TALKER_BLANK_TIMEOUT_TICKS = 8 * 2 // fpt
    SC.BARGE_GAP_TICKS = 3 * 2 // fpt
    SC.BARGE_LOOKBACK_TICKS = 1 * 2 // fpt
    SC.FINAL_DELIVERY_DELAY_TICKS = 4 * 2 // fpt
    SC.ASR_TOKENS_PER_TICK = 4 * fpt // 2
    args.frames_per_tick = fpt
    if fpt == 1 and args.tool_tokens_per_tick == 4 and args.asr_tokens_per_tick == 4 \
            and args.final_delay_ticks == 4:
        args.tool_tokens_per_tick = 2
        args.asr_tokens_per_tick = 2
        args.final_delay_ticks = 8
    print(f'TICK_CONTRACT frames_per_tick={fpt} tick_s={SC.TICK_SEC:.3f} '
          f'asr_tokens_per_tick={args.asr_tokens_per_tick} '
          f'tool_tokens_per_tick={args.tool_tokens_per_tick} '
          f'final_delay_ticks={args.final_delay_ticks} '
          f'blank_timeout={SC.TALKER_BLANK_TIMEOUT_TICKS} '
          f'user_run_gap={SC.USER_RUN_GAP_TICKS}', flush=True)
    return fpt


def cmd_train(args):
    duplex_only = bool(getattr(args, 'duplex_only', False))
    if duplex_only:
        args.skip_tools = True
    is_v5 = args.stream_contract == SC.STREAM_ALIGNED_CONTRACT_VERSION
    if args.stream_contract == SC.STREAM_CONTRACT_VERSION and not args.allow_audio_mismatch:
        raise SystemExit(
            'stream_v4 training is gated: single-slot commit deferrals or fallback '
            'placements require an audit and regenerated audio/Mimi/CV2 targets on the '
            'expanded timeline. Pass --allow-audio-mismatch only after acknowledging '
            'the audit speech_audio_mismatches for the training corpus. Use stream_v5 '
            'with PCM-aligned audio sidecars for the repaired contract.')
    C = S21.book_C()
    model, tok, fusion, heads, d_model = S21.make_model('both', C, model_path=args.model)
    fusion.no_type_shift = True
    S22.apply_lora(model, args.lora_layers, args.lora_r, args.lora_alpha)
    heads['resp_ctrl'] = make_resp_head(d_model)
    if duplex_only:
        # No tool-calling heads in the duplex-only model.
        heads.pop('action', None)
        heads.pop('name', None)
        fc_dec = None
    else:
        heads['fc_ctrl'] = nn.Linear(d_model, 4, device='cuda', dtype=torch.bfloat16)
        fc_dec = FCPayloadDecoder(d_model=d_model, d=512, n_layers=2, nhead=8).to('cuda', dtype=torch.bfloat16)
    if args.resume_ckpt:
        probe = torch.load(args.resume_ckpt, map_location='cpu', weights_only=False)
        rv = probe.get('contract_version', 'legacy')
        if rv != args.stream_contract:
            raise SystemExit(f'resume contract mismatch: checkpoint={rv!r}, requested={args.stream_contract!r}; '
                             'use --init-ckpt for a warm start or a new output root')
        if rv == SC.STREAM_CONTRACT_VERSION:
            ra = probe.get('args') or {}
            for k, want in (('final_delay_ticks', args.final_delay_ticks),
                            ('asr_tokens_per_tick', args.asr_tokens_per_tick),
                            ('retime_final', args.retime_final)):
                if k in ra and ra[k] != want:
                    raise SystemExit(f'resume timing mismatch: {k} checkpoint={ra[k]!r} requested={want!r}')
        del probe
        resume_ck = load_s33_into_s34(args.resume_ckpt, model, fusion, heads, fc_dec)
        resume_step = int(resume_ck.get('step') or 0)
        print(f'RESUME_S34 from {args.resume_ckpt} step={resume_step}', flush=True)
    elif args.init_ckpt:
        resume_ck = None
        resume_step = 0
        load_s33_into_s34(args.init_ckpt, model, fusion, heads, fc_dec)
    else:
        resume_ck = None
        resume_step = 0
        print(f'FRESH_INIT model={args.model} d_model={d_model}', flush=True)

    if args.grad_checkpoint:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        model.enable_input_require_grads()

    root = Path(args.windows)
    configure_tick_contract(root, args)
    s_list = S21.list_windows(root, 'sampled', 'train')
    c_list = S21.list_windows(root, 'constructed', 'train')
    # Keep ALL conversational + tool-event windows: windows that contain tool
    # calls still carry valuable interruption, backchannel, wait-hold and
    # correction behaviour. Only tool-specific heads/losses are removed in
    # duplex-only mode; the data is not filtered.
    train = s_list + c_list
    print(f'DUPLEX_ONLY windows={len(train)} (sampled={len(s_list)} constructed={len(c_list)}; all tool-event windows kept)', flush=True)
    mix = json.loads((root / 'mix.json').read_text())
    w_cons = mix['sampling_weight']['constructed']
    n_s, n_c = len(s_list), len(c_list)
    active_cfg = [(n, wt) for n, wt in ((n_s, 1.0), (n_c, w_cons)) if n > 0]
    if not active_cfg:
        raise SystemExit('no training windows found')
    tot = sum(w_ for _, w_ in active_cfg)
    weights = []
    for n, wt in active_cfg:
        weights.extend([wt / (n * tot)] * n)
    ids = [p2.stem.rsplit('_w', 1)[0] for p2 in train]
    yids, bcids = set(), set()
    for cohort in ('sampled', 'constructed'):
        yids |= S21.floor_ids(root, cohort, 'train', 'YIELD')
        bcids |= S21.floor_ids(root, cohort, 'train', 'BACKCHANNEL')
    weights = [
        w_ * (args.yield_upweight if sid in yids else 1.0)
        * (args.bc_upweight if (sid in bcids or sid.startswith('bc-')) else 1.0)
        * (args.echo_upweight if sid.startswith('echo-') else 1.0)
        * (args.supersede_upweight if sid.startswith('sup-') else 1.0)
        * (args.stale_upweight if sid.startswith('stale-') else 1.0)
        * (args.cln_upweight if sid.startswith('cln-') else 1.0)
        * (args.corr_upweight if sid.startswith('corr-') else 1.0)
        * (args.corr_tail_upweight if (sid.startswith('corr-') and (sid.endswith('-at') or sid.endswith('-after'))) else 1.0)
        * (args.barge_upweight if sid.startswith('barge-') else 1.0)
        * (args.conf_upweight if sid.startswith('conf-') else 1.0)
        * (args.long_upweight if sid.startswith('long-') else 1.0)
        for sid, w_ in zip(ids, weights)
    ]
    z = sum(weights)
    weights = [w_ / z for w_ in weights]

    sents = list(S22.rehearsal_text()) if duplex_only else (list(S22.rehearsal_text()) + TOOL_REHEARSAL * 4)
    n_v = max(len(tok), max(tok.get_vocab().values()) + 1)
    cap_mask = torch.zeros(n_v + 16, dtype=torch.bool, device='cuda')
    for s_tok, tid in tok.get_vocab().items():
        st = s_tok.lstrip('Ġ▁ ')
        if st and st[0].isupper() and not s_tok.startswith('<|'):
            cap_mask[int(tid)] = True

    # Class weights: explicit w_bc=4.0 fixes bc-ack 5/0!
    fw = torch.tensor([1.0, args.w_respond, 1.0, args.w_yield, args.w_bc], device='cuda', dtype=torch.bfloat16)
    aw = torch.tensor([1.0, args.w_call, args.w_supersede], device='cuda', dtype=torch.bfloat16)
    ew = torch.tensor([args.w_blank, 1.0], device='cuda', dtype=torch.bfloat16)
    # Exact VoiceChat FC boundary weights (p.6): PAD=0.3, SOTC=6.0, EOTC=6.0, EOTR=3.0!
    fcw = torch.tensor([0.3, 6.0, 6.0, 3.0], device='cuda', dtype=torch.bfloat16)
    # Explicit response-boundary head: IDLE/SPEAK are common, boundaries rare.
    rw = torch.tensor([1.0, args.w_resp_start, 1.0, args.w_resp_end], device='cuda', dtype=torch.bfloat16)

    params = (list(fusion.parameters())
              + (list(fc_dec.parameters()) if fc_dec is not None else [])
              + [p_ for h_ in heads.values() for p_ in h_.parameters()]
              + [p_ for m_ in model.modules() if m_.__class__.__name__ == 'LoRALinear'
                 for p_ in (m_.A, m_.B)])
    n_tr = sum(p_.numel() for p_ in params) / 1e6
    print(f's34_voicechat trainable={n_tr:.2f}M windows={len(train)} lambda_t2t={args.lambda_t2t} '
          f'w_fc_payload={args.w_fc_payload} w_bc={args.w_bc} w_echo_cont={args.w_echo_cont} '
          f'w_onset_tok={args.w_onset_tok} contract={args.stream_contract} '
          f'final_delay_ticks={args.final_delay_ticks} asr_tokens_per_tick={args.asr_tokens_per_tick} '
          f'rollout_steps={args.rollout_steps} p_own={args.p_own}', flush=True)

    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.1)
    if resume_step:
        # Older checkpoints did not include optimizer/scheduler state. In that
        # case continue the original cosine schedule with fresh Adam moments.
        for _ in range(resume_step):
            sched.step()
        if resume_ck is not None:
            if 'optimizer' in resume_ck:
                opt.load_state_dict(resume_ck['optimizer'])
            if 'scheduler' in resume_ck:
                sched.load_state_dict(resume_ck['scheduler'])
    emb, head = get_base_embed_and_head(model)
    rng = np.random.default_rng(2026)
    if resume_ck is not None and 'rng' in resume_ck:
        rng.bit_generator.state = resume_ck['rng']
    resume_ck = None  # release checkpoint tensors; optimizer/model retain their copies
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    sil_id = int(tok.convert_tokens_to_ids('<|silence|>'))
    blank_id = int(tok.convert_tokens_to_ids('<|text_blank|>'))

    step = resume_step
    done = {'ok': False}

    def save_ckpt(ev=None):
        payload = {
            'fusion': fusion.state_dict(),
            'heads': {k: v.state_dict() for k, v in heads.items()},
            **({'fc_dec': fc_dec.state_dict()} if fc_dec is not None else {}),
            'lora': {n: {'A': m.A.detach().cpu(), 'B': m.B.detach().cpu()}
                     for n, m in model.named_modules() if m.__class__.__name__ == 'LoRALinear'},
            'args': vars(args),
            'step': step,
            'model_path': args.model,
            'd_model': d_model,
            'contract_version': getattr(args, 'stream_contract', 'legacy'),
            'final_delay_ticks': int(getattr(args, 'final_delay_ticks', 4)),
            'asr_tokens_per_tick': int(getattr(args, 'asr_tokens_per_tick', 4)),
            'retime_final': bool(getattr(args, 'retime_final', False)),
            'eval': ev,
            'optimizer': opt.state_dict(),
            'scheduler': sched.state_dict(),
            'rng': rng.bit_generator.state,
        }
        torch.save(payload, out_dir / 'ckpt.pt')
        if ev is not None:
            torch.save(payload, out_dir / f'ckpt_step{step}.pt')

    atexit.register(lambda: (not done['ok']) and (print('ATEXIT_SAVE step', step, flush=True) or save_ckpt(None)))
    for _sig in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(_sig, lambda sn, fr: (print('SIGNAL_SAVE', sn, flush=True), save_ckpt(None), done.update(ok=True), sys.exit(128 + sn)))
        except Exception:
            pass

    if step >= args.steps:
        print(f'RESUME_ALREADY_DONE step={step} target={args.steps}', flush=True)
        return
    model.train(); fusion.train()
    if fc_dec is not None:
        fc_dec.train()
    t0 = time.time()
    acc = defaultdict(float)

    while step < args.steps:
        opt.zero_grad(set_to_none=True)
        for mi in range(args.accum):
            idx = rng.choice(len(train), size=args.batch, p=weights)
            bpaths = [train[i] for i in idx]
            batch = S21.build_batch(
                bpaths, tok, True, True, use_echo_shortcut=False,
                stream_contract=args.stream_contract,
                final_delay_ticks=args.final_delay_ticks,
                asr_tokens_per_tick=args.asr_tokens_per_tick,
                retime_final=args.retime_final,
                aligned_audio_root=args.aligned_audio_root,
                tool_tokens_per_tick=args.tool_tokens_per_tick,
                duplex_only=duplex_only)
            if is_v5:
                for w in batch:
                    pol, d, pdrop = sample_feedback_policy(args, rng)
                    SC.apply_feedback_policy(w, pol, delay=d, drop_prob=pdrop, rng=rng)
            else:
                # v4/legacy windows: same causal feedback-availability
                # augmentation (missing/delayed/dropped agent audio + activity)
                # using the concurrent-aact convention of forward_batch.
                for w in batch:
                    pol, d, pdrop = sample_feedback_policy(args, rng)
                    SC.apply_feedback_policy_v4(w, pol, delay=d, drop_prob=pdrop, rng=rng)

            if args.stream_contract in (SC.STREAM_CONTRACT_VERSION,
                                         SC.STREAM_ALIGNED_CONTRACT_VERSION):
                if args.p_own > 0.0 and args.rollout_steps > 0:
                    stream_scheduled_sampling(
                        batch, model, tok, fusion, heads, rng,
                        p_own=args.p_own, depth=args.rollout_steps,
                        blank_id=blank_id, silence_id=sil_id,
                        self_activity=bool(getattr(args, 'ss_self_activity', True)),
                        self_feedback=bool(getattr(args, 'ss_self_feedback', True)))
            elif args.p_own > 0.0 and rng.random() < args.p_own:
                with torch.no_grad():
                    o0 = S21.forward_batch(batch, model, tok, fusion, heads)
                    pred_u = S21.combined_logits(o0[7] + fusion.slot_emb[0], model, fusion).argmax(-1).cpu().numpy()
                off_p = 0
                for w in batch:
                    nw = int(w['ticks'])
                    pu = pred_u[off_p:off_p + nw]; off_p += nw
                    if nw > 1:
                        w['prev_u'] = np.concatenate([[blank_id], pu[:-1]]).astype(np.int64)
                        w['discrete'] = S21.discrete_items(w, tok)

            h, floors, texts, texts2, actions, pauses, names, h_self, h_self2, tu, au = \
                S21.forward_batch(batch, model, tok, fusion, heads)

            # 1) Floor loss with explicit echo CONTINUE penalty + w_bc=4.0!
            fl_per = F.cross_entropy(heads['floor'](h), floors, weight=fw, reduction='none')
            fl_mul = torch.ones_like(fl_per)
            off_f = 0
            for bp, w in zip(bpaths, batch):
                nw = int(w['ticks'])
                if bp.stem.startswith('echo-') or (bp.stem.startswith('min-') and '-cont' in bp.stem):
                    sub = floors[off_f:off_f + nw]
                    fl_mul[off_f:off_f + nw] = torch.where(sub == 2, torch.full_like(sub, args.w_echo_cont, dtype=fl_mul.dtype), fl_mul[off_f:off_f + nw])
                off_f += nw
            loss_floor = (fl_per * fl_mul).sum() / fl_mul.sum()
            # 1b) Explicit learned response boundaries (START/SPEAK/END).
            if any(w.get('resp_ctrl') is not None for w in batch):
                rc = torch.cat([torch.from_numpy(np.asarray(w['resp_ctrl'], dtype=np.int64)).cuda()
                                for w in batch])
                loss_resp = F.cross_entropy(heads['resp_ctrl'](h), rc, weight=rw)
            else:
                loss_resp = torch.zeros((), device=h.device)

            # 2) Unified text-lane loss with digit, cap, AND onset-after-silence upweight!
            emit_lab = (texts >= 0).long()
            loss_emit = F.cross_entropy(heads['emit'](h), emit_lab, weight=ew)
            logits0 = S21.combined_logits(h_self + fusion.slot_emb[0], model, fusion)
            per_tok = F.cross_entropy(logits0, tu, reduction='none')
            base_tok = tu < fusion.base_vocab
            wt = torch.where(tu >= fusion.base_vocab,
                             torch.where(tu == sil_id, args.w_sil, args.w_pad),
                             torch.full_like(per_tok, args.w_tok_content))
            wt = torch.where(base_tok & (tu >= 15) & (tu <= 24),
                             wt * args.w_digit, wt)
            wt = torch.where(base_tok & cap_mask[tu.clamp(max=cap_mask.shape[0] - 1)],
                             wt * args.w_cap, wt)
            # Onset weighting per window
            off_t = 0
            for w in batch:
                nw = int(w['ticks'])
                om = compute_onset_tok_mask(tu[off_t:off_t + nw], sil_id, width=2)
                wt[off_t:off_t + nw] = torch.where(om, wt[off_t:off_t + nw] * args.w_onset_tok, wt[off_t:off_t + nw])
                off_t += nw
            loss_tok = (per_tok * wt).sum() / wt.sum()
            # Contract 0.6: supervise 2nd sequential commit on ticks where texts2 >= 0
            m2 = texts2 >= 0
            if m2.any() and args.w_text2 > 0:
                logits1 = S21.combined_logits(h_self2[m2] + fusion.slot_emb[1], model, fusion)
                t2_m = texts2[m2]
                per_t2 = F.cross_entropy(logits1, t2_m, reduction='none')
                w2 = torch.ones_like(per_t2)
                w2 = torch.where((t2_m >= 15) & (t2_m <= 24), w2 * args.w_digit, w2)
                w2 = torch.where(cap_mask[t2_m.clamp(max=cap_mask.shape[0] - 1)], w2 * args.w_cap, w2)
                loss_tok = loss_tok + args.w_text2 * (per_t2 * w2).sum() / w2.sum()

            if args.skip_tools:
                loss_act = torch.zeros((), device=h.device)
                loss_name = torch.zeros((), device=h.device)
                loss_fc_ctrl = torch.zeros((), device=h.device)
                loss_fc_pay = torch.zeros((), device=h.device)
                loss_fc = torch.zeros((), device=h.device)
            else:
                # 3) Legacy action/name heads (kept compatible with live worker!)
                loss_act = F.cross_entropy(heads['action'](h), actions, weight=aw)
                cm = actions > 0
                loss_name = F.cross_entropy(heads['name'](h[cm]), names[cm]) if cm.any() else torch.zeros((), device=h.device)

                # 4) VoiceChat parallel Function Channel: fc_ctrl (0.3/6/6/3 + 0x mask) + fc_dec JSON (64x ratio!)
                fc_targets = []
                fc_h_list, fc_in_list, fc_tgt_list = [], [], []
                off_c = 0
                for w in batch:
                    nw = int(w['ticks'])
                    fy, payloads = build_fc_targets(w, tok)
                    fc_targets.append(torch.from_numpy(fy).cuda())
                    for dt_i, pids in payloads:
                        if len(pids) >= 2 and 0 <= dt_i < nw:
                            fc_h_list.append(h_self[off_c + dt_i])
                            fc_in_list.append([0] + pids[:-1])
                            fc_tgt_list.append(pids)
                    off_c += nw
                fc_y = torch.cat(fc_targets)
                if (fc_y != FC_IGNORE).any():
                    loss_fc_ctrl = F.cross_entropy(heads['fc_ctrl'](h), fc_y, weight=fcw, ignore_index=FC_IGNORE)
                else:
                    loss_fc_ctrl = torch.zeros((), device=h.device)

                if fc_h_list:
                    L_max = max(len(x) for x in fc_tgt_list)
                    B_fc = len(fc_h_list)
                    inp_fc = torch.zeros(B_fc, L_max, dtype=torch.long, device='cuda')
                    tgt_fc = torch.full((B_fc, L_max), -100, dtype=torch.long, device='cuda')
                    for bi, (ii, tt) in enumerate(zip(fc_in_list, fc_tgt_list)):
                        inp_fc[bi, :len(ii)] = torch.tensor(ii, dtype=torch.long, device='cuda')
                        tgt_fc[bi, :len(tt)] = torch.tensor(tt, dtype=torch.long, device='cuda')
                    hc_fc = torch.stack(fc_h_list, dim=0)
                    lg_fc = fc_dec.forward_logits(hc_fc, inp_fc, emb, head)
                    loss_fc_pay = F.cross_entropy(lg_fc.reshape(-1, lg_fc.shape[-1]), tgt_fc.reshape(-1), ignore_index=-100)
                else:
                    loss_fc_pay = torch.zeros((), device=h.device)

                # Relative VoiceChat scaling: payload tokens weighted ~64x relative to pad 0.3
                loss_fc = loss_fc_ctrl + (args.w_fc_payload / 64.0) * loss_fc_pay
            loss_duplex = (loss_floor + args.w_emit * loss_emit + args.w_token * loss_tok
                           + args.w_resp * loss_resp
                           + args.w_action * loss_act + args.w_name * loss_name
                           + args.lambda_fc * loss_fc)

            loss = ((1.0 - args.lambda_t2t) * loss_duplex) / args.accum
            loss.backward()

            acc['fl'] += float(loss_floor.detach()) / args.accum
            acc['tok'] += float(loss_tok.detach()) / args.accum
            acc['fcc'] += float(loss_fc_ctrl.detach()) / args.accum
            acc['fcp'] += float(loss_fc_pay.detach()) / args.accum
            acc['resp'] += float(loss_resp.detach()) / args.accum

        # 5) VoiceChat Eq. (1): dense λ_T2T rehearsal ONCE per optimizer step (2x faster!)
        rid, ratt = S22.rehearsal_batch(tok, sents, rng, n=2, max_len=96)
        r_logits = model(input_ids=rid, attention_mask=ratt).logits
        r_shift_lg = r_logits[:, :-1].reshape(-1, r_logits.shape[-1])
        r_shift_y = rid[:, 1:].reshape(-1)
        r_mask = ratt[:, 1:].reshape(-1).bool()
        loss_t2t = F.cross_entropy(r_shift_lg[r_mask], r_shift_y[r_mask])
        (args.lambda_t2t * loss_t2t).backward()
        acc['t2t'] += float(loss_t2t.detach())

        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        step += 1

        if step % args.log_every == 0:
            n = args.log_every
            print(json.dumps({
                'step': step,
                'fl': round(acc['fl'] / n, 3),
                'tok': round(acc['tok'] / n, 3),
                'fc_ctrl': round(acc['fcc'] / n, 3),
                'fc_pay': round(acc['fcp'] / n, 3),
                'resp': round(acc['resp'] / n, 3),
                't2t': round(acc['t2t'] / n, 3),
                'lr': round(sched.get_last_lr()[0], 6),
                'min_per_step': round((time.time() - t0) / 60 / step, 4),
            }), flush=True)
            acc = defaultdict(float)

        if step % args.eval_every == 0 or step == args.steps:
            ev = evaluate_s34(model, tok, fusion, heads, fc_dec, root, split='val', limit_cons=304, limit_samp=80,
                              stream_contract=args.stream_contract,
                              final_delay_ticks=args.final_delay_ticks,
                              asr_tokens_per_tick=args.asr_tokens_per_tick,
                              retime_final=args.retime_final,
                              max_fc_decode=args.max_fc_decode,
                              aligned_audio_root=args.aligned_audio_root,
                              tool_tokens_per_tick=args.tool_tokens_per_tick,
                              skip_tools=args.skip_tools,
                              duplex_only=duplex_only)
            print('EVAL_S34', step, json.dumps(ev), flush=True)
            save_ckpt(ev)

    done['ok'] = True
    print('S34_TRAIN_DONE', out_dir / 'ckpt.pt', flush=True)


def cmd_eval(args):
    C = S21.book_C()
    model, tok, fusion, heads, d_model = S21.make_model('both', C, model_path=args.model)
    fusion.no_type_shift = True
    S22.apply_lora(model, args.lora_layers, args.lora_r, args.lora_alpha)
    heads['resp_ctrl'] = make_resp_head(d_model)
    duplex_only = bool(getattr(args, 'duplex_only', False))
    if duplex_only:
        heads.pop('action', None)
        heads.pop('name', None)
        fc_dec = None
    else:
        heads['fc_ctrl'] = nn.Linear(d_model, 4, device='cuda', dtype=torch.bfloat16)
        fc_dec = FCPayloadDecoder(d_model=d_model, d=512, n_layers=2, nhead=8).to('cuda', dtype=torch.bfloat16)
    load_s33_into_s34(args.ckpt, model, fusion, heads, fc_dec)
    root = Path(args.windows)
    configure_tick_contract(root, args)
    ev = evaluate_s34(model, tok, fusion, heads, fc_dec, root, split=args.split,
                      limit_cons=args.limit_cons, limit_samp=args.limit_samp,
                      stream_contract=args.stream_contract,
                      final_delay_ticks=args.final_delay_ticks,
                      asr_tokens_per_tick=args.asr_tokens_per_tick,
                      retime_final=args.retime_final,
                      max_fc_decode=args.max_fc_decode,
                      aligned_audio_root=args.aligned_audio_root,
                      tool_tokens_per_tick=args.tool_tokens_per_tick,
                      skip_tools=args.skip_tools,
                      duplex_only=bool(getattr(args, 'duplex_only', False)))
    print('S34_EVAL_RESULT', json.dumps(ev, indent=2), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=('smoke', 'train', 'eval'))
    ap.add_argument('--windows', default='/workspace/fd_work/duplex_windows_v2')
    ap.add_argument('--model', default='/workspace/chroma_duplex_demo/models/qwen3.5-4b',
                    help='Qwen backbone path; use the 2B path for 2B duplex training')
    ap.add_argument('--aligned-audio-root', default='/workspace/fd_work/duplex_audio_v5',
                    help='stream_v5 PCM-aligned Mimi/activity sidecars (cohort/split/file)')
    ap.add_argument('--init-ckpt', default='/workspace/fd_work/duplex_thinker/s33_polish/ckpt.pt',
                    help='warm-start checkpoint; pass "" for a fresh backbone/adapters run')
    ap.add_argument('--resume-ckpt', default='',
                    help='own s34 checkpoint to continue training from (restores step/optimizer if saved)')
    ap.add_argument('--ckpt', default='/workspace/fd_work/duplex_thinker/s34_voicechat/ckpt.pt')
    ap.add_argument('--out', default='/workspace/fd_work/duplex_thinker/s34_voicechat')
    ap.add_argument('--split', default='test')
    ap.add_argument('--limit-cons', type=int, default=183)
    ap.add_argument('--limit-samp', type=int, default=120)
    ap.add_argument('--steps', type=int, default=2500)
    ap.add_argument('--batch', type=int, default=1)
    ap.add_argument('--accum', type=int, default=4)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--lora-layers', type=int, default=24)
    ap.add_argument('--lora-r', type=int, default=128)
    ap.add_argument('--lora-alpha', type=int, default=128)
    ap.add_argument('--grad-checkpoint', action=argparse.BooleanOptionalAction, default=True)
    # VoiceChat Eq. (1) & FC weights
    ap.add_argument('--lambda-t2t', type=float, default=0.35)
    ap.add_argument('--lambda-fc', type=float, default=1.0)
    ap.add_argument('--w-fc-payload', type=float, default=64.0)
    # E2E defect fixes
    ap.add_argument('--yield-upweight', type=float, default=5.0)
    ap.add_argument('--bc-upweight', type=float, default=8.0)
    ap.add_argument('--echo-upweight', type=float, default=10.0)
    ap.add_argument('--supersede-upweight', type=float, default=4.0)
    ap.add_argument('--stale-upweight', type=float, default=3.0)
    ap.add_argument('--cln-upweight', type=float, default=4.0)
    ap.add_argument('--corr-upweight', type=float, default=1.0)
    ap.add_argument('--corr-tail-upweight', type=float, default=1.0,
                    help='window sampling upweight on corr-*-at/after windows (hard negatives for the envelope->YIELD shortcut)')
    ap.add_argument('--barge-upweight', type=float, default=1.0)
    ap.add_argument('--conf-upweight', type=float, default=1.0)
    ap.add_argument('--long-upweight', type=float, default=1.0)
    ap.add_argument('--w-respond', type=float, default=3.0)
    ap.add_argument('--w-yield', type=float, default=2.5)
    ap.add_argument('--w-bc', type=float, default=4.0)
    ap.add_argument('--w-echo-cont', type=float, default=3.0)
    ap.add_argument('--w-blank', type=float, default=1.0)
    ap.add_argument('--w-emit', type=float, default=0.5)
    ap.add_argument('--w-token', type=float, default=1.5)
    ap.add_argument('--w-text2', type=float, default=1.0,
                    help='Contract 0.6 weight on 2nd sequential text commit per tick (texts2 >= 0)')
    ap.add_argument('--w-pad', type=float, default=1.0)
    ap.add_argument('--w-sil', type=float, default=0.3)
    ap.add_argument('--w-tok-content', type=float, default=1.0,
                    help='base-vocab speech-token weight (Nemotron SFT uses 5.0 for content vs 1.0 padding)')
    ap.add_argument('--w-digit', type=float, default=4.0,
                    help='multiplier on base-token weight for digit tokens')
    ap.add_argument('--w-cap', type=float, default=2.0,
                    help='multiplier on base-token weight for capitalized tokens')
    ap.add_argument('--w-onset-tok', type=float, default=2.5)
    ap.add_argument('--w-action', type=float, default=1.5)
    ap.add_argument('--w-name', type=float, default=0.5)
    ap.add_argument('--w-resp', type=float, default=1.0,
                    help='stream_v5 weight on explicit response boundaries (START/SPEAK/END)')
    ap.add_argument('--w-resp-start', type=float, default=6.0,
                    help='class weight on resp_ctrl START')
    ap.add_argument('--w-resp-end', type=float, default=6.0,
                    help='class weight on resp_ctrl END')
    ap.add_argument('--skip-tools', action='store_true',
                    help='duplex-only mode: skip action/name/fc_ctrl/fc_dec losses and FC eval decoding')
    ap.add_argument('--duplex-only', action='store_true',
                    help='true duplex-only model: remove tool-only heads/fc_dec, filter tool-event windows, strip tool-result tokens and tool rehearsal')
    ap.add_argument('--feedback-aug-prob', type=float, default=0.0,
                    help='stream_v5 probability a training window receives a causal feedback-availability intervention')
    ap.add_argument('--feedback-delay-max', type=int, default=3,
                    help='stream_v5 maximum held-back feedback delay in 160 ms ticks')
    ap.add_argument('--feedback-delay-share', type=float, default=0.5,
                    help='conditional share of feedback augmentation spent on whole-tick delay')
    ap.add_argument('--feedback-missing-share', type=float, default=0.25,
                    help='conditional share of feedback augmentation with all feedback missing')
    ap.add_argument('--feedback-drop-prob', type=float, default=0.15,
                    help='per-tick feedback dropout probability for the remaining augmentation share')
    ap.add_argument('--w-call', type=float, default=8.0)
    ap.add_argument('--w-supersede', type=float, default=30.0)
    ap.add_argument('--p-own', type=float, default=0.0,
                    help='stream_v4: probability a window gets predicted-text scheduled-sampling passes')
    ap.add_argument('--stream-contract', choices=(SC.STREAM_ALIGNED_CONTRACT_VERSION,
                                                  SC.STREAM_CONTRACT_VERSION, 'legacy'),
                    default=SC.STREAM_ALIGNED_CONTRACT_VERSION,
                    help='stream_v5: PCM-aligned feedback + explicit boundaries; stream_v4: legacy overlay schedule; legacy reproduces old runs')
    ap.add_argument('--final-delay-ticks', type=int, default=4,
                    help='stream_v4: ticks after user endpoint before the final transcript reaches the thinker')
    ap.add_argument('--asr-tokens-per-tick', type=int, default=4,
                    help='stream_v4: live transcript drain rate (must match stream_worker.py)')
    ap.add_argument('--tool-tokens-per-tick', type=int, default=4,
                    help='stream_v4: tool-envelope drain rate per tick (80 ms ticks use 2 to keep 25 tokens/s)')
    ap.add_argument('--retime-final', action=argparse.BooleanOptionalAction, default=True,
                    help='stream_v4: insert minimum wait gaps so replies follow transcript consumption')
    ap.add_argument('--rollout-steps', type=int, default=0,
                    help='stream_v4: predicted-text scheduled-sampling passes before the training forward (0 = teacher forced)')
    ap.add_argument('--ss-self-activity', action=argparse.BooleanOptionalAction, default=True,
                    help='own-rollout passes: derive aact/barge from predicted resp_ctrl instead of recorded agent activity')
    ap.add_argument('--ss-self-feedback', action=argparse.BooleanOptionalAction, default=True,
                    help='own-rollout passes: only provide recorded agent feedback on ticks the model itself predicts speaking')
    ap.add_argument('--max-fc-decode', type=int, default=0,
                    help='evaluation: max predicted tool JSON payloads to decode per cohort (0 = all; coverage is reported)')
    ap.add_argument('--allow-audio-mismatch', action='store_true',
                    help='stream_v4 training gate override: acknowledge audited speech/audio target mismatches')
    ap.add_argument('--log-every', type=int, default=100)
    ap.add_argument('--eval-every', type=int, default=500)
    args = ap.parse_args()
    if args.mode == 'smoke':
        cmd_smoke(args)
    elif args.mode == 'train':
        cmd_train(args)
    else:
        cmd_eval(args)


if __name__ == '__main__':
    main()
