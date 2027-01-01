"""KV-forked background XML <tool_call> burst generator & benchmark.

Uses ONE single Qwen3.5-4B model (s32 checkpoint, no extra model in VRAM):
  - Main 160 ms duplex loop monitors audio + heads['action'] (CALL / SUPERSEDE).
  - The instant action fires at tick d, fork the causal prefix up through tick d,
    append Qwen's native `<|im_start|>assistant\\n<tool_call>\\n`, and run a
    blank-free greedy burst (stops on `</tool_call>` or `<|im_end|>`) to emit
    native XML tool calls with full arguments.
  - Because our LoRA is an additive delta over the frozen Qwen3.5-4B weights, we
    can also benchmark bypassing LoRA (`lora_off=True`) ONLY during the XML burst
    to compare duplex-adapted vs pretrained tool-calling accuracy.

    python duplex_xml_call_5090.py --ckpt /workspace/fd_work/duplex_thinker/s32_ownprev/ckpt.pt
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, '/workspace/fd_work/code')

import duplex_thinker_s21_5090 as S21  # noqa: E402
import duplex_thinker_s22_5090 as S22  # noqa: E402


def parse_tool_call(text: str) -> dict | None:
    """Parse Qwen3.5 native XML <function=NAME><parameter=K>V</parameter>...</function>
    or JSON {"name": ..., "arguments": {...}} inside a <tool_call> burst."""
    raw = text.strip()
    # 1) Native Qwen3.5 XML format
    m = re.search(r'<function=([A-Za-z0-9_]+)\s*>(.*?)(?:</function>|</tool_call>|$)',
                  raw, flags=re.S)
    if m:
        name = m.group(1).strip()
        body = m.group(2)
        args = {}
        for pm in re.finditer(
                r'<parameter=([A-Za-z0-9_]+)\s*>\s*(.*?)\s*</parameter>',
                body, flags=re.S):
            k = pm.group(1).strip()
            v = pm.group(2).strip()
            # Keep numbers as numbers when clean JSON literals
            if re.fullmatch(r'-?\d+', v):
                v = int(v)
            elif re.fullmatch(r'-?\d+\.\d+', v):
                v = float(v)
            args[k] = v
        return {'name': name, 'args': args, 'format': 'xml'}
    # 2) JSON fallback
    jm = re.search(r'\{.*\}', raw, flags=re.S)
    if jm:
        try:
            obj = json.loads(jm.group(0))
            name = obj.get('name') or obj.get('function')
            args = obj.get('arguments') or obj.get('args') or {}
            if name:
                return {'name': str(name), 'args': args, 'format': 'json'}
        except Exception:
            pass
    return None


def set_lora_enabled(model, enabled: bool):
    """Toggle additive LoRA deltas without allocating or copying weights."""
    for m in model.modules():
        if m.__class__.__name__ == 'LoRALinear':
            if not hasattr(m, '_orig_forward'):
                m._orig_forward = m.forward
            if enabled:
                m.forward = m._orig_forward
            else:
                # closure capturing m.base directly
                base = m.base
                m.forward = (lambda x, _b=base: _b(x))


def build_prefix_embeds(w, tick_end: int, model, tok, fusion):
    """Build exact causal input embeddings [1, L, d] through tick `tick_end`
    (matching s21/s32 forward_batch with no_type_shift=True)."""
    import torch
    from collections import defaultdict

    n = min(w['ticks'], tick_end + 1)
    uc = torch.zeros(1, n, 2, 8, dtype=torch.long, device='cuda')
    ac = torch.zeros(1, n, 2, 8, dtype=torch.long, device='cuda')
    valid = torch.zeros(1, n, dtype=torch.bool, device='cuda')
    st = torch.zeros(1, n, dtype=torch.long, device='cuda')
    dr = torch.zeros(1, n, dtype=torch.long, device='cuda')
    ec = torch.zeros(1, n, dtype=torch.long, device='cuda')
    uc[0] = torch.from_numpy(w['u_codes'][:n]).long().cuda()
    st[0] = torch.from_numpy(w['state'][:n]).long().cuda()
    dr[0] = torch.from_numpy(w['drop'][:n]).long().cuda()
    if 'echo' in w:
        ec[0] = torch.from_numpy(w['echo'][:n]).long().cuda()
    if n > 1:
        ac[0, 1:n] = torch.from_numpy(w['a_codes'][:n - 1]).long().cuda()
        valid[0, 1:n] = True
    audio = fusion(uc, ac, valid, st, dr, ec)  # [1, n, d]

    by_tick = defaultdict(list)
    for tick, kind, i in w['discrete']:
        if tick < n:
            by_tick[tick].append((kind, i))

    order = []
    for t in range(n):
        items_t = by_tick.get(t, [])
        for kind, i in items_t:
            if kind not in (4, 5):
                order.append((kind, i))
        order.append((0, t))
        for kind, i in items_t:
            if kind == 4:
                order.append((kind, i))

    L = len(order)
    d = audio.shape[-1]
    x = torch.zeros(1, L, d, dtype=torch.bfloat16, device='cuda')
    ap = [k for k, (kind, _) in enumerate(order) if kind == 0]
    ar = [i for kind, i in order if kind == 0]
    if ap:
        x[0, torch.tensor(ap, device='cuda')] = audio[0, torch.tensor(ar, device='cuda')]
    dp = [(k, kind, i) for k, (kind, i) in enumerate(order) if kind > 0]
    if dp:
        pos = torch.tensor([k for k, _, _ in dp], device='cuda')
        ids = torch.tensor([i for _, _, i in dp], device='cuda')
        base_ids = ids.clamp(max=fusion.base_vocab - 1)
        e = model.model.embed_tokens(base_ids)
        sp = ids >= fusion.base_vocab
        if sp.any():
            e = e.clone()
            e[sp] = fusion.special_emb[ids[sp] - fusion.base_vocab].to(e.dtype)
        x[0, pos] = e
    # Append native Qwen3.5 <tool_call> trigger so the burst starts cleanly
    trig = tok('<|im_start|>assistant\n<tool_call>\n',
               add_special_tokens=False)['input_ids']
    trig_t = torch.tensor([trig], dtype=torch.long, device='cuda')
    trig_e = model.model.embed_tokens(trig_t)
    return torch.cat([x, trig_e], dim=1)


def build_clean_chat_embeds(w, tick_end: int, model, tok, fusion):
    """Alternative clean burst fork: keep the EXACT prefix (tools+persona) and
    the committed ASR user text through tick_end formatted as native ChatML:
    <prefix><|im_start|>user\\n{asr_text}<|im_end|>\\n<|im_start|>assistant\\n<tool_call>\\n.
    Uses ONE single model, zero audio noise during the XML burst."""
    import torch

    pfx = w['prefix']
    # Committed user words up through tick_end (in order)
    words = [str(wd) for tk, wd in w['asr'] if tk <= tick_end and wd]
    # Also include prior agent turns for multi-turn context if needed
    user_txt = ' '.join(words).strip()
    tail = (f'<|im_start|>user\n{user_txt}<|im_end|>\n'
            f'<|im_start|>assistant\n<tool_call>\n')
    tail_ids = tok(tail, add_special_tokens=False)['input_ids']
    all_ids = list(pfx.tolist()) + tail_ids
    ids = torch.tensor([all_ids], dtype=torch.long, device='cuda')
    return model.model.embed_tokens(ids)


def xml_burst(prefix_emb, model, tok, max_new: int = 64):
    """Greedy blank-free autoregressive burst starting with `<tool_call>` open."""
    import torch

    stop_end_tag = '</tool_call>'
    im_end = int(tok.convert_tokens_to_ids('<|im_end|>'))
    t0 = time.perf_counter()
    with torch.no_grad():
        out = model.model(inputs_embeds=prefix_emb, use_cache=True)
        past = out.past_key_values
        logits = model.lm_head(out.last_hidden_state[:, -1:])
        nxt = logits.argmax(-1)  # [1, 1]
        gen = [int(nxt.item())]
        for _ in range(max_new - 1):
            if gen[-1] == im_end:
                break
            if len(gen) >= 4:
                cur_txt = tok.decode(gen, skip_special_tokens=False)
                if stop_end_tag in cur_txt:
                    break
            emb = model.model.embed_tokens(nxt)
            out = model.model(inputs_embeds=emb, past_key_values=past, use_cache=True)
            past = out.past_key_values
            logits = model.lm_head(out.last_hidden_state[:, -1:])
            nxt = logits.argmax(-1)
            gen.append(int(nxt.item()))
    ms = (time.perf_counter() - t0) * 1000.0
    txt = tok.decode(gen, skip_special_tokens=False)
    return txt, len(gen), ms


def norm_val(v) -> str:
    return re.sub(r'[^a-z0-9]', '', str(v).lower())


def score_args(exp: dict, pred: dict | None) -> tuple[bool, bool]:
    if not pred:
        return False, False
    name_ok = norm_val(pred['name']) == norm_val(exp.get('name', ''))
    if not name_ok:
        return False, False
    ea = exp.get('args') or {}
    pa = pred.get('args') or {}
    if not ea:
        return True, True
    ok = True
    for k, v in ea.items():
        if k not in pa:
            ok = False
            break
        if norm_val(pa[k]) != norm_val(v):
            ok = False
            break
    return True, ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='/workspace/fd_work/duplex_thinker/s32_ownprev/ckpt.pt')
    ap.add_argument('--windows', default='/workspace/fd_work/duplex_windows_v2')
    ap.add_argument('--lora-layers', type=int, default=24)
    ap.add_argument('--lora-r', type=int, default=128)
    ap.add_argument('--lora-alpha', type=int, default=128)
    ap.add_argument('--n-calls', type=int, default=24)
    ap.add_argument('--out-json', default='/workspace/fd_work/logs/xml_call_bench.json')
    args = ap.parse_args()

    import torch

    C = S21.book_C()
    model, tok, fusion, heads, d = S21.make_model('both', C)
    fusion.no_type_shift = True
    S22.apply_lora(model, args.lora_layers, args.lora_r, args.lora_alpha)
    ck = torch.load(args.ckpt, map_location='cuda')
    fusion.load_state_dict(ck['fusion'], strict=False)
    for k, v in ck['heads'].items():
        heads[k].load_state_dict(v)
    mods = {n: m for n, m in model.named_modules() if m.__class__.__name__ == 'LoRALinear'}
    for n, sd in (ck.get('lora') or {}).items():
        if n in mods:
            mods[n].A.data.copy_(sd['A'].cuda())
            mods[n].B.data.copy_(sd['B'].cuda())
    model.eval()

    paths = S21.list_windows(Path(args.windows), 'constructed', 'test')
    # Collect tool-call windows across chains, sup, warmup
    cases = []
    for p in paths:
        if not any(p.name.startswith(pre) for pre in ('chains-', 'sup-', 'warmup-')):
            continue
        w = S21.build_batch([p], tok)[0]
        if not w['tools']:
            continue
        c = w['tools'][0]
        if not c.get('name') or not (0 <= int(c['tick']) < w['ticks']):
            continue
        cases.append((p.name, w, c))
        if len(cases) >= args.n_calls:
            break
    print(f'Benchmarking {len(cases)} tool-call windows from constructed/test', flush=True)

    # Three modes on the EXACT same single Qwen3.5-4B model:
    #   1. duplex_fork_lora_on   : fork exact duplex embeddings (audio+ASR), LoRA ON
    #   2. duplex_fork_lora_off  : fork exact duplex embeddings (audio+ASR), LoRA bypassed
    #   3. chat_fork_lora_off    : clean ChatML fork (prefix + committed ASR), LoRA bypassed
    results = {}
    for mode, use_chat, lora_on in (
        ('duplex_fork_lora_on', False, True),
        ('duplex_fork_lora_off', False, False),
        ('chat_fork_lora_off', True, False),
    ):
        set_lora_enabled(model, lora_on)
        n_ok = a_ok = parsed = 0
        lat, toks = [], []
        samples = []
        for idx, (fname, w, c) in enumerate(cases):
            d_tick = int(c['tick'])
            if use_chat:
                emb = build_clean_chat_embeds(w, d_tick, model, tok, fusion)
            else:
                emb = build_prefix_embeds(w, d_tick, model, tok, fusion)
            txt, nt, ms = xml_burst(emb, model, tok, max_new=64)
            pred = parse_tool_call(txt)
            nm, ag = score_args(c, pred)
            parsed += int(pred is not None)
            n_ok += int(nm)
            a_ok += int(ag)
            if idx > 0:  # skip warmup cuda compile
                lat.append(ms)
                toks.append(nt)
            if len(samples) < 4:
                samples.append({'file': fname, 'exp': {'name': c['name'], 'args': c['args']},
                                'raw': txt[:160], 'parsed': pred, 'name_ok': nm, 'args_ok': ag,
                                'ms': round(ms, 1), 'toks': nt})
        n = len(cases)
        summary = {
            'n': n,
            'parsed': round(parsed / max(1, n), 3),
            'name_acc': round(n_ok / max(1, n), 3),
            'exact_args_acc': round(a_ok / max(1, n), 3),
            'ms_p50': round(float(np.median(lat)), 1) if lat else 0.0,
            'ms_p90': round(float(np.percentile(lat, 90)), 1) if lat else 0.0,
            'toks_mean': round(float(np.mean(toks)), 1) if toks else 0.0,
            'samples': samples,
        }
        results[mode] = summary
        print(f'MODE {mode:22s} | parsed {parsed:2d}/{n} | name {n_ok:2d}/{n} ({summary["name_acc"]:.3f}) | exact {a_ok:2d}/{n} ({summary["exact_args_acc"]:.3f}) | p50 {summary["ms_p50"]:6.1f}ms p90 {summary["ms_p90"]:6.1f}ms | {summary["toks_mean"]:.1f} toks', flush=True)
        for s in samples[:2]:
            print(f'   {s["file"]} exp={s["exp"]} -> {s["parsed"]} ({s["ms"]}ms)', flush=True)

    set_lora_enabled(model, True)
    Path(args.out_json).write_text(json.dumps(results, indent=2))
    print('SAVED', args.out_json, flush=True)


if __name__ == '__main__':
    main()
