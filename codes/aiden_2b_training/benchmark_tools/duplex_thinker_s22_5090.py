"""Duplex thinker — S2.2: LoRA adapter + clean-text rehearsal.

Why: heads-only tuning oscillates. Best floor config (s2b) had RESPOND .81 / false .10 but
emit duty .46; the class-weighted retrain (s21b) fixed duty (.06) and RESPOND (.66) but
dropped floor acc .85 and action .56. No single linear readout satisfies floor + emit +
action together, which is the representational signature the plan anticipated ("then
unfreeze a small Qwen adapter").

Adapter: manual LoRA (r=16, alpha=16) on every Linear in the top 12 layers, base frozen.
Rehearsal: every `--reh-every` micro-batches, a plain-text LM loss keeps Qwen's language
ability while the adapter moves.

    python duplex_thinker_s22_5090.py train --steps 1500 ...
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import duplex_thinker_s21_5090 as S21  # noqa: E402

CACHE = Path(os.environ.get('AIDEN_CACHE_DIR', '/workspace/fd_work/duplex_thinker'))
CONS_MANIFEST = Path('/workspace/fd_work/duplex_rendered/full/manifest.jsonl')


def apply_lora(model, layers=12, r=16, alpha=16):
    """Wrap every nn.Linear in the top `layers` transformer blocks with a LoRA delta."""
    import torch

    scale = alpha / r

    class LoRALinear(torch.nn.Module):
        def __init__(self, base):
            super().__init__()
            self.base = base
            for p in base.parameters():
                p.requires_grad_(False)
            self.A = torch.nn.Parameter(torch.zeros(r, base.in_features,
                                                    dtype=base.weight.dtype,
                                                    device=base.weight.device))
            self.B = torch.nn.Parameter(torch.zeros(base.out_features, r,
                                                    dtype=base.weight.dtype,
                                                    device=base.weight.device))
            torch.nn.init.normal_(self.A, std=0.01)

        def forward(self, x):
            return self.base(x) + (x @ self.A.t() @ self.B.t()) * scale

    # the LM head is frozen in this recipe; without an adapter on it the model can only
    # steer a fixed output layer, which is not enough to learn a token sequence it has
    # never emitted (measured: call tokens sat at chance after 250 steps)
    model.lm_head = LoRALinear(model.lm_head)

    blocks = model.model.layers
    n = len(blocks)
    wrapped = 0
    for i in range(n - layers, n):
        block = blocks[i]
        for name, mod in list(block.named_modules()):
            if isinstance(mod, torch.nn.Linear) and not isinstance(mod, LoRALinear):
                parts = name.split('.')
                parent = block
                for p in parts[:-1]:
                    parent = getattr(parent, p)
                setattr(parent, parts[-1], LoRALinear(mod))
                wrapped += 1
    params = [p for m in model.modules() if isinstance(m, LoRALinear)
              for p in (m.A, m.B)]
    print('lora_wrapped', wrapped, 'params_M', round(sum(p.numel() for p in params) / 1e6, 2),
          flush=True)
    return params


def rehearsal_text():
    """Agent lines from the constructed scripts (the corpus manifest's `turns` is a count)."""
    p = CACHE / 'rehearsal.json'
    if p.exists():
        return json.loads(p.read_text())
    sents = []
    src = Path('/workspace/fd_work/duplex_scripts/full')
    for f in sorted(src.glob('*.jsonl')):
        for line in f.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            turns = r.get('turns')
            if not isinstance(turns, list):
                continue
            for t in turns:
                if t.get('role') == 'agent':
                    txt = (t.get('text') or '').strip()
                    if 20 <= len(txt) <= 300:
                        sents.append(txt)
    p.write_text(json.dumps(sents))
    return sents


def rehearsal_batch(tok, sents, rng, n=4, max_len=64):
    import torch

    picks = [sents[i] for i in rng.choice(len(sents), size=n)]
    enc = tok(picks, add_special_tokens=False, padding=True, truncation=True,
              max_length=max_len, return_tensors='pt')
    ids = enc['input_ids'].cuda()
    att = enc['attention_mask'].cuda()
    return ids, att


def cmd_train(args) -> None:
    import torch
    import torch.nn.functional as F

    root = Path(args.windows)
    C = S21.book_C()
    model, tok, fusion, heads, d_model = S21.make_model(args.arm, C)
    fusion.no_type_shift = bool(getattr(args, 'no_type_shift', False))
    if fusion.no_type_shift:
        print('no_type_shift ON', flush=True)
    lora = apply_lora(model, args.lora_layers, args.lora_r, args.lora_alpha)
    if getattr(args, 'grad_checkpoint', False):
        # Moshi's finetune recipe runs with gradient checkpointing; non-reentrant
        # so frozen blocks (no LoRA) still forward correctly.
        model.model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={'use_reentrant': False})
        print('grad_checkpoint ON', flush=True)
    if args.init_ckpt:
        ck = torch.load(args.init_ckpt, map_location='cuda')
        fusion.load_state_dict(ck['fusion'], strict=False)
        for k, v in ck['heads'].items():
            if k in heads:
                heads[k].load_state_dict(v)
        mods = {n: m for n, m in model.named_modules()
                if m.__class__.__name__ == 'LoRALinear'}
        restored = 0
        for n, sd in (ck.get('lora') or {}).items():
            if n in mods:
                try:
                    A, B = sd['A'], sd['B']
                    mA, mB = mods[n].A, mods[n].B
                    if A.shape == mA.shape and B.shape == mB.shape:
                        mA.data.copy_(A.to(mA.device))
                        mB.data.copy_(B.to(mB.device))
                    elif (A.shape[1] == mA.shape[1] and B.shape[0] == mB.shape[0]
                          and A.shape[0] <= mA.shape[0] and B.shape[1] <= mB.shape[1]):
                        # rank EXPANSION: zero-pad the old adapter into the larger rank
                        # so the function is identical at step 0 (x@A^T@B^T unchanged)
                        mA.data.zero_(); mB.data.zero_()
                        mA.data[:A.shape[0]].copy_(A.to(mA.device))
                        mB.data[:, :B.shape[1]].copy_(B.to(mB.device))
                    restored += 1
                except RuntimeError:
                    pass   # incompatible shape: keep the fresh adapter
        print('warm_start', args.init_ckpt, 'from_step', ck.get('step'),
              'lora_restored', restored, 'of', len(ck.get('lora') or {}), flush=True)
    params = list(fusion.parameters()) + [p for h in heads.values() for p in h.parameters()] + lora
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    print('arm', args.arm, 'trainable_M', round(sum(p.numel() for p in params) / 1e6, 2), flush=True)

    train = S21.list_windows(root, 'sampled', 'train') + S21.list_windows(root, 'constructed', 'train')
    mix = json.loads((root / 'mix.json').read_text())
    w_cons = mix['sampling_weight']['constructed']
    n_s = len(S21.list_windows(root, 'sampled', 'train'))
    n_c = len(S21.list_windows(root, 'constructed', 'train'))
    tot = 1.0 + w_cons
    weights = [1.0 / (n_s * tot)] * n_s + [w_cons / (n_c * tot)] * n_c
    ids = [p.stem.rsplit('_w', 1)[0] for p in train]
    yids, bcids = set(), set()
    for cohort in ('sampled', 'constructed'):
        yids |= S21.floor_ids(root, cohort, 'train', 'YIELD')
        bcids |= S21.floor_ids(root, cohort, 'train', 'BACKCHANNEL')
    weights = [w * (args.yield_upweight if sid in yids else 1.0)
               * (args.bc_upweight if sid in bcids else 1.0)
               * (args.minpair_upweight
                  if (sid.startswith('min-') and sid.endswith('-yield')) else 1.0)
               * (getattr(args, 'echo_upweight', 1.0)
                  if sid.startswith('echo-') else 1.0)
               * (getattr(args, 'supersede_upweight', 1.0)
                  if sid.startswith('sup-') else 1.0)
               * (getattr(args, 'stale_upweight', 1.0)
                  if sid.startswith('stale-') else 1.0)
               * (getattr(args, 'cln_upweight', 1.0)
                  if sid.startswith('cln-') else 1.0)
               for w, sid in zip(weights, ids)]
    if args.drop_holdout:
        keep = []
        for i, p2 in enumerate(train):
            with np.load(p2) as z2:
                ho = (int(np.asarray(z2['holdout']).reshape(-1)[0])
                      if 'holdout' in z2.files else 0)
            if not ho:
                keep.append(i)
        dropped = len(train) - len(keep)
        train = [train[i] for i in keep]
        weights = [weights[i] for i in keep]
        z = sum(weights)
        weights = [w / z for w in weights]
        ids = [p2.stem.rsplit('_w', 1)[0] for p2 in train]
        print('holdout windows dropped', dropped, 'train now', len(train), flush=True)
    z = sum(weights)
    weights = [w / z for w in weights]
    vocab = S21.city_vocab(root)
    forb = S21.forbidden_values(tok)
    sents = rehearsal_text()
    # Precompute capitalized-token mask once for --w-cap (cities, names, dates)
    cap_mask = None
    if getattr(args, 'w_cap', 1.0) != 1.0:
        n_v = max(len(tok), max(tok.get_vocab().values()) + 1)
        cm = torch.zeros(n_v + 16, dtype=torch.bool, device='cuda')
        for s_tok, tid in tok.get_vocab().items():
            st = s_tok.lstrip('Ġ▁ ')
            if st and st[0].isupper() and not s_tok.startswith('<|'):
                cm[int(tid)] = True
        cap_mask = cm
        print('cap_mask tokens:', int(cap_mask.sum().item()), flush=True)
    val_c = S21.list_windows(root, 'constructed', 'val')
    val_s = S21.list_windows(root, 'sampled', 'val')
    print('windows', len(train), 'rehearsal', len(sents), flush=True)

    aw = torch.tensor([1.0, args.w_call, args.w_supersede],
                      device='cuda', dtype=torch.bfloat16)
    fw = torch.tensor([1.0, args.w_respond, 1.0, args.w_yield, 1.0],
                      device='cuda', dtype=torch.bfloat16)
    ew = torch.tensor([args.w_blank, 1.0], device='cuda', dtype=torch.bfloat16)
    rng = np.random.default_rng(0)
    model.train()
    t0 = time.time()
    step = 0
    acc = defaultdict(float)

    def save_ckpt(ev=None):
        Path(args.out).mkdir(parents=True, exist_ok=True)
        payload = {'fusion': fusion.state_dict(),
                   'heads': {k: v.state_dict() for k, v in heads.items()},
                   'lora': {n: {'A': m.A.detach().cpu(), 'B': m.B.detach().cpu()}
                            for n, m in model.named_modules()
                            if m.__class__.__name__ == 'LoRALinear'},
                   'arm': args.arm, 'step': step, 'eval': ev}
        torch.save(payload, Path(args.out) / 'ckpt.pt')
        # per-eval snapshot: gates oscillate, so select the checkpoint by the gate
        if ev is not None:
            torch.save(payload, Path(args.out) / f'ckpt_step{step}.pt')

    import atexit
    import signal

    done = {'ok': False}

    def _save_on_exit():
        if not done['ok']:
            print('ATEXIT_SAVE step', step, flush=True)
            save_ckpt(None)

    def _on_signal(signum, frame):
        print('SIGNAL_SAVE', signum, flush=True)
        save_ckpt(None)
        done['ok'] = True
        raise SystemExit(128 + signum)

    atexit.register(_save_on_exit)
    for _sig in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(_sig, _on_signal)
        except Exception:
            pass

    while step < args.steps:
        for mi in range(args.accum):
            idx = rng.choice(len(train), size=args.batch, p=weights)
            batch = S21.build_batch([train[i] for i in idx], tok,
                                    args.use_prefix, args.use_call_text)
            if args.text_objective == 'unified' and getattr(args, 'p_own', 0.0) > 0.0:
                if rng.random() < args.p_own:
                    # Scheduled sampling (own prev_u): generate the chain's own
                    # argmax history under no_grad, then train on it to close the
                    # teacher-forced -> free-run gap.
                    with torch.no_grad():
                        o0 = S21.forward_batch(batch, model, tok, fusion, heads)
                        pred_u = S21.combined_logits(
                            o0[7] + fusion.slot_emb[0], model, fusion).argmax(-1).cpu().numpy()
                    off_p = 0
                    blank_id = int(tok.convert_tokens_to_ids('<|text_blank|>'))
                    for w in batch:
                        nw = w['ticks']
                        pu = pred_u[off_p:off_p + nw]
                        off_p += nw
                        if nw > 1:
                            w['prev_u'] = np.concatenate([[blank_id], pu[:-1]]).astype(np.int64)
                            w['discrete'] = S21.discrete_items(w, tok)
            h, floors, texts, texts2, actions, pauses, names, h_self, h_self2, tu, au = \
                S21.forward_batch(batch, model, tok, fusion, heads)
            loss_floor = F.cross_entropy(heads['floor'](h), floors, weight=fw)
            emit_lab = (texts >= 0).long()
            loss_emit = F.cross_entropy(heads['emit'](h), emit_lab, weight=ew)
            if args.text_objective == 'unified':
                logits0 = S21.combined_logits(h_self + fusion.slot_emb[0], model, fusion)
                per = F.cross_entropy(logits0, tu, reduction='none')
                sil = torch.full_like(tu, int(tok.convert_tokens_to_ids('<|silence|>')))
                wt = torch.where(tu >= fusion.base_vocab,
                                 torch.where(tu == sil, args.w_sil, args.w_pad),
                                 torch.ones_like(per))
                if getattr(args, 'w_digit', 1.0) != 1.0:
                    wt = torch.where((tu >= 15) & (tu <= 24),
                                     torch.full_like(wt, args.w_digit), wt)
                if cap_mask is not None:
                    is_cap = cap_mask[tu.clamp(max=cap_mask.shape[0] - 1)]
                    wt = torch.where(is_cap, torch.full_like(wt, args.w_cap), wt)
                loss_tok = (per * wt).sum() / wt.sum()
                # kind=5 action-JSON loss dropped (was 99% blank, 0.000 exact match)
            elif args.text_objective == 'moshi':
                tpad = torch.where(texts >= 0, texts,
                                   torch.full_like(texts, int(tok.convert_tokens_to_ids(
                                       '<|text_blank|>'))))
                wpad = torch.where(texts >= 0, torch.ones_like(texts, dtype=torch.float32),
                                   torch.full_like(texts, args.w_pad, dtype=torch.float32))
                per = F.cross_entropy(model.lm_head(h_self + fusion.slot_emb[0]), tpad,
                                      reduction='none')
                loss_tok = (per * wpad).sum() / wpad.sum()
                m2s = texts2 >= 0
                if m2s.any():
                    h1 = h_self2[m2s] + fusion.slot_emb[1]
                    loss_tok = loss_tok + F.cross_entropy(model.lm_head(h1), texts2[m2s])
            else:
                m = emit_lab.bool()
                if m.any():
                    sel = m.nonzero(as_tuple=True)[0]
                    if len(sel) > args.token_sample:
                        sel = sel[torch.randperm(len(sel), device=sel.device)[:args.token_sample]]
                    h0 = h_self[sel] + fusion.slot_emb[0]
                    per = F.cross_entropy(model.lm_head(h0), texts[sel], reduction='none')
                    wpos = torch.where(texts2[sel] >= 0,
                                       torch.full_like(per, args.w_call_tok),
                                       torch.ones_like(per))
                    loss_tok = (per * wpos).sum() / wpos.sum()
                    m2 = texts2[sel] >= 0
                    if m2.any():
                        h1 = h_self2[sel][m2] + fusion.slot_emb[1]
                        loss_tok = loss_tok + F.cross_entropy(model.lm_head(h1), texts2[sel][m2])
                else:
                    loss_tok = torch.zeros((), device=h.device)
            loss_act = F.cross_entropy(heads['action'](h), actions, weight=aw)
            cm = actions > 0
            if cm.any():
                loss_name = F.cross_entropy(heads['name'](h[cm]), names[cm])
            else:
                loss_name = torch.zeros((), device=h.device)
            loss = (loss_floor + args.w_emit * loss_emit + args.w_token * loss_tok
                    + args.w_action * loss_act + args.w_name * loss_name)
            if args.reh_every and (step * args.accum + mi) % args.reh_every == 0:
                rid, ratt = rehearsal_batch(tok, sents, rng)
                out = model(input_ids=rid, attention_mask=ratt).logits
                loss_reh = F.cross_entropy(out[:, :-1].reshape(-1, out.shape[-1]).float(),
                                           rid[:, 1:].reshape(-1))
                loss = loss + args.w_reh * loss_reh
                acc['reh'] += float(loss_reh.detach())
            (loss / args.accum).backward()
            acc['floor'] += float(loss_floor.detach())
            acc['emit'] += float(loss_emit.detach())
            acc['tok'] += float(loss_tok.detach())
            acc['act'] += float(loss_act.detach())
            acc['name'] += float(loss_name.detach())
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        if step % args.log_every == 0:
            print(json.dumps({'step': step,
                              'floor': round(acc['floor'] / (args.log_every * args.accum), 3),
                              'emit': round(acc['emit'] / (args.log_every * args.accum), 3),
                              'tok': round(acc['tok'] / (args.log_every * args.accum), 3),
                              'act': round(acc['act'] / (args.log_every * args.accum), 3),
                              'name': round(acc['name'] / (args.log_every * args.accum), 4),
                              'reh': round(acc['reh'] / max(1, args.log_every * args.accum
                                                            // args.reh_every), 3),
                              'min': round((time.time() - t0) / 60 / step, 3)}), flush=True)
            acc.clear()
        if step % args.eval_every == 0 or step == args.steps:
            ev_c = S21.evaluate(model, tok, fusion, heads, val_c, vocab, forb, 200,
                                args.thr, 3, args.emit_thr, args.act_thr)
            ev_s = S21.evaluate(model, tok, fusion, heads, val_s, vocab, forb, 200,
                                args.thr, 3, args.emit_thr, args.act_thr)
            pc = S21.pair_checks(model, tok, fusion, heads, val_c, args.thr, 3)
            sc = S21.supersede_check(model, tok, fusion, heads, val_c)
            print(json.dumps({'step': step, 'eval_constructed': ev_c,
                              'eval_sampled': ev_s, 'pair_gates': pc,
                              'supersede': sc}), flush=True)
            save_ckpt(ev_c)
    done['ok'] = True
    print('TRAIN_DONE', json.dumps({'arm': args.arm, 'steps': step,
                                    'hours': round((time.time() - t0) / 3600, 2)}))


def cmd_eval(args) -> None:
    import torch

    C = S21.book_C()
    model, tok, fusion, heads, d_model = S21.make_model(args.arm, C)
    fusion.no_type_shift = bool(getattr(args, 'no_type_shift', False))
    apply_lora(model, args.lora_layers, args.lora_r, args.lora_alpha)
    ck = torch.load(Path(args.out) / 'ckpt.pt', map_location='cuda')
    fusion.load_state_dict(ck['fusion'], strict=False)
    for k, v in ck['heads'].items():
        heads[k].load_state_dict(v)
    mods = {n: m for n, m in model.named_modules()
            if m.__class__.__name__ == 'LoRALinear'}
    loaded = 0
    for n, sd in (ck.get('lora') or {}).items():
        if n in mods:
            try:
                A, B = sd['A'], sd['B']
                mA, mB = mods[n].A, mods[n].B
                if A.shape == mA.shape and B.shape == mB.shape:
                    mA.data.copy_(A.to(mA.device))
                    mB.data.copy_(B.to(mB.device))
                elif (A.shape[1] == mA.shape[1] and B.shape[0] == mB.shape[0]
                      and A.shape[0] <= mA.shape[0] and B.shape[1] <= mB.shape[1]):
                    mA.data.zero_(); mB.data.zero_()
                    mA.data[:A.shape[0]].copy_(A.to(mA.device))
                    mB.data[:, :B.shape[1]].copy_(B.to(mB.device))
                loaded += 1
            except RuntimeError:
                pass
    print('lora_restored', loaded, 'of', len(ck.get('lora') or {}), flush=True)
    root = Path(args.windows)
    vocab = S21.city_vocab(root)
    forb = S21.forbidden_values(tok)
    for cohort, split in (('constructed', 'test'), ('sampled', 'test')):
        ev = S21.evaluate(model, tok, fusion, heads,
                          S21.list_windows(root, cohort, split), vocab, forb, 400,
                          args.thr, 3, args.emit_thr, args.act_thr,
                          args.use_prefix, args.use_call_text)
        print(cohort, 'test', json.dumps(ev), flush=True)
    pc = S21.pair_checks(model, tok, fusion, heads,
                         S21.list_windows(root, 'constructed', 'test'), args.thr, 3)
    print('pair_gates', 'test', json.dumps(pc), flush=True)
    sc = S21.supersede_check(model, tok, fusion, heads,
                             S21.list_windows(root, 'constructed', 'test'))
    print('supersede', 'test', json.dumps(sc), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=('train', 'eval'))
    ap.add_argument('--windows', default='/workspace/fd_work/duplex_windows')
    ap.add_argument('--arm', default='both')
    ap.add_argument('--steps', type=int, default=1500)
    ap.add_argument('--batch', type=int, default=2)
    ap.add_argument('--accum', type=int, default=2)
    ap.add_argument('--lr', type=float, default=5e-4)
    ap.add_argument('--yield-upweight', type=float, default=5.0)
    ap.add_argument('--bc-upweight', type=float, default=5.0)
    ap.add_argument('--minpair-upweight', type=float, default=1.0,
                    help='extra multiplier on minpair yield windows only')
    ap.add_argument('--echo-upweight', type=float, default=1.0,
                    help='extra multiplier on echo windows (must CONTINUE)')
    ap.add_argument('--supersede-upweight', type=float, default=1.0,
                    help='extra multiplier on supersede windows')
    ap.add_argument('--stale-upweight', type=float, default=1.0,
                    help='extra multiplier on stale/fresh price windows')
    ap.add_argument('--cln-upweight', type=float, default=1.0,
                    help='extra multiplier on clean names/dates/units windows')
    ap.add_argument('--p-own', type=float, default=0.0,
                    help='prob of training unified speech chain on its own prev_u argmax')
    ap.add_argument('--no-type-shift', action='store_true',
                    help='do not add learned type vectors onto pretrained token embeddings')
    ap.add_argument('--w-yield', type=float, default=0.7)
    ap.add_argument('--w-respond', type=float, default=3.0)
    ap.add_argument('--w-blank', type=float, default=1.2)
    ap.add_argument('--w-emit', type=float, default=0.5)
    ap.add_argument('--w-token', type=float, default=1.0)
    ap.add_argument('--w-action', type=float, default=0.5)
    ap.add_argument('--w-name', type=float, default=0.5)
    ap.add_argument('--text-objective', choices=('split', 'moshi', 'unified'),
                    default='split',
                    help='unified: two chains (speech text/pad/silence + action json)')
    ap.add_argument('--w-pad', type=float, default=0.5)
    ap.add_argument('--w-sil', type=float, default=0.3)
    ap.add_argument('--w-call-tok', type=float, default=8.0,
                    help='weight of call ticks in the slot-0 token loss')
    ap.add_argument('--no-prefix', dest='use_prefix', action='store_false',
                    help='ignore the S2.4 session prefix (s22m-era behaviour)')
    ap.add_argument('--no-call-text', dest='use_call_text', action='store_false',
                    help='mask the S2.4 call targets (s22m-era behaviour)')
    ap.add_argument('--drop-holdout', action='store_true',
                    help='drop windows whose call belongs to the held-out tool')
    ap.add_argument('--w-call', type=float, default=8.0)
    ap.add_argument('--w-digit', type=float, default=1.0,
                    help='loss weight for digit tokens (ids 15-24)')
    ap.add_argument('--w-cap', type=float, default=1.0,
                    help='loss weight for capitalized tokens (cities, names, dates)')
    ap.add_argument('--w-supersede', type=float, default=25.0,
                    help='class-2 weight; the SPARSE supersede label')
    ap.add_argument('--grad-checkpoint', action='store_true',
                    help='gradient checkpointing (Moshi recipe); frees VRAM for r128')
    ap.add_argument('--w-reh', type=float, default=0.1)
    ap.add_argument('--reh-every', type=int, default=5)
    ap.add_argument('--lora-layers', type=int, default=12)
    ap.add_argument('--lora-r', type=int, default=16)
    ap.add_argument('--lora-alpha', type=int, default=16)
    ap.add_argument('--token-sample', type=int, default=96)
    ap.add_argument('--log-every', type=int, default=100)
    ap.add_argument('--eval-every', type=int, default=500)
    ap.add_argument('--thr', type=float, default=0.3)
    ap.add_argument('--emit-thr', type=float, default=0.5)
    ap.add_argument('--act-thr', type=float, default=0.5)
    ap.add_argument('--init-ckpt', default=None,
                    help='stage-1 checkpoint to warm-start fusion + heads from')
    ap.add_argument('--out', default='/workspace/fd_work/duplex_thinker/s22_both')
    args = ap.parse_args()
    if args.mode == 'eval':
        cmd_eval(args)
    else:
        cmd_train(args)


if __name__ == '__main__':
    main()
