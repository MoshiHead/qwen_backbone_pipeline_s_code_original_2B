"""Extract FULL 2560-d `h_self` traces from `s37` or a chosen thinker checkpoint.

Defaults to stream contract v1: final-only transcript packing, one speech slot
per tick, and a new output root so legacy traces remain untouched.

    python talker_cv2_trace_full_5090.py --splits train val test
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, '/workspace/fd_work/code')

import stream_contract_5090 as SC  # noqa: E402
import duplex_thinker_s21_5090 as S21  # noqa: E402
import duplex_thinker_s22_5090 as S22  # noqa: E402
import talker_contract as TC  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='/workspace/fd_work/duplex_thinker/s33_polish/ckpt.pt')
    ap.add_argument('--model', default='/workspace/chroma_duplex_demo/models/qwen3.5-4b',
                    help='backbone matching the checkpoint')
    ap.add_argument('--windows', default='/workspace/fd_work/duplex_windows_v2')
    ap.add_argument('--cv2-toks', default='/workspace/fd_work/talker_v2/cv2_toks')
    ap.add_argument('--out', default='',
                    help='output root; default traces_full_s34 (legacy); non-legacy extraction is gated on aligned CV2 regeneration')
    ap.add_argument('--stream-contract', choices=('legacy', SC.STREAM_CONTRACT_VERSION), default='legacy',
                    help='legacy reproduces existing traces; current contract requires regenerated aligned CV2 tokens (not built in this phase)')
    ap.add_argument('--final-delay-ticks', type=int, default=4)
    ap.add_argument('--asr-tokens-per-tick', type=int, default=4)
    ap.add_argument('--retime-final', action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument('--splits', nargs='+', default=['train', 'val', 'test'])
    ap.add_argument('--lora-layers', type=int, default=24)
    ap.add_argument('--lora-r', type=int, default=128)
    ap.add_argument('--lora-alpha', type=int, default=128)
    ap.add_argument('--max-per-split', type=int, default=0)
    ap.add_argument('--shard-index', type=int, default=0)
    ap.add_argument('--shard-count', type=int, default=1)
    args = ap.parse_args()
    if args.shard_count < 1 or not (0 <= args.shard_index < args.shard_count):
        ap.error('require 0 <= shard-index < shard-count')

    if args.stream_contract != 'legacy':
        raise SystemExit(
            f'{args.stream_contract} trace extraction is gated: inserted silent ticks require newly '
            'encoded CV2 token targets on the expanded timeline. Refusing to pair retimed '
            'thinker labels with old unshifted cv2_toks.')
    if not args.out:
        args.out = ('/workspace/fd_work/talker_v2/traces_full_s34'
                    if args.stream_contract == 'legacy'
                    else f'/workspace/fd_work/talker_v2/traces_{args.stream_contract}')
    out_root = Path(args.out)
    assert args.stream_contract == 'legacy' or out_root.name != 'traces_full_s34', (
        'refusing to overwrite legacy traces_full_s34 with retimed outputs')
    out_root.mkdir(parents=True, exist_ok=True)
    cv_root = Path(args.cv2_toks)
    win_root = Path(args.windows)

    C = S21.book_C()
    model, tok, fusion, heads, d_model = S21.make_model('both', C, model_path=args.model)
    fusion.no_type_shift = True
    S22.apply_lora(model, args.lora_layers, args.lora_r, args.lora_alpha)
    ck = torch.load(args.ckpt, map_location='cuda')
    fusion.load_state_dict(ck['fusion'], strict=False)
    for k, v in ck['heads'].items():
        if k in heads:
            heads[k].load_state_dict(v)
    mods = {n: m for n, m in model.named_modules() if m.__class__.__name__ == 'LoRALinear'}
    for n, sd in (ck.get('lora') or {}).items():
        if n in mods and mods[n].A.shape == sd['A'].shape and mods[n].B.shape == sd['B'].shape:
            mods[n].A.data.copy_(sd['A'].cuda())
            mods[n].B.data.copy_(sd['B'].cuda())
    model.eval()
    print(f'Loaded {args.ckpt} (step={ck.get("step")}, d_model={d_model})', flush=True)

    meta = {'ckpt': args.ckpt, 'd_model': d_model,
            'stream_contract': args.stream_contract,
            'final_delay_ticks': args.final_delay_ticks,
            'asr_tokens_per_tick': args.asr_tokens_per_tick,
            'out': str(out_root), 'splits': {}}
    t0 = time.time()
    for split in args.splits:
        dst = out_root / split
        dst.mkdir(parents=True, exist_ok=True)
        # Index all window npz files by stem across constructed & sampled
        wmap = {}
        for coh in ('constructed', 'sampled'):
            for p in S21.list_windows(win_root, coh, split):
                wmap[p.stem] = p
        # Only extract windows that already have cv2_toks!
        wanted = sorted(p.stem for p in (cv_root / split).glob('*.npz') if p.stem in wmap)
        if args.max_per_split > 0:
            wanted = wanted[:args.max_per_split]
        if args.shard_count > 1:
            wanted = wanted[args.shard_index::args.shard_count]
        todo = [s for s in wanted if not (dst / f'{s}.npz').exists()]
        print(f'[{split}] wanted={len(wanted)} todo={len(todo)}', flush=True)
        done = len(wanted) - len(todo)
        skipped = 0
        st0 = time.time()
        with torch.no_grad():
            for stem in todo:
                p = wmap[stem]
                try:
                    z = np.load(p)
                    w = S21.build_batch(
                        [p], tok, stream_contract=args.stream_contract,
                        final_delay_ticks=args.final_delay_ticks,
                        asr_tokens_per_tick=args.asr_tokens_per_tick,
                        retime_final=args.retime_final)[0]
                    out = S21.forward_batch([w], model, tok, fusion, heads)
                    h_self = out[7].to(torch.float16).cpu().numpy()   # [T, 2560] FULL!
                    T = int(w['ticks'])
                    tok_id_f = z['tok_id'].reshape(-1).astype(np.int32)
                    act_f = z['agent_active'].reshape(-1).astype(np.uint8)
                    labels = TC.derive_timing_labels(tok_id_f, act_f)
                    logits = S21.combined_logits(out[7] + fusion.slot_emb[0], model, fusion)
                    pred_tok = logits.argmax(-1).cpu().numpy().astype(np.int32)
                    np.savez(
                        dst / f'{stem}.npz',
                        id=str(w['id']),
                        ticks=np.int32(T),
                        h_full=h_self,                                # [T, 2560] fp16
                        tok_id_tick=w['text'].astype(np.int32),       # [T]
                        pred_tok_tick=pred_tok,                       # [T]
                        tok_state_tick=w.get('state_target', w['state']).astype(np.uint8),   # [T]
                        user_codes=w['u_codes'].astype(np.int16),     # [T, 2, 8]
                        stay_advance=labels['stay_advance'],          # [2*T]
                        speech_silence=labels['speech_silence'],      # [2*T]
                        eos=labels['eos'],                            # [2*T]
                        contract_version=np.asarray(
                            SC.STREAM_CONTRACT_VERSION
                            if args.stream_contract == SC.STREAM_CONTRACT_VERSION else 'legacy'),
                        final_delay_ticks=np.int32(args.final_delay_ticks),
                        asr_tokens_per_tick=np.int32(args.asr_tokens_per_tick),
                    )
                    done += 1
                    if (done % 500) == 0:
                        rate = (done - (len(wanted) - len(todo))) / max(1e-3, time.time() - st0)
                        print(f'  [{split}] {done}/{len(wanted)} ({rate:.1f} win/s, skip={skipped})', flush=True)
                except Exception as exc:
                    skipped += 1
                    if skipped <= 5:
                        print(f'  SKIP {stem}: {exc!r}', flush=True)
        meta['splits'][split] = {'done': done, 'skipped': skipped, 'sec': round(time.time() - st0, 1)}
        print(f'FULL_TRACE_SPLIT {split} done={done} skipped={skipped} sec={time.time()-st0:.1f}', flush=True)

    (out_root / 'meta.json').write_text(json.dumps(meta, indent=2))
    print(f'FULL_TRACE_DONE total_sec={time.time()-t0:.1f}', flush=True)


if __name__ == '__main__':
    main()
