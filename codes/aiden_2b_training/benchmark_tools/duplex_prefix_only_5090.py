"""Write `prefix_ids` into the rebuilt windows (prefix ONLY, no call tokens).

Why: the S2 checkpoint was trained with the persona + tool-schema prefix laid at
tick 0, and the rebuild dropped it. The floor/action heads are audio-driven and
survived, but the public text lane lost its only conversation context - the 2.2
evaluation measured a token loss that never moved (7.73 -> 7.71 over 2k steps) and
function-word collapse. This pass restores exactly the input the checkpoint expects.

Deliberately does NOT re-add the `name{json}` call tokens: the emitted-call
experiment was retired (call-token loss 11.4 vs chance 12.4, exact window 0.006);
the action head owns calls.

Deterministic per (path.stem): rerunning reproduces the same bytes.

    python duplex_prefix_only_5090.py --workers 6
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path('/workspace/fd_work/duplex_windows')
STAGE2 = Path(os.environ.get('AIDEN_PROMPT_JSONL', '/workspace/chroma_duplex_demo/stage2/examples/train.jsonl'))


def load_prompt():
    rows = [json.loads(l) for l in STAGE2.read_text().splitlines() if l.strip()]
    r = next(x for x in rows if (x.get('target') or {}).get('tool_calls'))
    return r['system'], r['tools']


def render_prefix(tok, personality: str, subset: list[dict]) -> np.ndarray:
    text = tok.apply_chat_template(
        [{'role': 'system', 'content': personality},
         {'role': 'user', 'content': 'x'}],
        tools=subset, tokenize=False, add_generation_prompt=False)
    cut = text.rfind('<|im_start|>user')
    if cut > 0:
        text = text[:cut]
    ids = tok(text, add_special_tokens=False)['input_ids']
    return np.asarray(ids, np.int32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=str(ROOT))
    ap.add_argument('--worker', type=int, default=0)
    ap.add_argument('--workers', type=int, default=1)
    args = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(
        os.environ.get('AIDEN_ROOT', '/workspace/chroma_duplex_demo') + '/models/qwen3.5-4b')
    personality, all_tools = load_prompt()
    root = Path(args.root)
    paths = []
    for cohort in ('sampled', 'constructed'):
        for split in ('train', 'val', 'test'):
            d = root / cohort / split
            if d.exists():
                paths += [p for p in sorted(d.glob('*.npz'))
                          if not p.name.startswith('residual_basis')]
    paths = [p for i, p in enumerate(paths) if i % args.workers == args.worker]
    print(f'WORKER {args.worker}/{args.workers} windows {len(paths)}', flush=True)
    lenses = []
    for n, p in enumerate(paths, 1):
        z = dict(np.load(p))
        ev = json.loads(p.with_suffix('.events.json').read_text())
        calls = ev.get('tools') or []
        called = {c.get('name') for c in calls if c.get('name')}
        rng = random.Random(p.stem)
        rest = [t for t in all_tools
                if (t.get('function') or {}).get('name') not in called]
        k = rng.randint(0, len(rest))
        subset = [t for t in all_tools
                  if (t.get('function') or {}).get('name') in called]
        subset += rng.sample(rest, k) if rest else []
        rng.shuffle(subset)
        z['prefix_ids'] = render_prefix(tok, personality, subset)
        np.savez_compressed(p, **z)
        lenses.append(len(z['prefix_ids']))
        if n % 500 == 0:
            print('  patched', n, flush=True)
    print('PREFIX_DONE', args.worker, 'windows', len(paths),
          'len_min', min(lenses), 'len_mean', round(sum(lenses) / max(1, len(lenses))),
          'len_max', max(lenses), flush=True)


if __name__ == '__main__':
    main()
