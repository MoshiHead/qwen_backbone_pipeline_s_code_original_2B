"""Audit the stream_v3 preprocessing gates over corpus windows.

Writes per-split counts, retiming stats, transcript ownership source counts,
reported deferrals/drops, speech/audio target mismatches, and failures.
Internal queue checks are meaningful only together with the separate runtime
parity tests; ``speech_audio_aligned`` is reported separately because an
inserted/retimed frame can still lack regenerated audio/CV2 targets.
This is CPU-only unless the tokenizer is otherwise configured; the pod command
uses ``qwen_env``.  Exit code is nonzero on any build/gate failure.

Example on pod:
    /workspace/chroma_duplex_demo/qwen_env/bin/python -B \
        validate_stream_contract_5090.py \
        --out /workspace/fd_work/duplex_thinker/stream_v3_audit.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from transformers import AutoTokenizer

import duplex_thinker_s21_5090 as S21
import stream_contract_5090 as SC


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--windows', default='/workspace/fd_work/duplex_windows_v2')
    ap.add_argument('--model', default='/workspace/chroma_duplex_demo/models/qwen3.5-4b')
    ap.add_argument('--cohorts', nargs='+', default=['constructed', 'sampled'])
    ap.add_argument('--splits', nargs='+', default=['train', 'val', 'test'])
    ap.add_argument('--max-per-split', type=int, default=0)
    ap.add_argument('--out', default='')
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    tok.add_special_tokens({'additional_special_tokens': S21.SPECIALS})
    root = Path(args.windows)
    t0 = time.time()
    report = {'contract_version': SC.STREAM_CONTRACT_VERSION, 'splits': {}}
    any_fail = False
    for cohort in args.cohorts:
        for split in args.splits:
            paths = S21.list_windows(root, cohort, split)
            if args.max_per_split > 0:
                paths = paths[:args.max_per_split]
            st = {
                'total': len(paths), 'ok': 0, 'failed': 0,
                'original_ticks': 0, 'ticks': 0, 'inserted_ticks': 0,
                'retimed_groups': 0, 'groups': 0,
                'owner_source_sidecar_groups': 0,
                'owner_global_time_groups': 0, 'owner_fallback_groups': 0,
                'collisions': 0, 'deferred': 0, 'dropped': 0,
                'max_shift_ticks': 0, 'dp_failed_windows': 0,
                'deferred_into_silence': 0, 'speech_audio_mismatches': 0,
                'speech_audio_unaligned_windows': 0,
                'max_insert_per_window': 0, 'errors': [],
            }
            for p in paths:
                try:
                    w = S21.build_batch([p], tok, True, False,
                                        stream_contract=SC.STREAM_CONTRACT_VERSION,
                                        final_delay_ticks=4,
                                        asr_tokens_per_tick=4,
                                        retime_final=True)[0]
                    cs = w['contract_stats']
                    if not cs.get('aligned'):
                        raise RuntimeError(f'alignment violations: {cs.get("violations")}')
                    st['ok'] += 1
                    st['original_ticks'] += int(cs['original_ticks'])
                    st['ticks'] += int(cs['ticks'])
                    st['inserted_ticks'] += int(cs['inserted_ticks'])
                    st['retimed_groups'] += int(cs['retimed_groups'])
                    st['groups'] += int(cs['final_transcript_groups'])
                    st['owner_source_sidecar_groups'] += int(cs.get('owner_source_sidecar_groups', 0))
                    st['owner_global_time_groups'] += int(cs.get('owner_global_time_groups', 0))
                    st['owner_fallback_groups'] += int(cs.get('owner_fallback_groups', 0))
                    st['collisions'] += int(cs['collisions'])
                    st['deferred'] += int(cs['deferred'])
                    st['dropped'] += int(cs['dropped'])
                    st['max_shift_ticks'] = max(st['max_shift_ticks'], int(cs.get('max_shift_ticks', 0)))
                    st['dp_failed_windows'] += int(cs.get('dp_failed_windows', 0))
                    st['deferred_into_silence'] += int(cs.get('deferred_into_silence', 0))
                    st['speech_audio_mismatches'] += int(cs.get('speech_audio_mismatches', 0))
                    if not cs.get('speech_audio_aligned', False):
                        st['speech_audio_unaligned_windows'] += 1
                    st['max_insert_per_window'] = max(st['max_insert_per_window'],
                                                      int(cs['inserted_ticks']))
                except Exception as exc:
                    st['failed'] += 1
                    any_fail = True
                    if len(st['errors']) < 10:
                        st['errors'].append({'window': p.name,
                                             'error': str(exc)[:240]})
            key = f'{cohort}/{split}'
            report['splits'][key] = st
            print('AUDIT', key, json.dumps(st), flush=True)
    report['elapsed_sec'] = round(time.time() - t0, 1)
    report['passed'] = (not any_fail)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2))
    print('AUDIT_PASSED', report['passed'], flush=True)
    return 0 if report['passed'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
