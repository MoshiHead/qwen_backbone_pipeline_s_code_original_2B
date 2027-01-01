"""Dependency-free event metrics for thinker evaluation."""
from __future__ import annotations

import numpy as np


def ratio(num, den, digits: int = 3):
    if not den:
        return None
    return round(float(num) / float(den), int(digits))


def empty_match() -> dict:
    return {'tp': 0, 'fp': 0, 'fn': 0, 'duplicates': 0}


def add_match(acc: dict, m: dict) -> None:
    for k in acc:
        acc[k] += int(m[k])


def positive_events(arr) -> list[tuple[int, int]]:
    a = np.asarray(arr).reshape(-1)
    return [(int(t), int(v)) for t, v in enumerate(a.tolist()) if int(v) > 0]


def match_events(gt_events, pred_events, tolerance: int = 3) -> dict:
    """One-to-one closest-tick matching for action/FC-control event streams.

    Classes must agree. Predicted events beyond the one matched to each
    reference event count as false positives; those close to an already matched
    reference event are additionally reported as duplicates.
    """
    gt = sorted((int(t), int(c)) for t, c in gt_events)
    pr = sorted((int(t), int(c)) for t, c in pred_events)
    used = set()
    tp = 0
    fn = 0
    for gt_t, gt_c in gt:
        cands = []
        for pi, (pr_t, pr_c) in enumerate(pr):
            if pi in used or pr_c != gt_c:
                continue
            dist = abs(pr_t - gt_t)
            if dist <= int(tolerance):
                cands.append((dist, pi))
        if cands:
            _, best = min(cands)
            used.add(best)
            tp += 1
        else:
            fn += 1
    fp = len(pr) - tp
    duplicates = 0
    for pi, (pr_t, pr_c) in enumerate(pr):
        if pi in used:
            continue
        if any(abs(pr_t - gt_t) <= int(tolerance) and pr_c == gt_c for gt_t, gt_c in gt):
            duplicates += 1
    return {'tp': tp, 'fp': fp, 'fn': fn, 'duplicates': duplicates}
