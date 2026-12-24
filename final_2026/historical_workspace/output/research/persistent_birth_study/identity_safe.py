"""Exact rectangular identity assignment, avoiding large-array binary-add elision.

The official padded objective is total GT + total predictions - 2*IDTP.
Maximizing potential matches in the rectangular GT-ID x tracker-ID matrix is
therefore equivalent, with zero-weight pairs equivalent to dummy assignments.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment


def evaluate(data, threshold=.5):
    ng, nt = data["num_gt_ids"], data["num_tracker_ids"]
    total_gt, total_pred = int(data["num_gt_dets"]), int(data["num_tracker_dets"])
    potential = np.zeros((ng, nt), dtype=np.int64)
    for gi, ti, sim in zip(data["gt_ids"], data["tracker_ids"], data["similarity_scores"], strict=True):
        rr, cc = np.nonzero(sim >= threshold)
        np.add.at(potential, (gi[rr], ti[cc]), 1)
    if potential.size:
        rr, cc = linear_sum_assignment(potential, maximize=True)
        tp = int(potential[rr, cc].sum())
    else:
        tp = 0
    assert 0 <= tp <= min(total_gt, total_pred)
    result = dict(IDTP=tp, IDFN=total_gt-tp, IDFP=total_pred-tp,
                  IDF1=2*tp/max(1, total_gt+total_pred), IDR=tp/max(1, total_gt), IDP=tp/max(1, total_pred))
    assert 0 <= result["IDF1"] <= 1
    return result
