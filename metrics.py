"""Fast exact competition NDCG@10 evaluation (linear gain = target in {0, 1, 3},
tie-breaking by lexicographically smaller item_id).
"""
import numpy as np
from numba import njit


@njit(cache=True)
def _ndcg10_sorted_groups(
    targets: np.ndarray,
    scores: np.ndarray,
    group_starts: np.ndarray,
    group_ends: np.ndarray,
) -> float:
    """Assumes rows within each group [start:end] are ALREADY sorted by item_id ASC."""
    discounts = 1.0 / np.log2(np.arange(1, 11, dtype=np.float64) + 1.0)
    total_ndcg = 0.0
    n_pos_groups = 0

    for g in range(len(group_starts)):
        s = group_starts[g]
        e = group_ends[g]
        n = e - s
        if n == 0:
            continue

        c3 = 0
        c1 = 0
        for idx in range(s, e):
            t = targets[idx]
            if t == 3:
                c3 += 1
            elif t == 1:
                c1 += 1
        if c3 == 0 and c1 == 0:
            continue

        k = 10 if n >= 10 else n
        idcg = 0.0
        pos = 0
        use3 = c3 if c3 <= k else k
        for _ in range(use3):
            idcg += 3.0 * discounts[pos]
            pos += 1
        rem = k - pos
        use1 = c1 if c1 <= rem else rem
        for _ in range(use1):
            idcg += 1.0 * discounts[pos]
            pos += 1

        top_scores = np.empty(k, dtype=np.float64)
        top_targets = np.empty(k, dtype=np.int32)
        filled = 0

        for idx in range(s, e):
            sc = scores[idx]
            tg = targets[idx]
            if filled < k:
                j = filled
                while j > 0 and sc > top_scores[j - 1]:
                    top_scores[j] = top_scores[j - 1]
                    top_targets[j] = top_targets[j - 1]
                    j -= 1
                top_scores[j] = sc
                top_targets[j] = tg
                filled += 1
            elif sc > top_scores[k - 1]:
                j = k - 1
                while j > 0 and sc > top_scores[j - 1]:
                    top_scores[j] = top_scores[j - 1]
                    top_targets[j] = top_targets[j - 1]
                    j -= 1
                top_scores[j] = sc
                top_targets[j] = tg

        dcg = 0.0
        for p in range(k):
            t = top_targets[p]
            if t > 0:
                dcg += t * discounts[p]

        total_ndcg += dcg / idcg
        n_pos_groups += 1

    if n_pos_groups == 0:
        return 0.0
    return total_ndcg / n_pos_groups


class FastNDCG10Evaluator:
    """Pre-indexes (search_id, item_id, target) for fast exact NDCG@10 evaluation."""

    def __init__(self, search_ids: np.ndarray, item_ids: np.ndarray, targets: np.ndarray):
        order = np.lexsort((item_ids, search_ids))
        self.order = order
        self.targets = np.ascontiguousarray(targets[order], dtype=np.int32)
        sorted_sids = search_ids[order]
        change = np.empty(len(sorted_sids), dtype=np.bool_)
        change[0] = True
        change[1:] = sorted_sids[1:] != sorted_sids[:-1]
        starts = np.flatnonzero(change).astype(np.int64)
        ends = np.empty_like(starts)
        ends[:-1] = starts[1:]
        ends[-1] = len(sorted_sids)
        self.group_starts = starts
        self.group_ends = ends

    def evaluate(self, scores: np.ndarray) -> float:
        ordered_scores = np.ascontiguousarray(scores[self.order], dtype=np.float64)
        return float(_ndcg10_sorted_groups(self.targets, ordered_scores, self.group_starts, self.group_ends))
