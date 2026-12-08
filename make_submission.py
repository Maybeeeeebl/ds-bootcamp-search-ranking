"""Strictly Out-of-Fold Verified Within-Search Z-Score Ensemble (6 Diverse Families = 30 Models)
& Submission Generator + Packer.
"""
import gc
import subprocess
import sys
import time

import numpy as np
import polars as pl
from numba import njit

from config import DATA_DIR, OOF_DIR, SUB_DIR, TEST_DIR, WORK_DIR
from metrics import _ndcg10_sorted_groups


def get_boundaries_int(ids: np.ndarray):
    change = np.empty(len(ids), dtype=np.bool_)
    change[0] = True
    change[1:] = ids[1:] != ids[:-1]
    starts = np.flatnonzero(change).astype(np.int64)
    ends = np.empty_like(starts)
    ends[:-1] = starts[1:]
    ends[-1] = len(ids)
    return starts, ends


@njit(cache=True)
def ws_zscore(x: np.ndarray, starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
    out = np.empty(len(x), dtype=np.float32)
    for g in range(len(starts)):
        s, e = starts[g], ends[g]
        n = e - s
        if n <= 1:
            for i in range(s, e):
                out[i] = 0.0
            continue
        m = 0.0
        for i in range(s, e):
            m += x[i]
        m /= n
        v = 0.0
        for i in range(s, e):
            d = x[i] - m
            v += d * d
        sd = np.sqrt(v / n) + 1e-8
        for i in range(s, e):
            out[i] = (x[i] - m) / sd
    return out


def optimize_weights(M: np.ndarray, y: np.ndarray, starts: np.ndarray, ends: np.ndarray, reg: float = 0.002) -> np.ndarray:
    k = M.shape[1]
    w = np.ones(k, dtype=np.float32) / k
    unif = w.copy()

    def obj(wt):
        return float(_ndcg10_sorted_groups(y, (M @ wt).astype(np.float64), starts, ends)) - reg * float(np.sum((wt - unif) ** 2))

    best = obj(w)
    for step in [0.10, 0.05, 0.02, 0.01, 0.005]:
        improved = True
        while improved:
            improved = False
            for j in range(k):
                for delta in (step, -step):
                    wt = w.copy()
                    wt[j] = max(0.0, wt[j] + delta)
                    s = float(wt.sum())
                    if s <= 0:
                        continue
                    wt /= s
                    val = obj(wt)
                    if val > best + 1e-6:
                        best = val
                        w = wt
                        improved = True
    return w


def main():
    t0 = time.time()
    tr_meta = pl.read_parquet(WORK_DIR / "train_online_tab.parquet", columns=["search_id", "item_id", "day", "target"]).sort(["search_id", "item_id"])
    folds = np.load(WORK_DIR / "folds_5f.npy")
    pos_mask = tr_meta.select((pl.col("target").max().over("search_id") > 0).alias("m"))["m"].to_numpy()
    tr_pos = tr_meta.filter(pl.Series(pos_mask))
    f_pos = folds[pos_mask]
    sid_codes = tr_pos["search_id"].cast(pl.Categorical).to_physical().to_numpy()
    y_pos = tr_pos["target"].to_numpy().astype(np.int32)
    d_pos = tr_pos["day"].to_numpy().astype(np.int32)
    del tr_meta, tr_pos
    gc.collect()

    starts_all, ends_all = get_boundaries_int(sid_codes)
    g_days = d_pos[starts_all]
    g_folds = f_pos[starts_all]
    s_d3, e_d3 = starts_all[g_days == 3], ends_all[g_days == 3]
    s_d4, e_d4 = starts_all[g_days == 4], ends_all[g_days == 4]

    def report(name, p):
        p64 = p.astype(np.float64)
        a = _ndcg10_sorted_groups(y_pos, p64, starts_all, ends_all)
        d3 = _ndcg10_sorted_groups(y_pos, p64, s_d3, e_d3)
        d4 = _ndcg10_sorted_groups(y_pos, p64, s_d4, e_d4)
        print(f"  [{name:26s}] ALL={a:.6f} | D3={d3:.6f} | D4={d4:.6f}")

    # Tune multiclass contact multiplier c on OOF
    mc_p = np.load(OOF_DIR / "cb_multiclass_d7_probs.npy", mmap_mode="r")[pos_mask]
    best_c, best_sc = 2.5, -1.0
    for c in [1.5, 2.0, 2.5, 3.0, 3.5]:
        s = np.log(np.clip(mc_p[:, 1] + c * mc_p[:, 2], 1e-8, None)).astype(np.float64)
        sc = float(_ndcg10_sorted_groups(y_pos, s, starts_all, ends_all))
        if sc > best_sc:
            best_sc, best_c = sc, c
    print(f"Tuned cb_multiclass c={best_c:.1f} (OOF ALL={best_sc:.6f})")

    names = ["cb_bin_d7", "cb_multiclass_d7", "cb_qsoftmax_d7", "xgb_bin_d6", "xgb_rank_ndcg_d6", "lgb_xendcg_l63"]
    names = [n for n in names if (OOF_DIR / f"{n}.npy").exists() and (TEST_DIR / f"{n}.npy").exists()]

    oofs = []
    print(f"\n=== Individual 5-Fold Strictly Online Models ({len(names)} families) ===")
    for name in names:
        if name == "cb_multiclass_d7":
            o = np.log(np.clip(mc_p[:, 1] + best_c * mc_p[:, 2], 1e-8, None)).astype(np.float32)
        else:
            o = np.load(OOF_DIR / f"{name}.npy", mmap_mode="r")[pos_mask].astype(np.float32)
        report(name, o)
        oofs.append(ws_zscore(o, starts_all, ends_all))
    del mc_p
    M_oof = np.column_stack(oofs).astype(np.float32)
    del oofs
    gc.collect()

    # Strictly 5-fold OOF weight optimization (zero blend overfitting!)
    oof_blend_all = np.zeros(len(y_pos), dtype=np.float64)
    oof_blend_d34 = np.zeros(len(y_pos), dtype=np.float64)
    w_all_list, w_d34_list = [], []
    for f in range(5):
        tr_g = (g_folds != f)
        va_m = (f_pos == f)
        wf_all = optimize_weights(M_oof, y_pos, starts_all[tr_g], ends_all[tr_g], reg=0.003)
        w_all_list.append(wf_all)
        oof_blend_all[va_m] = M_oof[va_m] @ wf_all

        tr_g34 = (g_folds != f) & (g_days >= 3)
        wf_d34 = optimize_weights(M_oof, y_pos, starts_all[tr_g34], ends_all[tr_g34], reg=0.004)
        w_d34_list.append(wf_d34)
        oof_blend_d34[va_m] = M_oof[va_m] @ wf_d34

    w_all = np.mean(w_all_list, axis=0)
    w_d34 = np.mean(w_d34_list, axis=0)
    w_final = 0.5 * w_all + 0.5 * w_d34
    w_final /= w_final.sum()

    print("\n=== Strictly OOF-Verified 6-Family Online Ensemble (30 Models) ===")
    report("Equal-weight Blend", M_oof.mean(axis=1))
    report("OOF Opt ALL", oof_blend_all)
    report("OOF Opt D34-Regime", oof_blend_d34)
    report("FINAL BALANCED (50/50)", 0.5 * oof_blend_all + 0.5 * oof_blend_d34)
    print("  Final Blend Weights:", dict(zip(names, np.round(w_final, 3))))

    del M_oof, y_pos, d_pos, f_pos, sid_codes, pos_mask, starts_all, ends_all, s_d3, e_d3, s_d4, e_d4
    gc.collect()

    # Build Test predictions
    te_meta = pl.read_parquet(WORK_DIR / "test_online_tab.parquet", columns=["search_id", "item_id"]).sort(["search_id", "item_id"])
    te_sid_codes = te_meta["search_id"].cast(pl.Categorical).to_physical().to_numpy()
    te_starts, te_ends = get_boundaries_int(te_sid_codes)
    del te_sid_codes

    final_te = np.zeros(len(te_meta), dtype=np.float64)
    for w_i, name in zip(w_final, names):
        if w_i <= 0:
            continue
        if name == "cb_multiclass_d7":
            tp = np.load(TEST_DIR / "cb_multiclass_d7_probs.npy")
            t = np.log(np.clip(tp[:, 1] + best_c * tp[:, 2], 1e-8, None)).astype(np.float32)
            del tp
        else:
            t = np.load(TEST_DIR / f"{name}.npy").astype(np.float32)
        final_te += float(w_i) * ws_zscore(t, te_starts, te_ends).astype(np.float64)
        del t
    gc.collect()

    assert np.isfinite(final_te).all(), "Non-finite scores detected!"
    pred_pl = te_meta.with_columns(pl.Series("score", final_te))
    del te_meta, final_te
    gc.collect()

    sample_pl = pl.read_csv(
        DATA_DIR / "sample_submission.csv",
        columns=["search_id", "item_id"],
        schema_overrides={"search_id": pl.String, "item_id": pl.String},
    )
    aligned = sample_pl.join(pred_pl, on=["search_id", "item_id"], how="left", maintain_order="left")
    assert len(aligned) == len(sample_pl), "Row count mismatch!"
    assert aligned["score"].null_count() == 0, "Missing predictions!"

    csv_path = SUB_DIR / "submission.csv"
    aligned.write_csv(csv_path, float_precision=7)
    print(f"\nSaved {csv_path} ({len(aligned):,} rows) in {time.time() - t0:.1f}s")

    pack_script = DATA_DIR / "pack_submission.py"
    txt_path = SUB_DIR / "submission-top10.txt"
    if pack_script.exists():
        if txt_path.exists():
            txt_path.unlink()
        subprocess.run(
            [sys.executable, str(pack_script), str(csv_path), "--candidates", str(DATA_DIR / "test.csv.gz"), "--output", str(txt_path)],
            check=True,
        )
        print(f"Packed submission saved to {txt_path}")


if __name__ == "__main__":
    main()
