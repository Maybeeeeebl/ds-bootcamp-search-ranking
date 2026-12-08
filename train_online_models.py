"""5-Fold Stratified-by-Day GroupKFold Training of 6 Diverse Online-Servable Model Families (30 models):
  1. cb_bin_d7       : CatBoost GPU Oblivious depth=7 weighted Logloss (all 3.24M rows, w3=1.3, w4=2.0)
  2. cb_multiclass_d7: CatBoost GPU Oblivious depth=7 3-class MultiClass (P(1) + c * P(3))
  3. cb_qsoftmax_d7  : CatBoost GPU Oblivious depth=7 listwise QuerySoftMax (positive searches)
  4. xgb_bin_d6      : XGBoost CUDA Depthwise depth=6 weighted binary:logistic (all 3.24M rows)
  5. xgb_rank_ndcg_d6: XGBoost CUDA Linear-Gain rank:ndcg (ndcg_exp_gain=False, positive searches)
  6. lgb_xendcg_l63  : LightGBM Leaf-wise listwise rank_xendcg (linear gain [0,1,2,3], positive searches)
"""
import gc
import os
import time

import catboost as cb
import lightgbm as lgb
import numpy as np
import polars as pl
import xgboost as xgb

from config import OOF_DIR, TEST_DIR, WORK_DIR
from dataset_builder import load_online_dataset
from metrics import FastNDCG10Evaluator

CB_TASK_TYPE = os.environ.get("CB_TASK_TYPE", "GPU")
XGB_DEVICE = os.environ.get("XGB_DEVICE", "cuda")


def logit(p):
    p = np.clip(p, 1e-7, 1.0 - 1e-7)
    return np.log(p / (1.0 - p)).astype(np.float32)


def get_groups(search_ids: np.ndarray) -> np.ndarray:
    change = np.empty(len(search_ids), dtype=np.bool_)
    change[0] = True
    change[1:] = search_ids[1:] != search_ids[:-1]
    starts = np.flatnonzero(change)
    ends = np.empty_like(starts)
    ends[:-1] = starts[1:]
    ends[-1] = len(search_ids)
    return (ends - starts).astype(np.int32)


def group_weights(qids: np.ndarray, row_w: np.ndarray) -> np.ndarray:
    change = np.empty(len(qids), dtype=np.bool_)
    change[0] = True
    change[1:] = qids[1:] != qids[:-1]
    return row_w[np.flatnonzero(change)].astype(np.float32)


def report_oof(name: str, preds: np.ndarray, days: np.ndarray, ev_all, ev_d3, ev_d4):
    print(f"==> [{name:20s}] 5-Fold OOF ALL={ev_all.evaluate(preds):.6f} | Day3={ev_d3.evaluate(preds[days==3]):.6f} | Day4={ev_d4.evaluate(preds[days==4]):.6f}")


def main():
    t_start = time.time()
    train_df, test_df, feat_cols = load_online_dataset()
    folds = np.load(WORK_DIR / "folds_5f.npy")
    cat_f = ["cat_id"] if "cat_id" in feat_cols else []

    X_all = train_df.select(feat_cols).to_numpy().astype(np.float32)
    X_test = test_df.select(feat_cols).to_numpy().astype(np.float32)

    y_raw = train_df["target"].to_numpy().astype(np.int32)
    days = train_df["day"].to_numpy().astype(np.int32)
    sids = train_df["search_id"].to_numpy().astype(str)
    iids = train_df["item_id"].to_numpy().astype(str)
    te_sids = test_df["search_id"].to_numpy().astype(str)

    ev_all = FastNDCG10Evaluator(sids, iids, y_raw)
    ev_d3 = FastNDCG10Evaluator(sids[days == 3], iids[days == 3], y_raw[days == 3])
    ev_d4 = FastNDCG10Evaluator(sids[days == 4], iids[days == 4], y_raw[days == 4])

    pos_sids = set(
        train_df.group_by("search_id").agg(pl.col("target").max().alias("m")).filter(pl.col("m") > 0)["search_id"].to_list()
    )
    is_pos = np.array([s in pos_sids for s in sids], dtype=np.bool_)
    _, qid_all = np.unique(sids, return_inverse=True)
    _, qid_test = np.unique(te_sids, return_inverse=True)

    del train_df, test_df
    gc.collect()

    y_bin = (y_raw > 0).astype(np.float32)
    y_mc = np.where(y_raw == 3, 2, y_raw).astype(np.int32)
    y_flt = y_raw.astype(np.float32)

    # Regime-aware day weights (Days 3-4 match Test pCTR distribution)
    day_w = np.ones(len(days), dtype=np.float32)
    day_w[days == 3] = 1.3
    day_w[days == 4] = 2.0
    w_bin = np.where(y_raw == 3, 3.0, 1.0).astype(np.float32) * day_w
    w_bin_va = np.where(y_raw == 3, 3.0, 1.0).astype(np.float32)

    # 1. CatBoost GPU — Weighted Logloss (Oblivious depth=7)
    if not (OOF_DIR / "cb_bin_d7.npy").exists():
        print("\n--- [1/6] Training cb_bin_d7 (5 folds) ---")
        oof = np.zeros(len(y_raw), dtype=np.float32)
        pred_te = np.zeros(len(X_test), dtype=np.float32)
        pool_te = cb.Pool(X_test)
        for f in range(5):
            t0 = time.time()
            tr_m, va_m = (folds != f), (folds == f)
            p_tr = cb.Pool(X_all[tr_m], label=y_bin[tr_m], weight=w_bin[tr_m])
            p_va = cb.Pool(X_all[va_m], label=y_bin[va_m], weight=w_bin_va[va_m])
            m = cb.CatBoostClassifier(
                iterations=2400, learning_rate=0.055, depth=7, l2_leaf_reg=15.0,
                loss_function="Logloss", eval_metric="Logloss", task_type=CB_TASK_TYPE,
                random_seed=42 + f * 17, early_stopping_rounds=100, verbose=False,
            )
            m.fit(p_tr, eval_set=p_va, use_best_model=True)
            oof[va_m] = m.predict(p_va, prediction_type="RawFormulaVal").astype(np.float32)
            pred_te += m.predict(pool_te, prediction_type="RawFormulaVal").astype(np.float32) / 5.0
            print(f"  fold {f}: iter={m.get_best_iteration():4d}, time={time.time()-t0:.1f}s")
            del p_tr, p_va, m; gc.collect()
        del pool_te; gc.collect()
        np.save(OOF_DIR / "cb_bin_d7.npy", oof)
        np.save(TEST_DIR / "cb_bin_d7.npy", pred_te)
        report_oof("cb_bin_d7", oof, days, ev_all, ev_d3, ev_d4)

    # 2. CatBoost GPU — 3-Class MultiClass (Bayes-optimal P(1) + c * P(3))
    if not (OOF_DIR / "cb_multiclass_d7_probs.npy").exists():
        print("\n--- [2/6] Training cb_multiclass_d7 (5 folds) ---")
        oof_p = np.zeros((len(y_raw), 3), dtype=np.float32)
        te_p = np.zeros((len(X_test), 3), dtype=np.float32)
        pool_te = cb.Pool(X_test)
        for f in range(5):
            t0 = time.time()
            tr_m, va_m = (folds != f), (folds == f)
            p_tr = cb.Pool(X_all[tr_m], label=y_mc[tr_m], weight=day_w[tr_m])
            p_va = cb.Pool(X_all[va_m], label=y_mc[va_m])
            m = cb.CatBoostClassifier(
                iterations=2200, learning_rate=0.06, depth=7, l2_leaf_reg=15.0,
                loss_function="MultiClass", eval_metric="MultiClass", task_type=CB_TASK_TYPE,
                random_seed=142 + f * 17, early_stopping_rounds=100, verbose=False,
            )
            m.fit(p_tr, eval_set=p_va, use_best_model=True)
            oof_p[va_m] = m.predict_proba(p_va).astype(np.float32)
            te_p += m.predict_proba(pool_te).astype(np.float32) / 5.0
            print(f"  fold {f}: iter={m.get_best_iteration():4d}, time={time.time()-t0:.1f}s")
            del p_tr, p_va, m; gc.collect()
        del pool_te; gc.collect()
        np.save(OOF_DIR / "cb_multiclass_d7_probs.npy", oof_p)
        np.save(TEST_DIR / "cb_multiclass_d7_probs.npy", te_p)
        oof_s = np.log(np.clip(oof_p[:, 1] + 2.5 * oof_p[:, 2], 1e-8, None)).astype(np.float32)
        te_s = np.log(np.clip(te_p[:, 1] + 2.5 * te_p[:, 2], 1e-8, None)).astype(np.float32)
        np.save(OOF_DIR / "cb_multiclass_d7.npy", oof_s)
        np.save(TEST_DIR / "cb_multiclass_d7.npy", te_s)
        report_oof("cb_multiclass_d7", oof_s, days, ev_all, ev_d3, ev_d4)

    # 3. CatBoost GPU — Listwise QuerySoftMax (Oblivious depth=7)
    if not (OOF_DIR / "cb_qsoftmax_d7.npy").exists():
        print("\n--- [3/6] Training cb_qsoftmax_d7 (5 folds) ---")
        oof = np.zeros(len(y_raw), dtype=np.float32)
        pred_te = np.zeros(len(X_test), dtype=np.float32)
        pool_te = cb.Pool(X_test, group_id=qid_test)
        for f in range(5):
            t0 = time.time()
            tr_m = (folds != f) & is_pos
            va_p = (folds == f) & is_pos
            va_m = (folds == f)
            p_tr = cb.Pool(X_all[tr_m], label=y_flt[tr_m], group_id=qid_all[tr_m], group_weight=day_w[tr_m])
            p_va_p = cb.Pool(X_all[va_p], label=y_flt[va_p], group_id=qid_all[va_p])
            p_va_all = cb.Pool(X_all[va_m], group_id=qid_all[va_m])
            m = cb.CatBoostRanker(
                iterations=2400, learning_rate=0.05, depth=7, l2_leaf_reg=15.0,
                loss_function="QuerySoftMax", eval_metric="QuerySoftMax", task_type=CB_TASK_TYPE,
                random_seed=242 + f * 17, early_stopping_rounds=120, verbose=False,
            )
            m.fit(p_tr, eval_set=p_va_p, use_best_model=True)
            oof[va_m] = m.predict(p_va_all).astype(np.float32)
            pred_te += m.predict(pool_te).astype(np.float32) / 5.0
            print(f"  fold {f}: iter={m.get_best_iteration():4d}, time={time.time()-t0:.1f}s")
            del p_tr, p_va_p, p_va_all, m; gc.collect()
        del pool_te; gc.collect()
        np.save(OOF_DIR / "cb_qsoftmax_d7.npy", oof)
        np.save(TEST_DIR / "cb_qsoftmax_d7.npy", pred_te)
        report_oof("cb_qsoftmax_d7", oof, days, ev_all, ev_d3, ev_d4)

    # 4. XGBoost CUDA — Weighted binary:logistic (Depthwise depth=6)
    if not (OOF_DIR / "xgb_bin_d6.npy").exists():
        print("\n--- [4/6] Training xgb_bin_d6 (5 folds) ---")
        oof = np.zeros(len(y_raw), dtype=np.float32)
        pred_te = np.zeros(len(X_test), dtype=np.float32)
        dte = xgb.DMatrix(X_test)
        for f in range(5):
            t0 = time.time()
            tr_m, va_m = (folds != f), (folds == f)
            dtr = xgb.DMatrix(X_all[tr_m], label=y_bin[tr_m], weight=w_bin[tr_m])
            dva = xgb.DMatrix(X_all[va_m], label=y_bin[va_m], weight=w_bin_va[va_m])
            m = xgb.train({
                "tree_method": "hist", "device": XGB_DEVICE, "objective": "binary:logistic", "eval_metric": "logloss",
                "learning_rate": 0.06, "max_depth": 6, "min_child_weight": 150,
                "subsample": 0.8, "colsample_bytree": 0.45, "reg_alpha": 2.0, "reg_lambda": 12.0, "seed": 42 + f * 19,
            }, dtr, num_boost_round=1200, evals=[(dva, "v")], early_stopping_rounds=60, verbose_eval=False)
            oof[va_m] = logit(m.predict(dva, iteration_range=(0, m.best_iteration + 1)))
            pred_te += logit(m.predict(dte, iteration_range=(0, m.best_iteration + 1))) / 5.0
            print(f"  fold {f}: iter={m.best_iteration:4d}, time={time.time()-t0:.1f}s")
            del dtr, dva, m; gc.collect()
        del dte; gc.collect()
        np.save(OOF_DIR / "xgb_bin_d6.npy", oof)
        np.save(TEST_DIR / "xgb_bin_d6.npy", pred_te)
        report_oof("xgb_bin_d6", oof, days, ev_all, ev_d3, ev_d4)

    # 5. XGBoost CUDA — Exact Linear-Gain rank:ndcg (ndcg_exp_gain=False!)
    if not (OOF_DIR / "xgb_rank_ndcg_d6.npy").exists():
        print("\n--- [5/6] Training xgb_rank_ndcg_d6 (5 folds) ---")
        oof = np.zeros(len(y_raw), dtype=np.float32)
        pred_te = np.zeros(len(X_test), dtype=np.float32)
        dte = xgb.DMatrix(X_test)
        for f in range(5):
            t0 = time.time()
            tr_m = (folds != f) & is_pos
            va_p = (folds == f) & is_pos
            va_m = (folds == f)
            q_tr = qid_all[tr_m]
            dtr = xgb.DMatrix(X_all[tr_m], label=y_flt[tr_m], qid=q_tr, weight=group_weights(q_tr, day_w[tr_m]))
            dva_p = xgb.DMatrix(X_all[va_p], label=y_flt[va_p], qid=qid_all[va_p])
            dva_all = xgb.DMatrix(X_all[va_m])
            m = xgb.train({
                "tree_method": "hist", "device": XGB_DEVICE, "objective": "rank:ndcg", "eval_metric": "ndcg@10",
                "ndcg_exp_gain": False, "lambdarank_num_pair_per_sample": 8, "lambdarank_pair_method": "topk",
                "learning_rate": 0.045, "max_depth": 6, "min_child_weight": 120,
                "subsample": 0.8, "colsample_bytree": 0.45, "reg_alpha": 2.0, "reg_lambda": 15.0, "seed": 242 + f * 19,
            }, dtr, num_boost_round=1400, evals=[(dva_p, "v")], early_stopping_rounds=80, verbose_eval=False)
            oof[va_m] = m.predict(dva_all, iteration_range=(0, m.best_iteration + 1)).astype(np.float32)
            pred_te += m.predict(dte, iteration_range=(0, m.best_iteration + 1)).astype(np.float32) / 5.0
            print(f"  fold {f}: iter={m.best_iteration:4d}, time={time.time()-t0:.1f}s")
            del dtr, dva_p, dva_all, m; gc.collect()
        del dte; gc.collect()
        np.save(OOF_DIR / "xgb_rank_ndcg_d6.npy", oof)
        np.save(TEST_DIR / "xgb_rank_ndcg_d6.npy", pred_te)
        report_oof("xgb_rank_ndcg_d6", oof, days, ev_all, ev_d3, ev_d4)

    # 6. LightGBM — Leaf-wise Listwise rank_xendcg (Linear gain [0,1,2,3], positive searches)
    if not (OOF_DIR / "lgb_xendcg_l63.npy").exists():
        print("\n--- [6/6] Training lgb_xendcg_l63 (5 folds) ---")
        oof = np.zeros(len(y_raw), dtype=np.float32)
        pred_te = np.zeros(len(X_test), dtype=np.float32)
        for f in range(5):
            t0 = time.time()
            tr_m = (folds != f) & is_pos
            va_p = (folds == f) & is_pos
            va_m = (folds == f)
            dtr = lgb.Dataset(X_all[tr_m], label=y_raw[tr_m], group=get_groups(sids[tr_m]), weight=day_w[tr_m], feature_name=feat_cols, categorical_feature=cat_f)
            dva = lgb.Dataset(X_all[va_p], label=y_raw[va_p], group=get_groups(sids[va_p]), feature_name=feat_cols, categorical_feature=cat_f, reference=dtr)
            m = lgb.train({
                "objective": "rank_xendcg", "metric": "ndcg", "ndcg_eval_at": [10], "label_gain": [0, 1, 2, 3],
                "learning_rate": 0.04, "num_leaves": 63, "min_child_samples": 200,
                "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.45,
                "reg_alpha": 2.0, "reg_lambda": 15.0, "cat_smooth": 200.0, "cat_l2": 50.0,
                "n_jobs": os.cpu_count() or 8, "random_state": 142 + f * 23, "verbose": -1,
            }, dtr, num_boost_round=1400, valid_sets=[dva], callbacks=[lgb.early_stopping(75, verbose=False)])
            oof[va_m] = m.predict(X_all[va_m], num_iteration=m.best_iteration).astype(np.float32)
            pred_te += m.predict(X_test, num_iteration=m.best_iteration).astype(np.float32) / 5.0
            print(f"  fold {f}: iter={m.best_iteration:4d}, time={time.time()-t0:.1f}s")
            del dtr, dva, m; gc.collect()
        np.save(OOF_DIR / "lgb_xendcg_l63.npy", oof)
        np.save(TEST_DIR / "lgb_xendcg_l63.npy", pred_te)
        report_oof("lgb_xendcg_l63", oof, days, ev_all, ev_d3, ev_d4)

    print(f"\nAll 6 diverse online 5-fold suites (30 models) finished in {(time.time() - t_start) / 60:.1f} min!")


if __name__ == "__main__":
    main()
