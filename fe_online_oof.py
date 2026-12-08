"""Stage 3 (100% Strictly Train-Fitted LODO Ridge Text Stackers & Bayesian Target Encodings):
ALL TF-IDF vectorizers, Ridge models, and Bayesian TE tables are fitted STRICTLY on train only!
Train rows receive strictly Leave-One-Day-Out predictions; Test rows receive .transform() / .predict() only!
"""
import re
import time

import numpy as np
import polars as pl
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge

from config import WORK_DIR

WORD_RE = re.compile(r"[a-zа-я0-9]+")


def extract_first_word(titles: list) -> list:
    res = []
    for t in titles:
        if not t:
            res.append("")
            continue
        m = WORD_RE.search(t.lower().replace("ё", "е"))
        res.append(m.group(0) if m else "")
    return res


def fit_transform_tfidf_strict(tr_df: pl.DataFrame, te_df: pl.DataFrame):
    """Fit word (1,2), char_wb (3,4), and cat_id x title vectorizers STRICTLY on train, then transform test."""
    t0 = time.time()

    def prep(df):
        titles = df["title"].fill_null("").str.to_lowercase().str.replace_all("ё", "е").to_list()
        cats = df["cat_id"].cast(pl.String).to_list()
        cat_t = [f"c{c}_ " + " ".join(f"c{c}_{w}" for w in WORD_RE.findall(t)[:8]) for c, t in zip(cats, titles)]
        return titles, cat_t

    tr_t, tr_ct = prep(tr_df)
    te_t, te_ct = prep(te_df)

    u_tr_t, tr_t_idx = np.unique(np.array(tr_t, dtype=object), return_inverse=True)
    u_te_t, te_t_idx = np.unique(np.array(te_t, dtype=object), return_inverse=True)

    vec_w = TfidfVectorizer(ngram_range=(1, 2), min_df=5, max_features=140000, sublinear_tf=True, dtype=np.float32, token_pattern=r"(?u)\b[a-zа-я0-9]+\b")
    vec_w.fit(u_tr_t)
    Xtr_w = vec_w.transform(u_tr_t).tocsr()[tr_t_idx]
    Xte_w = vec_w.transform(u_te_t).tocsr()[te_t_idx]

    vec_c = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4), min_df=25, max_features=50000, sublinear_tf=True, dtype=np.float32)
    vec_c.fit(u_tr_t)
    Xtr_c = vec_c.transform(u_tr_t).tocsr()[tr_t_idx]
    Xte_c = vec_c.transform(u_te_t).tocsr()[te_t_idx]

    u_tr_ct, tr_ct_idx = np.unique(np.array(tr_ct, dtype=object), return_inverse=True)
    u_te_ct, te_ct_idx = np.unique(np.array(te_ct, dtype=object), return_inverse=True)
    vec_ct = TfidfVectorizer(ngram_range=(1, 1), min_df=5, max_features=110000, sublinear_tf=True, dtype=np.float32, token_pattern=r"(?u)\b[a-zа-я0-9_]+\b")
    vec_ct.fit(u_tr_ct)
    Xtr_ct = vec_ct.transform(u_tr_ct).tocsr()[tr_ct_idx]
    Xte_ct = vec_ct.transform(u_te_ct).tocsr()[te_ct_idx]

    X_tr = sparse.hstack([Xtr_w, Xtr_c, Xtr_ct], format="csr", dtype=np.float32)
    X_te = sparse.hstack([Xte_w, Xte_c, Xte_ct], format="csr", dtype=np.float32)
    print(f"  Built strictly train-fitted TF-IDF stacker matrices: train={X_tr.shape}, test={X_te.shape} in {time.time()-t0:.1f}s")
    return X_tr, X_te


def add_within_search_norms(df: pl.DataFrame, cols: list) -> pl.DataFrame:
    eps = 1e-5
    s = "search_id"
    exprs = []
    for c in cols:
        exprs.append(((pl.col(c) - pl.col(c).mean().over(s)) / (pl.col(c).std().over(s).fill_null(1.0) + eps)).cast(pl.Float32).alias(f"{c}_z_s"))
        exprs.append((pl.col(c).rank(method="average", descending=True).over(s) / pl.len().over(s)).cast(pl.Float32).alias(f"{c}_rk_s"))
    return df.with_columns(exprs)


def main():
    t0 = time.time()
    tr_raw = pl.read_parquet(WORK_DIR / "train_raw.parquet").sort(["search_id", "item_id"])
    te_raw = pl.read_parquet(WORK_DIR / "test_raw.parquet").sort(["search_id", "item_id"])
    tr_tab = pl.read_parquet(WORK_DIR / "train_online_tab.parquet", columns=["search_id", "item_id", "pctr_z_s"]).sort(["search_id", "item_id"])

    pz = tr_tab["pctr_z_s"].to_numpy().astype(np.float64)
    y_t = tr_raw["target"].to_numpy().astype(np.float32)
    y_c = (tr_raw["target"].to_numpy() == 3).astype(np.float32)
    days = tr_raw["day"].to_numpy()

    slope = np.cov(pz, y_t)[0, 1] / (np.var(pz) + 1e-8)
    y_r = (y_t - (float(y_t.mean()) + slope * pz)).astype(np.float32)

    X_tr, X_te = fit_transform_tfidf_strict(tr_raw.select(["cat_id", "title"]), te_raw.select(["cat_id", "title"]))

    # 1. Strictly 5-day LODO Ridge stackers (train OOF + averaged 5-fold predictions on test)
    n_tr, n_te = len(y_t), X_te.shape[0]
    oof_r = np.zeros(n_tr, dtype=np.float32)
    oof_t = np.zeros(n_tr, dtype=np.float32)
    oof_c = np.zeros(n_tr, dtype=np.float32)
    te_r = np.zeros(n_te, dtype=np.float32)
    te_t = np.zeros(n_te, dtype=np.float32)
    te_c = np.zeros(n_te, dtype=np.float32)

    for d in range(5):
        td = time.time()
        va_m = (days == d)
        tr_m = (days != d)
        X_f_tr, X_f_va = X_tr[tr_m], X_tr[va_m]

        for alpha, y_arr, oof_arr, te_arr in [
            (25.0, y_r, oof_r, te_r),
            (25.0, y_t, oof_t, te_t),
            (40.0, y_c, oof_c, te_c),
        ]:
            m = Ridge(alpha=alpha, solver="lsqr", max_iter=30, tol=1e-4)
            m.fit(X_f_tr, y_arr[tr_m])
            oof_arr[va_m] = m.predict(X_f_va).astype(np.float32)
            te_arr += m.predict(X_te).astype(np.float32) / 5.0
        print(f"  LODO Ridge day={d} done in {time.time()-td:.1f}s (corr_resid={np.corrcoef(oof_r[va_m], y_r[va_m])[0,1]:.4f})")

    # 2. Strictly 5-day LODO Bayesian Target Encodings (train LODO -> full train for test)
    tr_fw = extract_first_word(tr_raw["title"].fill_null("").to_list())
    te_fw = extract_first_word(te_raw["title"].fill_null("").to_list())

    tr_keys = tr_raw.select(["search_id", "item_id", "day", "cat_id", "loc_id"]).with_columns([
        tr_raw["title"].fill_null("").str.to_lowercase().str.strip_chars().alias("title_norm"),
        tr_raw["query"].fill_null("").str.to_lowercase().str.strip_chars().alias("query_norm"),
        pl.Series("_fw", tr_fw),
        pl.Series("_y_resid", y_r),
        pl.Series("_y_contact", y_c),
    ]).with_columns([
        (pl.col("cat_id").cast(pl.String) + "_" + pl.col("_fw")).alias("cat_fw"),
        (pl.col("cat_id").cast(pl.String) + "_" + pl.col("loc_id").cast(pl.String)).alias("cat_loc"),
    ])

    te_keys = te_raw.select(["search_id", "item_id", "day", "cat_id", "loc_id"]).with_columns([
        te_raw["title"].fill_null("").str.to_lowercase().str.strip_chars().alias("title_norm"),
        te_raw["query"].fill_null("").str.to_lowercase().str.strip_chars().alias("query_norm"),
        pl.Series("_fw", te_fw),
    ]).with_columns([
        (pl.col("cat_id").cast(pl.String) + "_" + pl.col("_fw")).alias("cat_fw"),
        (pl.col("cat_id").cast(pl.String) + "_" + pl.col("loc_id").cast(pl.String)).alias("cat_loc"),
    ])

    entities = [("title_norm", 20.0), ("item_id", 15.0), ("query_norm", 30.0), ("cat_fw", 30.0), ("cat_loc", 50.0)]
    prior_c = float(y_c.mean())
    sel_cols = list(dict.fromkeys(["search_id", "item_id"] + [e for e, _ in entities]))
    drop_ent = [e for e, _ in entities if e not in ("search_id", "item_id")]

    tr_parts = []
    for d in range(5):
        src = tr_keys.filter(pl.col("day") != d)
        dst = tr_keys.filter(pl.col("day") == d).select(sel_cols)
        for col, m in entities:
            agg = src.group_by(col).agg([
                pl.col("_y_resid").sum().alias("_sr"),
                pl.col("_y_contact").sum().alias("_sc"),
                pl.len().cast(pl.Float64).alias("_n"),
            ]).with_columns([
                (pl.col("_sr") / (pl.col("_n") + m)).cast(pl.Float32).alias(f"te_resid_{col}"),
                ((pl.col("_sc") + m * prior_c) / (pl.col("_n") + m)).cast(pl.Float32).alias(f"te_contact_{col}"),
            ]).select([col, f"te_resid_{col}", f"te_contact_{col}"])
            dst = dst.join(agg, on=col, how="left").with_columns([
                pl.col(f"te_resid_{col}").fill_null(0.0),
                pl.col(f"te_contact_{col}").fill_null(prior_c),
            ])
        tr_parts.append(dst.drop(drop_ent))
    tr_te = pl.concat(tr_parts).sort(["search_id", "item_id"])

    te_out = te_keys.select(sel_cols)
    for col, m in entities:
        m_ev = m * 1.25
        agg = tr_keys.group_by(col).agg([
            pl.col("_y_resid").sum().alias("_sr"),
            pl.col("_y_contact").sum().alias("_sc"),
            pl.len().cast(pl.Float64).alias("_n"),
        ]).with_columns([
            (pl.col("_sr") / (pl.col("_n") + m_ev)).cast(pl.Float32).alias(f"te_resid_{col}"),
            ((pl.col("_sc") + m_ev * prior_c) / (pl.col("_n") + m_ev)).cast(pl.Float32).alias(f"te_contact_{col}"),
        ]).select([col, f"te_resid_{col}", f"te_contact_{col}"])
        te_out = te_out.join(agg, on=col, how="left").with_columns([
            pl.col(f"te_resid_{col}").fill_null(0.0),
            pl.col(f"te_contact_{col}").fill_null(prior_c),
        ])
    te_out = te_out.drop(drop_ent).sort(["search_id", "item_id"])

    norm_list = ["oof_txt_resid", "oof_txt_target", "oof_txt_contact", "te_resid_title_norm", "te_resid_cat_fw", "te_resid_item_id"]
    tr_final = add_within_search_norms(
        tr_te.with_columns([pl.Series("oof_txt_resid", oof_r), pl.Series("oof_txt_target", oof_t), pl.Series("oof_txt_contact", oof_c)]),
        norm_list,
    )
    te_final = add_within_search_norms(
        te_out.with_columns([pl.Series("oof_txt_resid", te_r), pl.Series("oof_txt_target", te_t), pl.Series("oof_txt_contact", te_c)]),
        norm_list,
    )

    tr_final.write_parquet(WORK_DIR / "train_online_oof.parquet")
    te_final.write_parquet(WORK_DIR / "test_online_oof.parquet")
    print(f"Saved train_online_oof.parquet {tr_final.shape} & test_online_oof.parquet {te_final.shape} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
