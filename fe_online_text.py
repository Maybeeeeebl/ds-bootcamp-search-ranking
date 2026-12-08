"""Stage 2 (100% Strictly Online / Single-Search Servable NLP):
ALL vectorizers (Word TF-IDF, Char TF-IDF, Corpus IDF map, 64-dim TruncatedSVD) are FITTED STRICTLY ON TRAIN ONLY!
All lexical, morphological, BM25, centroid coherence, and title-kNN neighborhood features are computed strictly
within each single search_id (zero peeking at other test searches!).
"""
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import polars as pl
from numba import njit
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from config import WORK_DIR

WORD_RE = re.compile(r"[a-zа-я0-9]+")
NUM_RE = re.compile(r"\d+")
LATIN_RE = re.compile(r"[a-z]{2,}")

KW_PATTERNS = {
    "kw_new": ("новый", "новая", "новое", "новые", "новых", "новую"),
    "kw_orig": ("оригинал", "orig", "original"),
    "kw_urgent": ("срочно",),
    "kw_bargain": ("торг",),
    "kw_defect": ("запчаст", "дефект", "сломан", "нерабоч", "битый", "битая", "ремонт", "разбор"),
    "kw_ideal": ("идеал", "отличн", "как нов"),
    "kw_opt": ("оптом", " опт ", "опт."),
    "kw_order": ("под заказ", "на заказ"),
    "kw_accessory": ("чехол", "стекло", "коробк", "кабель", "зарядк", "ремешок", "защитн"),
}


def _stem4(tok: str) -> str:
    return tok if (len(tok) <= 4 or tok.isdigit()) else tok[:4]


def _pair_lexical_chunk(args):
    """Compute 44 single-(query, title) lexical, morphological, char-3gram, number/brand, and keyword features."""
    queries, titles = args
    n = len(queries)
    out = np.zeros((n, 44), dtype=np.float32)

    for i in range(n):
        q_raw = queries[i] or ""
        t_raw = titles[i] or ""
        ql = q_raw.lower().replace("ё", "е").strip()
        tl = t_raw.lower().replace("ё", "е").strip()

        q_len, t_len = len(ql), len(tl)
        out[i, 0] = q_len
        out[i, 1] = t_len
        out[i, 2] = t_len / (q_len + 1.0)

        t_raw_len = len(t_raw)
        if t_raw_len > 0:
            out[i, 3] = sum(1 for c in t_raw if c.isupper()) / t_raw_len
            out[i, 4] = sum(1 for c in t_raw if c.isdigit()) / t_raw_len
            out[i, 5] = sum(1 for c in t_raw if c in "!?.,;:/\\-+*()\"'")
            out[i, 6] = 1.0 if "!" in t_raw else 0.0
            out[i, 7] = 1.0 if "[скрыто]" in tl else 0.0
        out[i, 8] = 1.0 if "[скрыто]" in ql else 0.0

        if q_len > 0 and t_len > 0:
            pos_ex = tl.find(ql)
            if pos_ex >= 0:
                out[i, 9] = 1.0
                out[i, 10] = 1.0 if pos_ex == 0 else 0.0
                out[i, 11] = pos_ex / (t_len + 1.0)
            else:
                out[i, 11] = 1.5
            out[i, 12] = 1.0 if ql == tl else 0.0
        else:
            out[i, 11] = 1.5

        qt = WORD_RE.findall(ql)
        tt = WORD_RE.findall(tl)
        nq, nt = len(qt), len(tt)
        out[i, 13] = nq
        out[i, 14] = nt
        out[i, 15] = nt / (nq + 1.0)

        if nq > 0 and nt > 0:
            qset, tset = set(qt), set(tt)
            inter_ex = len(qset & tset)
            rec_ex = inter_ex / len(qset)
            prec_ex = inter_ex / len(tset)
            out[i, 16] = rec_ex
            out[i, 17] = prec_ex
            out[i, 18] = (2.0 * rec_ex * prec_ex / (rec_ex + prec_ex)) if (rec_ex + prec_ex) > 0 else 0.0
            out[i, 19] = 1.0 if inter_ex == len(qset) else 0.0

            qs4 = {_stem4(w) for w in qset}
            ts4 = {_stem4(w) for w in tset}
            inter_s4 = len(qs4 & ts4)
            rec_s4 = inter_s4 / len(qs4)
            prec_s4 = inter_s4 / len(ts4)
            out[i, 20] = rec_s4
            out[i, 21] = prec_s4
            out[i, 22] = (2.0 * rec_s4 * prec_s4 / (rec_s4 + prec_s4)) if (rec_s4 + prec_s4) > 0 else 0.0
            out[i, 23] = 1.0 if inter_s4 == len(qs4) else 0.0

            out[i, 24] = 1.0 if _stem4(qt[0]) in ts4 else 0.0
            out[i, 25] = 1.0 if _stem4(qt[-1]) in ts4 else 0.0

            tt_s4 = [_stem4(w) for w in tt]
            first_idx = -1
            for idx_w, w in enumerate(tt_s4):
                if w in qs4:
                    first_idx = idx_w
                    break
            out[i, 26] = (first_idx / nt) if first_idx >= 0 else 1.5

            if nq >= 2:
                pos_map = {}
                for idx_w, w in enumerate(tt_s4):
                    if w not in pos_map:
                        pos_map[w] = idx_w
                ord_hits = sum(
                    1 for j in range(nq - 1)
                    if _stem4(qt[j]) in pos_map and _stem4(qt[j + 1]) in pos_map and pos_map[_stem4(qt[j])] < pos_map[_stem4(qt[j + 1])]
                )
                out[i, 27] = ord_hits / (nq - 1)
            else:
                out[i, 27] = rec_s4

            # Extra/missing stems & stem-5 & first title word in query
            out[i, 35] = len(ts4) - inter_s4
            out[i, 36] = len(qs4) - inter_s4
            qs5 = {w if (len(w) <= 5 or w.isdigit()) else w[:5] for w in qset}
            ts5 = {w if (len(w) <= 5 or w.isdigit()) else w[:5] for w in tset}
            inter5 = len(qs5 & ts5)
            out[i, 37] = inter5 / len(qs5)
            out[i, 38] = inter5 / len(ts5)
            out[i, 39] = 1.0 if (_stem4(tt[0]) in qs4) else 0.0
        else:
            out[i, 26] = 1.5
            out[i, 35] = nt
            out[i, 36] = nq

        # Numbers & Latin brand matching/conflict
        qnums, tnums = set(NUM_RE.findall(ql)), set(NUM_RE.findall(tl))
        if qnums:
            nm = len(qnums & tnums)
            out[i, 28] = nm / len(qnums)
            out[i, 29] = 1.0 if (nm == 0 and len(tnums) > 0) else 0.0
            out[i, 30] = 1.0 if nm == 0 else 0.0
        else:
            out[i, 28] = -1.0

        qlat, tlat = set(LATIN_RE.findall(ql)), set(LATIN_RE.findall(tl))
        if qlat:
            lm = len(qlat & tlat)
            out[i, 31] = lm / len(qlat)
            out[i, 32] = 1.0 if (lm == 0 and len(tlat) > 0) else 0.0
        else:
            out[i, 31] = -1.0

        acc_t = any(p in tl for p in KW_PATTERNS["kw_accessory"])
        acc_q = any(p in ql for p in KW_PATTERNS["kw_accessory"])
        out[i, 33] = 1.0 if (acc_t and not acc_q) else 0.0

        pos_kw = sum(any(p in tl for p in KW_PATTERNS[k]) for k in ("kw_new", "kw_orig", "kw_ideal", "kw_urgent", "kw_bargain"))
        neg_kw = sum(any(p in tl for p in KW_PATTERNS[k]) for k in ("kw_defect", "kw_opt", "kw_order"))
        out[i, 34] = float(pos_kw - neg_kw)

        # Char 3-gram precision/recall/F1/Jaccard
        if q_len >= 2 and t_len >= 2:
            qp, tp = f" {ql} ", f" {tl} "
            q3 = {qp[j : j + 3] for j in range(len(qp) - 2)}
            t3 = {tp[j : j + 3] for j in range(len(tp) - 2)}
            inter3 = len(q3 & t3)
            r3 = inter3 / len(q3) if q3 else 0.0
            p3 = inter3 / len(t3) if t3 else 0.0
            out[i, 40] = r3
            out[i, 41] = p3
            out[i, 42] = (2.0 * r3 * p3 / (r3 + p3)) if (r3 + p3) > 0 else 0.0
            out[i, 43] = inter3 / (len(q3) + len(t3) - inter3) if (q3 or t3) else 0.0

    return out


LEX_COLS = [
    "q_len_chars", "t_len_chars", "len_ratio_t_q",
    "t_upper_ratio", "t_digit_ratio", "t_punct_cnt", "t_has_exclam", "t_has_hidden", "q_has_hidden",
    "exact_q_in_t", "t_starts_with_q", "exact_match_pos_ratio", "t_eq_q",
    "q_len_words", "t_len_words", "word_ratio_t_q",
    "tok_recall_ex", "tok_prec_ex", "tok_f1_ex", "tok_all_ex",
    "tok_recall_s4", "tok_prec_s4", "tok_f1_s4", "tok_all_s4",
    "first_q_word_in_t", "last_q_word_in_t", "first_match_word_pos", "ord_bigram_match",
    "num_recall", "num_conflict", "num_missing",
    "latin_recall", "latin_conflict",
    "accessory_mismatch", "kw_quality_score",
    "n_extra_title_stems", "n_missing_query_stems", "tok_recall_s5", "tok_prec_s5", "first_title_word_in_q",
    "char3_recall", "char3_prec", "char3_f1", "char3_jaccard",
]


def _bm25_chunk(args):
    queries, titles, starts, ends, idf_map = args
    n_total = ends[-1] - starts[0]
    offset = starts[0]
    out = np.zeros((n_total, 4), dtype=np.float32)
    k1, b = 1.2, 0.75

    for g in range(len(starts)):
        s, e = starts[g], ends[g]
        N = e - s
        ql = (queries[s] or "").lower().replace("ё", "е")
        qt = [_stem4(w) for w in WORD_RE.findall(ql)]
        if not qt:
            continue
        q_set = set(qt)
        t_lists, df_s, total_len = [], {w: 0 for w in q_set}, 0
        for idx in range(s, e):
            tl = (titles[idx] or "").lower().replace("ё", "е")
            tt = [_stem4(w) for w in WORD_RE.findall(tl)]
            t_lists.append(tt)
            total_len += len(tt)
            ts = set(tt)
            for w in q_set:
                if w in ts:
                    df_s[w] += 1
        avgdl = max(total_len / max(N, 1), 1e-6)
        idf_s = {w: np.log((N - df_s[w] + 0.5) / (df_s[w] + 0.5) + 1.0) for w in q_set}
        q_idf_sum = sum(idf_map.get(w, 8.0) for w in q_set) + 1e-6

        for loc_i, tt in enumerate(t_lists):
            row = (s + loc_i) - offset
            dl = len(tt)
            if dl == 0:
                continue
            tf_map = {}
            for w in tt:
                tf_map[w] = tf_map.get(w, 0) + 1
            bm = 0.0
            for w in qt:
                tf = tf_map.get(w, 0)
                if tf > 0:
                    bm += idf_s[w] * (tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * dl / avgdl))
            out[row, 0] = bm
            t_set = set(tt)
            inter_idf = sum(idf_map.get(w, 8.0) for w in (q_set & t_set))
            t_idf_sum = sum(idf_map.get(w, 8.0) for w in t_set) + 1e-6
            rec, prec = inter_idf / q_idf_sum, inter_idf / t_idf_sum
            out[row, 1] = rec
            out[row, 2] = prec
            out[row, 3] = (2.0 * rec * prec / (rec + prec)) if (rec + prec) > 0 else 0.0
    return out


@njit(cache=True)
def _svd_knn_single_search(t_idx, q_idx, T_svd, Q_svd, pctr_z, log_price, log_age, is_top5, starts, ends):
    """Strictly within-search semantic & title-kNN lookalike comparison (100% online servable!)."""
    n = len(t_idx)
    d = T_svd.shape[1]
    out = np.zeros((n, 9), dtype=np.float32)

    for g in range(len(starts)):
        s, e = starts[g], ends[g]
        m = e - s
        if m == 0:
            continue
        qv = Q_svd[q_idx[s]]
        cent = np.zeros(d, dtype=np.float32)
        cent5 = np.zeros(d, dtype=np.float32)
        c5_cnt = 0.0
        V = np.empty((m, d), dtype=np.float32)
        nsq = np.empty(m, dtype=np.float32)

        for i in range(m):
            ti = t_idx[s + i]
            sq, dq = 0.0, 0.0
            for k in range(d):
                v = T_svd[ti, k]
                V[i, k] = v
                sq += v * v
                dq += v * qv[k]
                cent[k] += v
            nsq[i] = sq
            out[s + i, 0] = dq
            if is_top5[s + i] > 0:
                c5_cnt += 1.0
                for k in range(d):
                    cent5[k] += V[i, k]

        for i in range(m):
            if m > 1:
                dc = 0.0
                for k in range(d):
                    dc += V[i, k] * cent[k]
                out[s + i, 1] = (dc - nsq[i]) / (m - 1)
            self5 = 1.0 if is_top5[s + i] > 0 else 0.0
            denom5 = c5_cnt - self5
            if denom5 > 0.5:
                dc5 = 0.0
                for k in range(d):
                    dc5 += V[i, k] * cent5[k]
                out[s + i, 2] = (dc5 - self5 * nsq[i]) / denom5
            if m > 1:
                ws, wp, wpr, wag, msim = 0.0, 0.0, 0.0, 0.0, -1.0
                for j in range(m):
                    if j == i:
                        continue
                    sim = 0.0
                    for k in range(d):
                        sim += V[i, k] * V[j, k]
                    if sim > msim:
                        msim = sim
                    if sim > 0.05:
                        w = sim * sim
                        ws += w
                        wp += w * pctr_z[s + j]
                        wpr += w * log_price[s + j]
                        wag += w * log_age[s + j]
                out[s + i, 3] = msim if msim > -0.5 else 0.0
                if ws > 1e-6:
                    nn_p, nn_pr, nn_ag = wp / ws, wpr / ws, wag / ws
                    out[s + i, 4] = nn_p
                    out[s + i, 5] = pctr_z[s + i] - nn_p
                    out[s + i, 6] = nn_pr
                    out[s + i, 7] = log_price[s + i] - nn_pr
                    out[s + i, 8] = log_age[s + i] - nn_ag
    return out


def transform_split(df: pl.DataFrame, vec_w, vec_c, vec_svd, svd, idf_map, n_workers: int) -> pl.DataFrame:
    """Transform a split (train OR test) strictly using train-fitted vectorizers & single-search operations."""
    t0 = time.time()
    n = len(df)
    q_clean = df["query"].fill_null("").str.to_lowercase().str.replace_all("ё", "е").to_numpy()
    t_clean = df["title"].fill_null("").str.to_lowercase().str.replace_all("ё", "е").to_numpy()
    u_q, q_idx = np.unique(q_clean, return_inverse=True)
    u_t, t_idx = np.unique(t_clean, return_inverse=True)

    # 1. Word TF-IDF cosine + LOO single-search & top-5/top-3 centroids
    Q_w = vec_w.transform(u_q).tocsr()
    T_w = vec_w.transform(u_t).tocsr()
    word_cos = np.empty(n, dtype=np.float32)
    chunk = 400_000
    for st in range(0, n, chunk):
        en = min(st + chunk, n)
        word_cos[st:en] = np.asarray(Q_w[q_idx[st:en]].multiply(T_w[t_idx[st:en]]).sum(axis=1)).ravel()

    sids = df["search_id"].to_numpy()
    _, g_idx, g_counts = np.unique(sids, return_inverse=True, return_counts=True)
    n_groups = len(g_counts)
    pctr_rk = df.select(pl.col("pctr").rank(method="ordinal", descending=True).over("search_id")).to_numpy().ravel()
    is_top5 = (pctr_rk <= 5).astype(np.float32)
    is_top3 = (pctr_rk <= 3).astype(np.float32)

    T_rows = T_w[t_idx]
    rn_sq = np.asarray(T_rows.multiply(T_rows).sum(axis=1)).ravel().astype(np.float32)

    S_sum = sparse.csr_matrix((np.ones(n, dtype=np.float32), (g_idx, np.arange(n))), shape=(n_groups, n))
    C_sum = S_sum @ T_rows
    loo_cent = np.empty(n, dtype=np.float32)
    for st in range(0, n, chunk):
        en = min(st + chunk, n)
        rd = np.asarray(T_rows[st:en].multiply(C_sum[g_idx[st:en]]).sum(axis=1)).ravel()
        loo_cent[st:en] = (rd - rn_sq[st:en]) / np.maximum(g_counts[g_idx[st:en]] - 1, 1).astype(np.float32)

    S_t5 = sparse.csr_matrix((is_top5, (g_idx, np.arange(n))), shape=(n_groups, n))
    C_t5 = S_t5 @ T_rows
    c5_cnt = np.bincount(g_idx, weights=is_top5, minlength=n_groups).astype(np.float32)
    loo_top5 = np.empty(n, dtype=np.float32)
    for st in range(0, n, chunk):
        en = min(st + chunk, n)
        rd = np.asarray(T_rows[st:en].multiply(C_t5[g_idx[st:en]]).sum(axis=1)).ravel()
        loo_top5[st:en] = (rd - rn_sq[st:en] * is_top5[st:en]) / np.maximum(c5_cnt[g_idx[st:en]] - is_top5[st:en], 1.0)

    S_t3 = sparse.csr_matrix((is_top3, (g_idx, np.arange(n))), shape=(n_groups, n))
    C_t3 = S_t3 @ T_rows
    c3_cnt = np.bincount(g_idx, weights=is_top3, minlength=n_groups).astype(np.float32)
    loo_top3 = np.empty(n, dtype=np.float32)
    for st in range(0, n, chunk):
        en = min(st + chunk, n)
        rd = np.asarray(T_rows[st:en].multiply(C_t3[g_idx[st:en]]).sum(axis=1)).ravel()
        loo_top3[st:en] = (rd - rn_sq[st:en] * is_top3[st:en]) / np.maximum(c3_cnt[g_idx[st:en]] - is_top3[st:en], 1.0)
    del T_rows, S_sum, C_sum, S_t5, C_t5, S_t3, C_t3, Q_w, T_w

    # 2. Char TF-IDF cosine
    Q_c = vec_c.transform(u_q).tocsr()
    T_c = vec_c.transform(u_t).tocsr()
    char_cos = np.empty(n, dtype=np.float32)
    for st in range(0, n, chunk):
        en = min(st + chunk, n)
        char_cos[st:en] = np.asarray(Q_c[q_idx[st:en]].multiply(T_c[t_idx[st:en]]).sum(axis=1)).ravel()
    del Q_c, T_c

    # 3. 64-dim SVD semantic cosine + within-search title-kNN
    Q_svd = svd.transform(vec_svd.transform(u_q)).astype(np.float32)
    Q_svd /= (np.linalg.norm(Q_svd, axis=1, keepdims=True) + 1e-8)
    T_svd = np.empty((len(u_t), 64), dtype=np.float32)
    for st in range(0, len(u_t), 300_000):
        en = min(st + 300_000, len(u_t))
        blk = svd.transform(vec_svd.transform(u_t[st:en])).astype(np.float32)
        blk /= (np.linalg.norm(blk, axis=1, keepdims=True) + 1e-8)
        T_svd[st:en] = blk

    change = np.empty(n, dtype=np.bool_); change[0] = True; change[1:] = sids[1:] != sids[:-1]
    starts = np.flatnonzero(change).astype(np.int64)
    ends = np.empty_like(starts); ends[:-1] = starts[1:]; ends[-1] = n

    svd_feats = _svd_knn_single_search(
        t_idx.astype(np.int64), q_idx.astype(np.int64), T_svd, Q_svd,
        df["pctr_z_s"].to_numpy().astype(np.float32),
        df["log_price"].to_numpy().astype(np.float32),
        df["log_age"].to_numpy().astype(np.float32),
        is_top5.astype(np.int8), starts, ends,
    )
    del T_svd, Q_svd

    # 4. Parallel single-pair lexical/morphological/char3 features (deduplicated within split!)
    qt_df = df.select([pl.col("query").fill_null("").alias("q"), pl.col("title").fill_null("").alias("t")])
    uniq_p = qt_df.unique(maintain_order=True).with_row_index("_pid")
    pids = qt_df.join(uniq_p, on=["q", "t"], how="left")["_pid"].to_numpy()
    uq_l, ut_l = uniq_p["q"].to_list(), uniq_p["t"].to_list()
    ch = (len(uq_l) + n_workers - 1) // n_workers
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        lex = np.vstack(list(ex.map(_pair_lexical_chunk, [(uq_l[i : i + ch], ut_l[i : i + ch]) for i in range(0, len(uq_l), ch)])))[pids]

    # 5. Parallel within-search BM25 & corpus-IDF precision/recall
    q_list, t_list = df["query"].fill_null("").to_list(), df["title"].fill_null("").to_list()
    g_ch = (len(starts) + n_workers - 1) // n_workers
    bm_chunks = []
    for gi in range(0, len(starts), g_ch):
        ge = min(gi + g_ch, len(starts))
        rs, re_ = int(starts[gi]), int(ends[ge - 1])
        bm_chunks.append((q_list[rs:re_], t_list[rs:re_], starts[gi:ge] - rs, ends[gi:ge] - rs, idf_map))
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        bm = np.vstack(list(ex.map(_bm25_chunk, bm_chunks)))

    # Assemble & normalize key text features within each single search_id
    svd_cols = [
        "svd_qt_cos", "svd_title_centroid_cos", "svd_title_top5_cos",
        "nn_sim_max", "nn_w_pctr_z", "pctr_z_minus_nn_pctr_z",
        "nn_w_log_price", "log_price_minus_nn_price", "log_age_minus_nn_age",
    ]
    bm_cols = ["bm25_s", "idf_recall", "idf_prec", "idf_f1"]

    d_map = {
        "search_id": df["search_id"], "item_id": df["item_id"],
        "word_tfidf_cos": word_cos, "char_tfidf_cos": char_cos,
        "title_centroid_sim": loo_cent, "title_top5_sim": loo_top5, "title_top3_sim": loo_top3,
    }
    for j, c in enumerate(LEX_COLS):
        d_map[c] = lex[:, j]
    for j, c in enumerate(svd_cols):
        d_map[c] = svd_feats[:, j]
    for j, c in enumerate(bm_cols):
        d_map[c] = bm[:, j]

    out = pl.DataFrame(d_map)
    eps = 1e-5
    s = "search_id"
    norm_cols = [
        "word_tfidf_cos", "char_tfidf_cos", "title_centroid_sim", "title_top5_sim", "title_top3_sim",
        "tok_recall_s4", "tok_f1_s4", "tok_prec_s4", "tok_prec_ex", "tok_f1_ex",
        "first_match_word_pos", "t_len_chars", "len_ratio_t_q", "word_ratio_t_q",
        "char3_prec", "char3_f1", "n_extra_title_stems",
        "bm25_s", "idf_prec", "idf_f1",
        "svd_qt_cos", "svd_title_top5_cos", "log_price_minus_nn_price", "pctr_z_minus_nn_pctr_z",
    ]
    exprs = []
    for c in norm_cols:
        exprs.append(((pl.col(c) - pl.col(c).mean().over(s)) / (pl.col(c).std().over(s).fill_null(1.0) + eps)).cast(pl.Float32).alias(f"{c}_z_s"))
        exprs.append((pl.col(c).rank(method="average", descending=True).over(s) / pl.len().over(s)).cast(pl.Float32).alias(f"{c}_rk_s"))
    for c in ("word_tfidf_cos", "char_tfidf_cos", "title_top5_sim", "bm25_s", "tok_prec_s4"):
        exprs.append((pl.col(c) - pl.col(c).max().over(s)).cast(pl.Float32).alias(f"{c}_dmax_s"))
    exprs.extend([
        (pl.col("word_tfidf_cos") - pl.col("char_tfidf_cos")).cast(pl.Float32).alias("word_minus_char_cos"),
        (pl.col("title_top5_sim") - pl.col("title_centroid_sim")).cast(pl.Float32).alias("top5_minus_centroid_sim"),
        (pl.col("title_top3_sim") - pl.col("title_centroid_sim")).cast(pl.Float32).alias("top3_minus_centroid_sim"),
    ])
    out = out.with_columns(exprs)
    print(f"  Transformed split ({n:,} rows -> {len(out.columns)-2} text features) in {time.time()-t0:.1f}s")
    return out


def main():
    t0 = time.time()
    tr_raw = pl.read_parquet(WORK_DIR / "train_raw.parquet").sort(["search_id", "item_id"])
    te_raw = pl.read_parquet(WORK_DIR / "test_raw.parquet").sort(["search_id", "item_id"])
    tr_tab = pl.read_parquet(WORK_DIR / "train_online_tab.parquet", columns=["search_id", "item_id", "pctr_z_s", "log_price", "log_age"]).sort(["search_id", "item_id"])
    te_tab = pl.read_parquet(WORK_DIR / "test_online_tab.parquet", columns=["search_id", "item_id", "pctr_z_s", "log_price", "log_age"]).sort(["search_id", "item_id"])

    tr_df = tr_raw.select(["search_id", "item_id", "pctr", "query", "title"]).with_columns([tr_tab["pctr_z_s"], tr_tab["log_price"], tr_tab["log_age"]])
    te_df = te_raw.select(["search_id", "item_id", "pctr", "query", "title"]).with_columns([te_tab["pctr_z_s"], te_tab["log_price"], te_tab["log_age"]])

    # FIT ALL VECTORIZERS & SVD STRICTLY ON TRAIN ONLY! (Zero test leakage!)
    t1 = time.time()
    tr_u_q = np.unique(tr_df["query"].fill_null("").str.to_lowercase().str.replace_all("ё", "е").to_numpy())
    tr_u_t = np.unique(tr_df["title"].fill_null("").str.to_lowercase().str.replace_all("ё", "е").to_numpy())
    tr_corpus = np.concatenate([tr_u_t, tr_u_q])

    vec_w = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=200000, sublinear_tf=True, dtype=np.float32, token_pattern=r"(?u)\b[a-zа-я0-9]+\b")
    vec_w.fit(tr_corpus)

    vec_c = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4), min_df=5, max_features=120000, sublinear_tf=True, dtype=np.float32)
    vec_c.fit(tr_corpus)

    vec_svd = TfidfVectorizer(ngram_range=(1, 1), min_df=5, max_features=100000, sublinear_tf=True, dtype=np.float32, token_pattern=r"(?u)\b[a-zа-я0-9]+\b")
    vec_svd.fit(tr_corpus)
    idf_map = {}
    for w, v in zip(vec_svd.get_feature_names_out(), vec_svd.idf_):
        sw = _stem4(w)
        if sw not in idf_map or v < idf_map[sw]:
            idf_map[sw] = float(v)

    rng = np.random.default_rng(42)
    sub = rng.choice(len(tr_u_t), size=min(350_000, len(tr_u_t)), replace=False)
    svd = TruncatedSVD(n_components=64, n_iter=4, random_state=42)
    svd.fit(vec_svd.transform(np.concatenate([tr_u_t[sub], tr_u_q])))
    print(f"Fitted ALL text vectorizers & 64-dim SVD strictly on TRAIN only in {time.time()-t1:.1f}s")

    n_workers = min(10, os.cpu_count() or 6)
    tr_out = transform_split(tr_df, vec_w, vec_c, vec_svd, svd, idf_map, n_workers)
    te_out = transform_split(te_df, vec_w, vec_c, vec_svd, svd, idf_map, n_workers)

    tr_out.write_parquet(WORK_DIR / "train_online_text.parquet")
    te_out.write_parquet(WORK_DIR / "test_online_text.parquet")
    print(f"Saved train_online_text.parquet {tr_out.shape} & test_online_text.parquet {te_out.shape} (total {time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
