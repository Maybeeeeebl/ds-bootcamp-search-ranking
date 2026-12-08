"""Stage 1 (100% Strictly Online / Single-Search Servable):
- Within-search relative & regime-invariant pCTR features (z-score, logit, ranks, softmax, top-k gaps).
- Shift-invariant user history features (excludes raw hours_since_view shifted by test history freeze!).
- Price, age, and private-vs-commercial price patterns (within-search only).
- Strictly causal / train-only historical reference stats (category pCTR calibration from previous day / Day 4;
  category/location/query/title median prices & historical item quality fitted strictly on train LODO -> test).
ZERO test-batch peeking, ZERO future lookahead!
"""
import time
import numpy as np
import polars as pl
from config import WORK_DIR


def add_single_search_features(df: pl.DataFrame) -> pl.DataFrame:
    """Features computed strictly within each single search_id (100% online servable)."""
    eps = 1e-5
    p = pl.col("price")
    p_str = p.clip(0, None).cast(pl.String)
    n_nz_dig = p_str.str.replace_all("0", "").str.len_chars().cast(pl.Float32)
    n_dig = p_str.str.len_chars().cast(pl.Float32)

    df = df.with_columns([
        pl.col("pctr").clip(1e-5, 1.0 - 1e-5).alias("_p"),
        p.clip(0, None).cast(pl.Float64).log1p().alias("log_price"),
        pl.col("item_age_days").clip(0, None).cast(pl.Float64).log1p().alias("log_age"),
        (p == 0).cast(pl.Float32).alias("is_price_zero"),
        (p <= 10).cast(pl.Float32).alias("is_price_le10"),
        ((p > 0) & ((p % 100) == 0)).cast(pl.Float32).alias("price_round_100"),
        ((p > 0) & ((p % 500) == 0)).cast(pl.Float32).alias("price_round_500"),
        ((p > 0) & ((p % 1000) == 0)).cast(pl.Float32).alias("price_round_1000"),
        ((p > 0) & ((p % 5000) == 0)).cast(pl.Float32).alias("price_round_5000"),
        ((p > 0) & ((p % 10) == 9)).cast(pl.Float32).alias("price_ends_9"),
        ((p > 0) & ((p % 100) == 90)).cast(pl.Float32).alias("price_ends_90"),
        ((p > 0) & ((p % 100) == 99)).cast(pl.Float32).alias("price_ends_99"),
        ((p > 0) & ((p % 1000) == 990)).cast(pl.Float32).alias("price_ends_990"),
        n_nz_dig.alias("price_n_sig_digits"),
        (n_nz_dig / (n_dig + eps)).cast(pl.Float32).alias("price_sig_digit_ratio"),
        pl.col("user_item_views_7d").fill_null(0).cast(pl.Float64).alias("_uiv"),
        pl.col("user_views_7d").fill_null(0).cast(pl.Float64).alias("_uv"),
        pl.col("user_logcat_views_7d").fill_null(0).cast(pl.Float64).alias("_ulv"),
        pl.col("price_vs_user_logcat_median_7d").abs().alias("abs_pvu"),
        pl.col("user_logcat_median_view_price_7d").clip(0, None).cast(pl.Float64).log1p().alias("log_user_lc_med_price"),
        pl.col("title").fill_null("").str.to_lowercase().str.strip_chars().alias("_title_norm"),
        pl.col("query").fill_null("").str.to_lowercase().str.strip_chars().alias("_query_norm"),
    ])

    df = df.with_columns((pl.col("_p") / (1.0 - pl.col("_p"))).log().alias("pctr_logit"))

    s = "search_id"
    df = df.with_columns([
        pl.len().over(s).cast(pl.Float32).alias("search_size"),
        # Within-search pctr
        ((pl.col("pctr") - pl.col("pctr").mean().over(s)) / (pl.col("pctr").std().over(s).fill_null(1.0) + eps)).alias("pctr_z_s"),
        ((pl.col("pctr_logit") - pl.col("pctr_logit").mean().over(s)) / (pl.col("pctr_logit").std().over(s).fill_null(1.0) + eps)).alias("pctr_logit_z_s"),
        pl.col("pctr").rank(method="average", descending=True).over(s).alias("pctr_rank_s"),
        (pl.col("pctr").rank(method="average", descending=True).over(s) / pl.len().over(s)).alias("pctr_rank_pct_s"),
        ((pl.col("pctr") - pl.col("pctr").min().over(s)) / (pl.col("pctr").max().over(s) - pl.col("pctr").min().over(s) + eps)).alias("pctr_minmax_s"),
        (pl.col("pctr") / (pl.col("pctr").max().over(s) + eps)).alias("pctr_ratio_max_s"),
        (pl.col("pctr") / (pl.col("pctr").mean().over(s) + eps)).alias("pctr_ratio_mean_s"),
        (pl.col("pctr") / (pl.col("pctr").sum().over(s) + eps)).alias("pctr_share_s"),
        (pl.col("pctr_logit") - pl.col("pctr_logit").max().over(s)).alias("pctr_logit_diff_max_s"),
        (pl.col("pctr_logit") - pl.col("pctr_logit").median().over(s)).alias("pctr_logit_diff_med_s"),
        # Within-search price & patterns
        ((pl.col("log_price") - pl.col("log_price").mean().over(s)) / (pl.col("log_price").std().over(s).fill_null(1.0) + eps)).alias("log_price_z_s"),
        (pl.col("log_price") - pl.col("log_price").median().over(s)).alias("log_price_diff_med_s"),
        (pl.col("log_price") - pl.col("log_price").min().over(s)).alias("log_price_diff_min_s"),
        (pl.col("price").rank(method="average").over(s) / pl.len().over(s)).alias("price_rank_pct_s"),
        pl.col("log_price").median().over(s).alias("search_log_price_med"),
        pl.col("log_price").std().over(s).fill_null(0.0).alias("search_log_price_std"),
        pl.col("is_price_zero").mean().over(s).alias("search_frac_price_zero"),
        (pl.col("price_n_sig_digits") - pl.col("price_n_sig_digits").mean().over(s)).cast(pl.Float32).alias("price_sig_dig_diff_s"),
        (pl.col("price_round_500") - pl.col("price_round_500").mean().over(s)).cast(pl.Float32).alias("price_r500_diff_s"),
        # Within-search age
        ((pl.col("log_age") - pl.col("log_age").mean().over(s)) / (pl.col("log_age").std().over(s).fill_null(1.0) + eps)).alias("log_age_z_s"),
        (pl.col("log_age") - pl.col("log_age").median().over(s)).alias("log_age_diff_med_s"),
        (pl.col("log_age") - pl.col("log_age").min().over(s)).alias("log_age_diff_min_s"),
        (pl.col("item_age_days").rank(method="average").over(s) / pl.len().over(s)).alias("age_rank_pct_s"),
        pl.col("log_age").median().over(s).alias("search_log_age_med"),
        # Shift-invariant user item history (robust to test day 8..12 history freeze!)
        (pl.col("_uiv") > 0).cast(pl.Float32).alias("has_viewed_item"),
        pl.col("_uiv").log1p().alias("log_uiv"),
        (pl.col("_uiv") / (pl.col("_uv") + 1.0)).alias("uiv_share_all"),
        (pl.col("_uiv") / (pl.col("_ulv") + 1.0)).alias("uiv_share_lc"),
        (pl.col("_uiv") / (pl.col("_uiv").sum().over(s) + eps)).alias("uiv_share_s"),
        (pl.col("_uiv") - pl.col("_uiv").max().over(s)).alias("uiv_diff_max_s"),
        (pl.col("_uiv") > 0).sum().over(s).cast(pl.Float32).alias("search_n_viewed_items"),
        (pl.col("user_item_hours_since_view") - pl.col("user_logcat_hours_since_view")).alias("item_h_minus_lc_h"),
        (pl.col("user_item_hours_since_view") - pl.col("user_item_hours_since_view").min().over(s)).alias("item_h_diff_min_s"),
        pl.col("user_item_hours_since_view").rank(method="average").over(s).alias("item_h_rank_s"),
        # Within-search logcat preference (for multi-logcat searches)
        (pl.col("_ulv") - pl.col("_ulv").max().over(s)).alias("lc_views_diff_max_s"),
        (pl.col("user_logcat_view_share_7d") - pl.col("user_logcat_view_share_7d").max().over(s)).alias("lc_share_diff_max_s"),
        (pl.col("user_logcat_hours_since_view") - pl.col("user_logcat_hours_since_view").min().over(s)).alias("lc_h_diff_min_s"),
        pl.col("_ulv").n_unique().over(s).cast(pl.Float32).alias("search_n_unique_lc"),
        # User price preference within search
        ((pl.col("abs_pvu") - pl.col("abs_pvu").mean().over(s)) / (pl.col("abs_pvu").std().over(s).fill_null(1.0) + eps)).alias("abs_pvu_z_s"),
        (pl.col("abs_pvu") - pl.col("abs_pvu").min().over(s)).alias("abs_pvu_diff_min_s"),
        (pl.col("abs_pvu").rank(method="average").over(s) / pl.len().over(s)).alias("abs_pvu_rank_pct_s"),
        pl.col("price_vs_user_logcat_median_7d").clip(0, None).alias("pvu_pos"),
        (-pl.col("price_vs_user_logcat_median_7d")).clip(0, None).alias("pvu_neg"),
        # Exact title duplicates inside THIS single search
        pl.len().over([s, "_title_norm"]).cast(pl.Float32).alias("title_dup_in_search"),
    ])

    # Sort within search by pctr desc for neighbor gaps, top-k boundaries & multi-temp softmax
    df = df.sort(["search_id", "pctr"], descending=[False, True])
    df = df.with_columns([
        (1.0 / pl.col("pctr_rank_s")).alias("pctr_rr_s"),
        (pl.col("pctr_z_s") - pl.col("pctr_z_s").max().over(s)).alias("pctr_z_diff_max_s"),
        (pl.col("pctr_z_s").shift(1).over(s) - pl.col("pctr_z_s")).alias("pctr_z_gap_prev"),
        (pl.col("pctr_z_s") - pl.col("pctr_z_s").shift(-1).over(s)).alias("pctr_z_gap_next"),
        (pl.col("pctr_z_s") - pl.col("pctr_z_s").quantile(0.9).over(s)).alias("pctr_z_diff_p90_s"),
        (pl.col("pctr_z_s") - pl.col("pctr_z_s").quantile(0.75).over(s)).alias("pctr_z_diff_p75_s"),
        (pl.col("pctr_z_s") - pl.col("pctr_z_s").slice(2, 1).first().over(s)).cast(pl.Float32).alias("pctr_z_diff_top3"),
        (pl.col("pctr_z_s") - pl.col("pctr_z_s").slice(4, 1).first().over(s)).cast(pl.Float32).alias("pctr_z_diff_top5"),
        (pl.col("pctr_z_s") - pl.col("pctr_z_s").slice(9, 1).first().over(s)).cast(pl.Float32).alias("pctr_z_diff_top10"),
        (pl.col("pctr_z_s").skew().over(s).fill_null(0.0)).cast(pl.Float32).alias("search_pctr_z_skew"),
        (pl.col("pctr_z_s").clip(-5, 5) * 2.0).exp().alias("_exp_t05"),
        (pl.col("pctr_z_s").clip(-5, 5) * 1.0).exp().alias("_exp_t10"),
        (pl.col("pctr_z_s").clip(-5, 5) * 0.5).exp().alias("_exp_t20"),
        (pl.col("item_h_minus_lc_h").abs() < 0.05).fill_null(False).cast(pl.Float32).alias("is_exact_last_viewed_lc"),
        pl.col("log_price_diff_med_s").abs().alias("abs_log_price_diff_med_s"),
        (pl.col("log_user_lc_med_price") - pl.col("search_log_price_med")).alias("user_lc_med_vs_search_med"),
        ((pl.col("_ulv") == pl.col("_ulv").max().over(s)) & (pl.col("search_n_unique_lc") > 1)).cast(pl.Float32).alias("is_fav_lc_in_s"),
        (pl.col("pctr_z_s") / (1.0 + pl.col("abs_pvu").fill_null(1.0))).alias("pctr_z_div_pvu"),
        (pl.col("has_viewed_item") * pl.col("pctr_z_s")).alias("viewed_x_pctr_z"),
        (pl.col("pctr_z_s") - 0.15 * pl.col("log_age_z_s")).alias("pctr_z_minus_age_z"),
    ])

    df = df.with_columns([
        (pl.col("_exp_t05") / (pl.col("_exp_t05").sum().over(s) + eps)).cast(pl.Float32).alias("pctr_softmax_t05"),
        (pl.col("_exp_t10") / (pl.col("_exp_t10").sum().over(s) + eps)).cast(pl.Float32).alias("pctr_softmax_t10"),
        (pl.col("_exp_t20") / (pl.col("_exp_t20").sum().over(s) + eps)).cast(pl.Float32).alias("pctr_softmax_t20"),
    ])

    return df.sort(["search_id", "item_id"])


def add_train_fitted_reference_stats(train_df: pl.DataFrame, test_df: pl.DataFrame):
    """Fit category/location/query/title/item reference tables STRICTLY on train (zero test-batch peeking!).
    - For pCTR category calibration: use strictly historical day (day d-1 for train day d>0, day 0 for d=0; Day 4 for test!).
    - For catalog price/age/historical-pctr tables: 5-day LODO on train, full train Days 0..4 on test!
    """
    eps = 1e-5
    s = "search_id"

    # 1. Strictly historical category pCTR mean/std (in production: yesterday's category stats!)
    cat_day_stats = train_df.group_by(["cat_id", "day"]).agg([
        pl.col("pctr").mean().alias("_cd_pm"),
        pl.col("pctr").std().fill_null(0.05).alias("_cd_ps"),
        pl.col("pctr_logit").mean().alias("_cd_lm"),
        pl.col("pctr_logit").std().fill_null(0.5).alias("_cd_ls"),
    ])
    # Map each train day d -> ref_day = max(d - 1, 0); test -> ref_day = 4 (exact test pCTR regime!)
    tr_ref = train_df.with_columns(pl.max_horizontal(pl.col("day") - 1, pl.lit(0)).alias("_ref_day")).join(
        cat_day_stats.rename({"day": "_ref_day"}), on=["cat_id", "_ref_day"], how="left"
    )
    te_ref = test_df.with_columns(pl.lit(4).cast(pl.Int64).alias("_ref_day")).join(
        cat_day_stats.rename({"day": "_ref_day"}), on=["cat_id", "_ref_day"], how="left"
    )

    def apply_cal(df):
        df = df.with_columns([
            ((pl.col("pctr") - pl.col("_cd_pm")) / (pl.col("_cd_ps") + eps)).cast(pl.Float32).alias("pctr_z_cat_hist"),
            ((pl.col("pctr_logit") - pl.col("_cd_lm")) / (pl.col("_cd_ls") + eps)).cast(pl.Float32).alias("pctr_logit_z_cat_hist"),
        ])
        return df.with_columns([
            pl.col("pctr_z_cat_hist").mean().over(s).cast(pl.Float32).alias("search_pctr_z_cat_hist_mean"),
            pl.col("pctr_z_cat_hist").max().over(s).cast(pl.Float32).alias("search_pctr_z_cat_hist_max"),
        ]).drop(["_ref_day", "_cd_pm", "_cd_ps", "_cd_lm", "_cd_ls"])

    tr_ref = apply_cal(tr_ref)
    te_ref = apply_cal(te_ref)

    # 2. Strictly Train-Only Catalog Reference Stats (5-day LODO on train, full Days 0..4 on test!)
    def join_catalog_stats(src: pl.DataFrame, dst: pl.DataFrame) -> pl.DataFrame:
        cat_agg = src.group_by("cat_id").agg([
            pl.col("log_price").median().alias("_cat_med_lp"),
            pl.col("log_price").std().fill_null(1.0).alias("_cat_std_lp"),
            pl.col("log_age").median().alias("_cat_med_la"),
        ])
        catloc_agg = src.group_by(["cat_id", "loc_id"]).agg(pl.col("log_price").median().alias("_cl_med_lp"))
        q_agg = src.group_by("_query_norm").agg([
            pl.col("log_price").median().alias("_q_med_lp"),
            pl.col("log_age").median().alias("_q_med_la"),
        ])
        t_agg = src.group_by("_title_norm").agg([
            pl.col("log_price").median().alias("_t_med_lp"),
            pl.col("pctr_z_s").mean().alias("title_hist_pctr_z"),
            pl.len().cast(pl.Float32).log1p().alias("title_hist_logcnt"),
        ])
        i_agg = src.group_by("item_id").agg([
            pl.col("pctr_z_s").mean().alias("item_hist_pctr_z"),
            pl.len().cast(pl.Float32).log1p().alias("item_hist_logcnt"),
            pl.col("price").max().alias("_i_max_p"),
        ])

        out = (
            dst.join(cat_agg, on="cat_id", how="left")
            .join(catloc_agg, on=["cat_id", "loc_id"], how="left")
            .join(q_agg, on="_query_norm", how="left")
            .join(t_agg, on="_title_norm", how="left")
            .join(i_agg, on="item_id", how="left")
        )
        out = out.with_columns([
            (pl.col("log_price") - pl.col("_cat_med_lp")).cast(pl.Float32).alias("log_price_vs_cat_med"),
            ((pl.col("log_price") - pl.col("_cat_med_lp")) / (pl.col("_cat_std_lp") + eps)).cast(pl.Float32).alias("log_price_z_cat"),
            (pl.col("log_price") - pl.col("_cl_med_lp")).cast(pl.Float32).alias("log_price_vs_catloc_med"),
            (pl.col("log_price") - pl.col("_q_med_lp")).cast(pl.Float32).alias("log_price_vs_q_med"),
            (pl.col("log_price") - pl.col("_t_med_lp")).cast(pl.Float32).alias("log_price_vs_title_med"),
            (pl.col("log_age") - pl.col("_cat_med_la")).cast(pl.Float32).alias("log_age_vs_cat_med"),
            (pl.col("log_age") - pl.col("_q_med_la")).cast(pl.Float32).alias("log_age_vs_q_med"),
            (pl.col("pctr_z_s") - pl.col("item_hist_pctr_z")).cast(pl.Float32).alias("pctr_z_vs_item_hist"),
            (pl.col("pctr_z_s") - pl.col("title_hist_pctr_z")).cast(pl.Float32).alias("pctr_z_vs_title_hist"),
            pl.col("item_hist_logcnt").fill_null(0.0).cast(pl.Float32),
            pl.col("title_hist_logcnt").fill_null(0.0).cast(pl.Float32),
            ((pl.col("price") - pl.col("_i_max_p")) / (pl.col("_i_max_p") + 1.0)).cast(pl.Float32).alias("item_hist_price_drop"),
        ]).with_columns([
            (pl.col("item_hist_pctr_z").fill_null(0.0) - pl.col("item_hist_pctr_z").fill_null(0.0).mean().over(s)).cast(pl.Float32).alias("item_hist_pz_diff_s"),
            (pl.col("title_hist_pctr_z").fill_null(0.0) - pl.col("title_hist_pctr_z").fill_null(0.0).mean().over(s)).cast(pl.Float32).alias("title_hist_pz_diff_s"),
            (pl.col("log_price_vs_title_med") - pl.col("log_price_vs_title_med").median().over(s)).cast(pl.Float32).alias("lp_vs_title_diff_s"),
            (pl.col("item_hist_logcnt") - pl.col("item_hist_logcnt").median().over(s)).cast(pl.Float32).alias("item_hist_cnt_diff_s"),
            (pl.col("title_hist_logcnt") - pl.col("title_hist_logcnt").median().over(s)).cast(pl.Float32).alias("title_hist_cnt_diff_s"),
        ]).drop(["_cat_med_lp", "_cat_std_lp", "_cat_med_la", "_cl_med_lp", "_q_med_lp", "_q_med_la", "_t_med_lp", "_i_max_p"])
        return out

    # LODO across days 0..4 for train; full train days 0..4 for test!
    tr_parts = []
    for d in range(5):
        src = tr_ref.filter(pl.col("day") != d)
        dst = tr_ref.filter(pl.col("day") == d)
        tr_parts.append(join_catalog_stats(src, dst))
    tr_out = pl.concat(tr_parts).sort(["search_id", "item_id"])
    te_out = join_catalog_stats(tr_ref, te_ref).sort(["search_id", "item_id"])

    return tr_out, te_out


TABULAR_FEATURES = [
    # Core & within-search pCTR + strictly historical category calibration
    "pctr", "pctr_logit", "pctr_z_cat_hist", "pctr_logit_z_cat_hist",
    "search_pctr_z_cat_hist_mean", "search_pctr_z_cat_hist_max",
    "pctr_z_s", "pctr_logit_z_s", "pctr_rank_s", "pctr_rank_pct_s", "pctr_rr_s",
    "pctr_minmax_s", "pctr_ratio_max_s", "pctr_ratio_mean_s", "pctr_share_s",
    "pctr_logit_diff_max_s", "pctr_logit_diff_med_s",
    "pctr_z_diff_max_s", "pctr_z_gap_prev", "pctr_z_gap_next",
    "pctr_z_diff_p90_s", "pctr_z_diff_p75_s",
    "pctr_z_diff_top3", "pctr_z_diff_top5", "pctr_z_diff_top10", "search_pctr_z_skew",
    "pctr_softmax_t05", "pctr_softmax_t10", "pctr_softmax_t20",
    "search_size", "cat_id",
    # Price, Age & Private-vs-Commercial Patterns
    "log_price", "is_price_zero", "is_price_le10",
    "price_round_100", "price_round_500", "price_round_1000", "price_round_5000",
    "price_ends_9", "price_ends_90", "price_ends_99", "price_ends_990",
    "price_n_sig_digits", "price_sig_digit_ratio", "price_sig_dig_diff_s", "price_r500_diff_s",
    "log_price_z_s", "log_price_diff_med_s", "abs_log_price_diff_med_s", "log_price_diff_min_s",
    "price_rank_pct_s", "search_log_price_med", "search_log_price_std", "search_frac_price_zero",
    "log_age", "log_age_z_s", "log_age_diff_med_s", "log_age_diff_min_s", "age_rank_pct_s", "search_log_age_med",
    # Shift-invariant user history (NO raw hours_since_view!)
    "user_known", "user_history_present", "has_viewed_item", "log_uiv",
    "uiv_share_all", "uiv_share_lc", "uiv_share_s", "uiv_diff_max_s", "search_n_viewed_items",
    "item_h_minus_lc_h", "is_exact_last_viewed_lc", "item_h_diff_min_s", "item_h_rank_s",
    "user_logcat_view_share_7d", "lc_views_diff_max_s", "lc_share_diff_max_s",
    "lc_h_diff_min_s", "search_n_unique_lc", "is_fav_lc_in_s",
    "price_vs_user_logcat_median_7d", "abs_pvu", "abs_pvu_z_s", "abs_pvu_diff_min_s",
    "abs_pvu_rank_pct_s", "pvu_pos", "pvu_neg", "user_lc_med_vs_search_med",
    # Within-search interactions & dup count
    "pctr_z_div_pvu", "viewed_x_pctr_z", "pctr_z_minus_age_z", "title_dup_in_search",
    # Strictly train-only historical catalog reference stats
    "log_price_vs_cat_med", "log_price_z_cat", "log_price_vs_catloc_med",
    "log_price_vs_q_med", "log_price_vs_title_med", "lp_vs_title_diff_s",
    "log_age_vs_cat_med", "log_age_vs_q_med",
    "item_hist_pctr_z", "title_hist_pctr_z", "pctr_z_vs_item_hist", "pctr_z_vs_title_hist",
    "item_hist_pz_diff_s", "title_hist_pz_diff_s",
    "item_hist_logcnt", "title_hist_logcnt", "item_hist_cnt_diff_s", "title_hist_cnt_diff_s",
    "item_hist_price_drop",
]


def main():
    t0 = time.time()
    train = pl.read_parquet(WORK_DIR / "train_raw.parquet").sort(["search_id", "item_id"])
    test = pl.read_parquet(WORK_DIR / "test_raw.parquet").sort(["search_id", "item_id"])

    tr_s = add_single_search_features(train)
    te_s = add_single_search_features(test)
    tr_out, te_out = add_train_fitted_reference_stats(tr_s, te_s)

    tr_out.select(["search_id", "item_id", "day", "target"] + TABULAR_FEATURES).write_parquet(WORK_DIR / "train_online_tab.parquet")
    te_out.select(["search_id", "item_id", "day"] + TABULAR_FEATURES).write_parquet(WORK_DIR / "test_online_tab.parquet")
    print(f"Built {len(TABULAR_FEATURES)} strictly online tabular features in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
