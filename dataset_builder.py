"""Unified feature assembler for the 100% strictly online-servable (single-search) pipeline."""
import time
import polars as pl
from config import WORK_DIR


def add_cross_modal_interactions(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns([
        (pl.col("pctr_z_s") * pl.col("word_tfidf_cos")).cast(pl.Float32).alias("pctr_z_x_word_cos"),
        (pl.col("pctr_z_s") * pl.col("char_tfidf_cos")).cast(pl.Float32).alias("pctr_z_x_char_cos"),
        (pl.col("pctr_z_s") * pl.col("tok_prec_s4")).cast(pl.Float32).alias("pctr_z_x_tok_prec_s4"),
        (pl.col("pctr_z_s") + 0.30 * pl.col("word_tfidf_cos_z_s")).cast(pl.Float32).alias("pctr_z_plus_word_z"),
        (pl.col("pctr_z_s") + 0.30 * pl.col("title_top5_sim_z_s")).cast(pl.Float32).alias("pctr_z_plus_top5_z"),
        (pl.col("pctr_z_s") + 0.35 * pl.col("tok_prec_s4_z_s")).cast(pl.Float32).alias("pctr_z_plus_tok_prec_z"),
        (pl.col("pctr_z_s") + 0.35 * pl.col("bm25_s_z_s")).cast(pl.Float32).alias("pctr_z_plus_bm25_z"),
        (pl.col("pctr_z_s") + 0.30 * pl.col("svd_qt_cos_z_s")).cast(pl.Float32).alias("pctr_z_plus_svd_z"),
        (pl.col("pctr_z_s") + 0.35 * pl.col("idf_f1_z_s")).cast(pl.Float32).alias("pctr_z_plus_idf_f1_z"),
        (pl.col("pctr_z_s") + 0.50 * pl.col("oof_txt_resid_z_s")).cast(pl.Float32).alias("pctr_z_plus_txt_resid_z"),
        (pl.col("oof_txt_resid_z_s") / (1.0 + pl.col("abs_pvu").fill_null(1.0))).cast(pl.Float32).alias("txt_resid_div_pvu"),
        (pl.col("word_tfidf_cos") / (1.0 + pl.col("abs_pvu").fill_null(1.0))).cast(pl.Float32).alias("word_cos_div_pvu"),
        (pl.col("pctr_rank_pct_s") - pl.col("word_tfidf_cos_rk_s")).cast(pl.Float32).alias("rk_diff_pctr_word"),
        (pl.col("pctr_rank_pct_s") - pl.col("oof_txt_resid_rk_s")).cast(pl.Float32).alias("rk_diff_pctr_txt_resid"),
        (pl.col("pctr_rank_pct_s") - pl.col("abs_pvu_rank_pct_s").fill_null(0.5)).cast(pl.Float32).alias("rk_diff_pctr_pvu"),
    ])


def load_online_dataset():
    """Join strictly online tabular + text + LODO OOF features + cross-modal interactions."""
    t0 = time.time()
    tr_tab = pl.read_parquet(WORK_DIR / "train_online_tab.parquet").sort(["search_id", "item_id"])
    tr_txt = pl.read_parquet(WORK_DIR / "train_online_text.parquet").sort(["search_id", "item_id"])
    tr_oof = pl.read_parquet(WORK_DIR / "train_online_oof.parquet").sort(["search_id", "item_id"])
    assert (tr_tab["search_id"] == tr_txt["search_id"]).all() and (tr_tab["item_id"] == tr_txt["item_id"]).all()
    assert (tr_tab["search_id"] == tr_oof["search_id"]).all() and (tr_tab["item_id"] == tr_oof["item_id"]).all()

    train_df = add_cross_modal_interactions(
        pl.concat([tr_tab, tr_txt.drop(["search_id", "item_id"]), tr_oof.drop(["search_id", "item_id"])], how="horizontal")
    )

    te_tab = pl.read_parquet(WORK_DIR / "test_online_tab.parquet").sort(["search_id", "item_id"])
    te_txt = pl.read_parquet(WORK_DIR / "test_online_text.parquet").sort(["search_id", "item_id"])
    te_oof = pl.read_parquet(WORK_DIR / "test_online_oof.parquet").sort(["search_id", "item_id"])
    assert (te_tab["search_id"] == te_txt["search_id"]).all() and (te_tab["item_id"] == te_txt["item_id"]).all()
    assert (te_tab["search_id"] == te_oof["search_id"]).all() and (te_tab["item_id"] == te_oof["item_id"]).all()

    test_df = add_cross_modal_interactions(
        pl.concat([te_tab, te_txt.drop(["search_id", "item_id"]), te_oof.drop(["search_id", "item_id"])], how="horizontal")
    )

    meta_cols = {"search_id", "item_id", "day", "target"}
    feat_cols = [c for c in train_df.columns if c not in meta_cols]
    print(f"Assembled online dataset: train={train_df.shape}, test={test_df.shape}, n_feats={len(feat_cols)} in {time.time() - t0:.1f}s")
    return train_df, test_df, feat_cols
