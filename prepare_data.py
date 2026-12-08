"""Step 0: Load raw CSV.GZ files, encode categorical IDs, create deterministic 5-fold
Stratified-by-Day GroupKFold split (grouped by search_id), and cache Parquet files.
"""
import time
import numpy as np
import polars as pl
from config import DATA_DIR, WORK_DIR

SCHEMA_OVERRIDES = {
    "search_id": pl.String,
    "item_id": pl.String,
    "category": pl.String,
    "location_id": pl.String,
    "query": pl.String,
    "title": pl.String,
    "user_item_hours_since_view": pl.Float64,
    "user_logcat_hours_since_view": pl.Float64,
    "user_logcat_view_share_7d": pl.Float64,
    "price_vs_user_logcat_median_7d": pl.Float64,
    "user_logcat_median_view_price_7d": pl.Float64,
}


def make_5fold_split(df: pl.DataFrame, seed: int = 42) -> np.ndarray:
    """Deterministic 5-fold Stratified-by-Day GroupKFold (grouped by search_id).
    Every fold holds out 20% of searches from each day (0..4).
    """
    s_day = df.group_by("search_id").agg(pl.col("day").first().alias("day")).sort("search_id")
    rng = np.random.default_rng(seed)
    sid_to_fold = {}
    for d in sorted(s_day["day"].unique().to_list()):
        sids = s_day.filter(pl.col("day") == d)["search_id"].to_numpy()
        perm = rng.permutation(len(sids))
        for rank, idx in enumerate(perm):
            sid_to_fold[sids[idx]] = rank % 5
    fold_df = pl.DataFrame({"search_id": list(sid_to_fold.keys()), "fold": list(sid_to_fold.values())})
    return df.select("search_id").join(fold_df, on="search_id", how="left")["fold"].to_numpy().astype(np.int8)


def main():
    t0 = time.time()
    train = pl.read_csv(DATA_DIR / "train.csv.gz", infer_schema_length=50000, schema_overrides=SCHEMA_OVERRIDES)
    test = pl.read_csv(DATA_DIR / "test.csv.gz", infer_schema_length=50000, schema_overrides=SCHEMA_OVERRIDES)

    cats = sorted(set(train["category"].unique().to_list()) | set(test["category"].unique().to_list()))
    cat_map = {c: i for i, c in enumerate(cats)}
    locs = sorted(set(train["location_id"].unique().to_list()) | set(test["location_id"].unique().to_list()))
    loc_map = {c: i for i, c in enumerate(locs)}

    train = train.with_columns([
        pl.col("category").replace_strict(cat_map, default=-1).cast(pl.Int32).alias("cat_id"),
        pl.col("location_id").replace_strict(loc_map, default=-1).cast(pl.Int32).alias("loc_id"),
    ]).sort(["search_id", "item_id"])

    test = test.with_columns([
        pl.col("category").replace_strict(cat_map, default=-1).cast(pl.Int32).alias("cat_id"),
        pl.col("location_id").replace_strict(loc_map, default=-1).cast(pl.Int32).alias("loc_id"),
    ]).sort(["search_id", "item_id"])

    train.write_parquet(WORK_DIR / "train_raw.parquet")
    test.write_parquet(WORK_DIR / "test_raw.parquet")

    folds = make_5fold_split(train, seed=42)
    np.save(WORK_DIR / "folds_5f.npy", folds)
    print(f"Prepared train={train.shape}, test={test.shape}, folds={folds.shape} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
