"""End-to-end 100% strictly online-servable pipeline runner:
data/*.csv.gz -> strictly train-fitted & single-search FE -> 6x5-fold ensemble -> submission-top10.txt.
"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent

STEPS = [
    ("0. Prepare Parquet caches & 5-fold Stratified-by-Day GroupKFold split", "prepare_data.py"),
    ("1. Strictly Online Tabular, Shift-Invariant User & Historical Reference Features", "fe_online_tabular.py"),
    ("2. Strictly Train-Fitted NLP, TF-IDF, BM25, 64-dim SVD & Single-Search Title-kNN", "fe_online_text.py"),
    ("3. Strictly 5-Day LODO Ridge Text Stackers & Bayesian Target Encodings", "fe_online_oof.py"),
    ("4. Train 6 Diverse 5-Fold GBDT Families (CatBoost GPU + XGBoost CUDA + LightGBM)", "train_online_models.py"),
    ("5. Build Strictly OOF-Verified Within-Search Z-Score Ensemble & Pack Submission", "make_submission.py"),
]


def main():
    t_total = time.time()
    for title, script in STEPS:
        print(f"\n{'=' * 74}\n{title} ({script})\n{'=' * 74}", flush=True)
        t0 = time.time()
        subprocess.run([sys.executable, "-u", str(ROOT / script)], check=True)
        print(f"Completed {script} in {time.time() - t0:.1f}s", flush=True)
    print(f"\nFull strictly online pipeline finished in {(time.time() - t_total) / 60:.1f} min!")


if __name__ == "__main__":
    main()
