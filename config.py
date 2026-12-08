"""Centralized path configuration (relative to repository root; override via env vars)."""
import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("DATA_DIR", ROOT_DIR / "data"))
WORK_DIR = Path(os.environ.get("WORK_DIR", ROOT_DIR / "work"))
OOF_DIR = WORK_DIR / "oof_5f"
TEST_DIR = WORK_DIR / "test_5f"
SUB_DIR = Path(os.environ.get("SUB_DIR", ROOT_DIR / "submissions"))

for _d in (WORK_DIR, OOF_DIR, TEST_DIR, SUB_DIR):
    _d.mkdir(parents=True, exist_ok=True)
