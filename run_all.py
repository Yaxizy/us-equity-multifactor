# -*- coding: utf-8 -*-
"""One-command reproduction: validate factors -> train model -> backtest.

    python run_all.py

Requires cached data (run `python data/download.py` first).
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

STEPS = [
    ("factor validation (Rank IC + quintiles)", "factors/validation.py"),
    ("model training (LightGBM cross-sectional)", "models/train.py"),
    ("backtest (Top-N vs benchmark)", "backtest/backtest.py"),
]


def main() -> int:
    for label, script in STEPS:
        print(f"\n{'#' * 70}\n# {label}\n{'#' * 70}")
        r = subprocess.run([sys.executable, str(ROOT / script)], cwd=ROOT)
        if r.returncode != 0:
            print(f"\nFAILED: {script}")
            return r.returncode
    print("\nAll steps completed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
