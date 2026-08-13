# -*- coding: utf-8 -*-
"""Global config for the US equity multi-factor project.

The whole pipeline is market-agnostic by design: swap the data adapter in
`data/` and the factor engine / backtest / ML layers run unchanged. This repo
is validated on US equities (S&P 500) via yfinance; an A-share adapter
(tushare/akshare) can drop into the same `load_prices` interface.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
CACHE_DIR = DATA_DIR / "cache"

# Backtest window (daily). 10 years is enough to span several factor regimes.
START = "2016-01-01"
END = "2025-12-31"

# Universe = S&P 1500 composite (S&P 500 large + S&P 400 mid + S&P 600 small).
# Factor effects (momentum/reversal/size/vol) concentrate in the mid/small
# segment, which an S&P 500-only universe misses. All three lists come from
# Wikipedia, same scraper.
# CAVEAT: using today's lists introduces survivorship bias; see README. A
# point-in-time universe is a documented TODO.
UNIVERSE_URLS = [
    "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",  # large
    "https://en.wikipedia.org/wiki/List_of_S%26P_400_companies",  # mid
    "https://en.wikipedia.org/wiki/List_of_S%26P_600_companies",  # small
]

# Portfolio construction
TOP_N = 50            # hold top-N names after ranking
REBALANCE = "M"       # monthly rebalance (month-end)

# Walk-forward split for the ML stage: train through TRAIN_END, test after.
TRAIN_END = "2020-12-31"

# Return winsorization bound. Raw close has split discontinuities (akshare's
# qfq adjustment is unreliable for US stocks), so daily returns are clipped to
# +/-RET_CLIP and prices reconstructed. This removes split artifacts (2:1 = -50%,
# 3:2 = -33%) while keeping genuine daily moves.
RET_CLIP = 0.25
