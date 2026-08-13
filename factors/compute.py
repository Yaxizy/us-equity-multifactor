# -*- coding: utf-8 -*-
"""Price/volume-based factor engine (market-agnostic, validated on US equities).

Every factor here is computed from adjusted close + volume only, so it needs no
fundamental data feed. These are the "time-series" half of the project: momentum,
reversal, volatility and trend are all sequential signals extracted from price
history; the ML stage later combines them cross-sectionally into a single score.
"""
import pandas as pd


def compute_factors(close: pd.DataFrame, volume: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Return {name: DataFrame(date x ticker)} of raw factor values.

    Signs are left raw where economics isn't obvious (reversal, volatility);
    `validation.py` establishes each factor's actual direction via Rank IC.
    """
    ret = close.pct_change()
    out: dict[str, pd.DataFrame] = {}

    # 1) 12-1 momentum: trailing 12m return, skipping the most recent month
    out["momentum_12_1"] = close.shift(21) / close.shift(252) - 1.0

    # 2) short-term reversal: the most recent 1-month return
    out["reversal_1m"] = close / close.shift(21) - 1.0

    # 3) realized volatility over 60 days (raw; low-vol expected to earn a premium)
    out["volatility_60d"] = ret.rolling(60).std()

    # 4) trend: price vs 120-day simple moving average
    out["trend_ma_120"] = close / close.rolling(120).mean() - 1.0

    # 5) Amihud illiquidity: 60d mean of |daily return| / share-volume
    vol_positive = volume.where(volume > 0)
    illiq = (ret.abs() / vol_positive).rolling(60).mean()
    out["illiquidity_60d"] = illiq

    return out


def forward_returns(close: pd.DataFrame, horizon: int = 21) -> pd.DataFrame:
    """Forward `horizon`-trading-day return, aligned to the observation date.

    `fwd[t] = close[t+horizon]/close[t] - 1`. At a month-end factor date t this
    is the return over the *following* month — no look-ahead.
    """
    return close.shift(-horizon) / close - 1.0


def month_end(f: pd.DataFrame) -> pd.DataFrame:
    """Collapse a daily factor frame to month-end cross-sections."""
    return f.resample("ME").last()
