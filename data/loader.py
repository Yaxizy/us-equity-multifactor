# -*- coding: utf-8 -*-
"""Reload cached price data into wide DataFrames (date x ticker).

This is the market-agnostic seam: everything downstream consumes `load_close()`
/ `load_volume()`, so swapping the downloader (US akshare -> A-share akshare)
only touches `download.py`, never the factor/backtest/model layers.
"""
import pandas as pd

import config


def load_close() -> pd.DataFrame:
    """Split-adjusted close, wide (index=date, columns=ticker).

    The cached CSV holds RAW close (akshare's qfq is broken for US stocks). We
    rebuild a split-adjusted series here by winsorizing daily returns at
    config.RET_CLIP and compounding: a 2:1 split's -50% becomes -25%, so the
    reconstructed price is smooth across splits. Ratios/returns of this series
    are what all factors and the forward-return label consume.
    """
    df = pd.read_csv(config.CACHE_DIR / "close.csv", index_col=0, parse_dates=True)
    df.index = pd.to_datetime(df.index)
    ret = df.pct_change().clip(-config.RET_CLIP, config.RET_CLIP).fillna(0.0)
    return (1.0 + ret).cumprod()


def load_volume() -> pd.DataFrame:
    """Share volume, wide (index=date, columns=ticker)."""
    df = pd.read_csv(config.CACHE_DIR / "volume.csv", index_col=0, parse_dates=True)
    df.index = pd.to_datetime(df.index)
    return df


def load_symbols() -> list[str]:
    """Tickers that downloaded successfully (sorted)."""
    return pd.read_csv(config.CACHE_DIR / "symbols.csv")["Symbol"].astype(str).tolist()
