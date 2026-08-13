# -*- coding: utf-8 -*-
"""Download S&P 1500 constituents + daily adjusted prices and cache to CSV.

Data source: akshare (Sina) — reachable from mainland China, unlike yfinance.
Keeps the ticker's dot notation (BRK.B) that both Wikipedia and akshare expect.

Usage:
    python data/download.py             # full universe
    python data/download.py --limit 20  # quick smoke test
"""
import io
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import akshare as ak
import pandas as pd
import requests

import config


def get_universe_symbols() -> list[str]:
    """Scrape the S&P 1500 composite (500 + 400 + 600) from Wikipedia, deduped."""
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    syms: list[str] = []
    for url in config.UNIVERSE_URLS:
        r = requests.get(url, headers=headers, timeout=30)
        r.raise_for_status()
        tables = pd.read_html(io.StringIO(r.text))
        syms.extend(tables[0]["Symbol"].astype(str).tolist())
    seen = set()
    out = []
    for s in syms:
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


def download_one(sym: str) -> pd.DataFrame:
    """Daily OHLCV for one ticker (raw, unadjusted close). Index = date.

    We deliberately fetch RAW close (adjust=""), not akshare's qfq: the qfq
    forward-adjustment is unreliable for US stocks and injects hundreds of fake
    >30% daily moves. Split adjustment is done ourselves in loader.load_close().
    """
    df = ak.stock_us_daily(symbol=sym, adjust="")
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date")
    return df[["open", "high", "low", "close", "volume"]]


def main() -> None:
    limit = None
    if "--limit" in sys.argv:
        limit = int(sys.argv[sys.argv.index("--limit") + 1])

    config.CACHE_DIR.mkdir(parents=True, exist_ok=True)

    print("Fetching S&P 1500 symbols ...", flush=True)
    syms = get_universe_symbols()
    if limit:
        syms = syms[:limit]
    print(f"{len(syms)} symbols", flush=True)

    closes, volumes, failures = {}, {}, []
    t0 = time.time()
    for i, sym in enumerate(syms, 1):
        try:
            df = download_one(sym)
            closes[sym] = df["close"]
            volumes[sym] = df["volume"]
        except Exception as e:  # noqa: BLE001
            failures.append((sym, str(e)[:60]))
        if i % 25 == 0 or i == len(syms):
            el = time.time() - t0
            print(f"  {i}/{len(syms)} done in {el:.0f}s (fail={len(failures)})", flush=True)
        time.sleep(0.2)

    close = pd.DataFrame(closes).sort_index().loc[config.START:config.END]
    volume = pd.DataFrame(volumes).sort_index().loc[config.START:config.END]
    close = close.dropna(axis=1, how="all")
    volume = volume.dropna(axis=1, how="all")

    close.to_csv(config.CACHE_DIR / "close.csv")
    volume.to_csv(config.CACHE_DIR / "volume.csv")
    pd.Series(sorted(close.columns), name="Symbol").to_csv(
        config.CACHE_DIR / "symbols.csv", index=False)

    if failures:
        pd.DataFrame(failures, columns=["Symbol", "error"]).to_csv(
            config.CACHE_DIR / "failed.csv", index=False)

    print(f"close: {close.shape[0]} days x {close.shape[1]} tickers; "
          f"{len(failures)} failed", flush=True)
    print("saved ->", config.CACHE_DIR, flush=True)


if __name__ == "__main__":
    main()
