# -*- coding: utf-8 -*-
"""Top-N long portfolio from the combined score, vs an equal-weight benchmark.

Each month we rank every stock by the model's out-of-sample score, hold the top
TOP_N equal-weight, and take the following month's return. The benchmark is the
equal-weight universe. All returns are forward (next-month), so there is no
look-ahead: at each month-end we only use information available at that date.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

import config
from data import loader
from factors import compute


def metrics(monthly: pd.Series, periods_per_year: int = 12) -> dict[str, float]:
    r = monthly.dropna()
    if len(r) == 0:
        return {}
    cagr = (1 + r).prod() ** (periods_per_year / len(r)) - 1
    vol = r.std() * np.sqrt(periods_per_year)
    cum = (1 + r).cumprod()
    dd = cum / cum.cummax() - 1
    return {
        "CAGR": cagr,
        "ann_vol": vol,
        "Sharpe": cagr / vol if vol > 0 else np.nan,
        "max_drawdown": dd.min(),
        "months": len(r),
    }


def turnover(selection: dict) -> float:
    """Mean share of names replaced month-over-month (higher = more trading cost)."""
    dates = sorted(selection)
    tos = []
    for i in range(1, len(dates)):
        prev, cur = selection[dates[i - 1]], selection[dates[i]]
        tos.append(1.0 - len(prev & cur) / max(len(prev), 1))
    return float(np.mean(tos)) if tos else np.nan


def main() -> None:
    close = loader.load_close()
    pred = pd.read_csv(config.ROOT / "models" / "pred_test.csv",
                       index_col=0, parse_dates=True)
    pred.index = pd.to_datetime(pred.index)

    fwd_me = compute.month_end(compute.forward_returns(close, 21))

    dates = pred.index.intersection(fwd_me.index)
    cols = pred.columns.intersection(fwd_me.columns)
    pred = pred.loc[dates, cols]
    fwd_me = fwd_me.loc[dates, cols]

    top_n = config.TOP_N
    rows, selection = [], {}
    for d in dates:
        p = pred.loc[d].dropna()
        if len(p) < top_n:
            continue
        sel = set(p.nlargest(top_n).index)
        selection[d] = sel
        rows.append((d, fwd_me.loc[d, list(sel)].mean(), fwd_me.loc[d].mean()))

    res = pd.DataFrame(rows, columns=["date", "portfolio", "benchmark"]).set_index("date")

    mp, mb = metrics(res["portfolio"]), metrics(res["benchmark"])
    to = turnover(selection)

    print("=" * 62)
    print(f"Top-{top_n} long portfolio vs equal-weight universe "
          f"({res.index.min():%Y-%m} .. {res.index.max():%Y-%m})")
    print("=" * 62)
    print(f"{'':<16} {'Portfolio':>12} {'Benchmark':>12}")
    print("-" * 62)
    for k in ["CAGR", "ann_vol", "Sharpe", "max_drawdown"]:
        print(f"{k:<16} {mp.get(k, np.nan):>12.2%} {mb.get(k, np.nan):>12.2%}")
    print("-" * 62)
    print(f"excess CAGR     {mp['CAGR'] - mb['CAGR']:>12.2%}")
    print(f"monthly turnover {to:>12.1%}")

    # save the return series for plotting / reproducibility
    out = config.ROOT / "backtest" / "returns.csv"
    res.to_csv(out)
    print("\nsaved ->", out)


if __name__ == "__main__":
    main()
