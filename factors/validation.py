# -*- coding: utf-8 -*-
"""Single-factor validation: Rank IC / ICIR + quintile (stratified) backtest.

For each factor we report two things:
  * Rank IC — cross-sectional Spearman correlation between the factor and the
    next-month return, averaged over time (IC mean, ICIR = mean/std, and the
    fraction of months with positive IC).
  * Quintile spread — sort stocks into 5 buckets by the factor each month, hold
    them for one month, and compound each bucket. A monotonic spread (top
    quintile beating bottom) is the classic "the factor matters" evidence.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from data import loader
from factors import compute

NQ = 5


def rank_ic(factor: pd.DataFrame, fwd_ret: pd.DataFrame) -> pd.Series:
    """Monthly cross-sectional Spearman IC (date-indexed Series)."""
    return factor.corrwith(fwd_ret, axis=1, method="spearman")


def ic_summary(ic: pd.Series) -> dict[str, float]:
    ic = ic.dropna()
    return {
        "IC_mean": ic.mean(),
        "ICIR": ic.mean() / ic.std() if ic.std() > 0 else np.nan,
        "IC_pos_rate": (ic > 0).mean(),
        "months": len(ic),
    }


def _row_quantile(row: pd.Series, nq: int) -> pd.Series:
    try:
        return pd.qcut(row.rank(method="first"), nq, labels=False, duplicates="drop")
    except ValueError:
        return pd.Series(np.nan, index=row.index)


def quantile_returns(factor_me: pd.DataFrame, fwd_me: pd.DataFrame,
                     nq: int = NQ) -> pd.DataFrame:
    """Equal-weight monthly return of each factor bucket (columns = bucket)."""
    q = factor_me.apply(lambda r: _row_quantile(r, nq), axis=1)
    monthly = {}
    for b in range(nq):
        monthly[b + 1] = fwd_me.where(q == b).mean(axis=1)
    return pd.DataFrame(monthly)


def main() -> None:
    close = loader.load_close()
    volume = loader.load_volume()
    factors = compute.compute_factors(close, volume)
    fwd = compute.forward_returns(close, 21)

    fwd_me = compute.month_end(fwd)

    print("=" * 78)
    print(f"Universe: {close.shape[1]} tickers, {close.index.min():%Y-%m-%d} .. "
          f"{close.index.max():%Y-%m-%d}")
    print("=" * 78)
    print(f"\n{'factor':<16} {'IC_mean':>9} {'ICIR':>7} {'IC>0%':>7} {'months':>7}")
    print("-" * 54)

    q_accum = {}
    for name, f in factors.items():
        f_me = compute.month_end(f)
        ic = rank_ic(f_me, fwd_me)
        s = ic_summary(ic)
        print(f"{name:<16} {s['IC_mean']:>9.4f} {s['ICIR']:>7.2f} "
              f"{s['IC_pos_rate']:>7.1%} {s['months']:>7.0f}")

        qr = quantile_returns(f_me, fwd_me)
        q_accum[name] = (1.0 + qr).cumprod()

    # Quintile spread summary
    print("\nCumulative return by quintile (1 = lowest factor value, 5 = highest):")
    print("-" * 78)
    for name, cum in q_accum.items():
        final = cum.iloc[-1]           # final cumulative return per bucket
        top, bot = final[NQ], final[1]
        spread = top / bot - 1.0
        print(f"{name:<16} Q1={final[1]:>6.2f}  Q5={final[NQ]:>6.2f}  "
              f"long-short={spread:>+8.1%}")


if __name__ == "__main__":
    main()
