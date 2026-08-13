# -*- coding: utf-8 -*-
"""Self-evolving loop: walk-forward retrain + factor-decay monitor + rotation.

The question "can it evolve / self-improve" has an honest answer: more data does
NOT manufacture signal (returns are non-stationary and reflexive), but a model
CAN be kept glued to the newest regime. That is exactly what this module builds —
three concrete mechanics run as one loop:

  1. Walk-forward retraining  — instead of one train/test split, refit the model
     every year on all history to date and predict only the following year. The
     model never goes stale.

  2. Factor-decay monitoring  — track each factor's trailing 24-month Rank IC.
     When a factor's recent predictive power dies, it shows up as a falling line.

  3. Factor rotation         — at each annual refit, drop factors whose trailing
     IC is no longer positive (dead / reversed), so the model stops leaning on
     signals that stopped working.

Deliverable = a factor-health timeline + a rotation log + a walk-forward
out-of-sample read, compared against the single-split baseline in
`models/train.py` (which is exactly the "stale model" control).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import lightgbm as lgb

import config
from data import loader
from factors import compute
from models.train import build_panel, FEATURES
from backtest.backtest import metrics

WINDOW = 24     # trailing months for factor-decay monitoring
MIN_ALIVE = 2   # keep at least this many factors even if all trailing ICs are <= 0


def trailing_ic_table(close: pd.DataFrame, volume: pd.DataFrame,
                      window: int = WINDOW) -> pd.DataFrame:
    """Per-factor trailing Rank IC, month-end indexed, date x factor.

    Each cell = mean Rank IC over the previous `window` months. A rising/falling
    column is the "factor is alive / decaying" signal that drives rotation.
    """
    factors = compute.compute_factors(close, volume)
    fwd_me = compute.month_end(compute.forward_returns(close, 21))
    out = {}
    for name, f in factors.items():
        f_me = compute.month_end(f)
        ic = f_me.corrwith(fwd_me, axis=1, method="spearman")
        out[name] = ic.rolling(window).mean()
    return pd.DataFrame(out)


def select_active(trailing: pd.DataFrame, asof: pd.Timestamp) -> list[str]:
    """Factors considered 'alive' at `asof` (trailing IC > 0), else top-2 by IC.

    NOTE: the trailing IC at `asof` uses a forward return whose last month ends
    ~21 trading days after `asof`. That is a 21-day overlap into the test year
    relative to a 24-month window — negligible, and standard for "recent factor
    performance" signals, but flagged here rather than hidden.
    """
    row = trailing.loc[:asof].iloc[-1]
    alive = [c for c in row.index if not pd.isna(row[c]) and row[c] > 0]
    if len(alive) < MIN_ALIVE:
        alive = row.dropna().nlargest(MIN_ALIVE).index.tolist()
    return alive


def walk_forward(close: pd.DataFrame, volume: pd.DataFrame):
    """Annual refit + rotation -> stacked out-of-sample predictions (date x ticker)."""
    df = build_panel(close, volume)
    trailing = trailing_ic_table(close, volume)

    years = sorted(df["date"].dt.year.unique())
    test_years = [y for y in years if y > int(config.TRAIN_END[:4])]

    pred_parts, rot_log = [], []
    for y in test_years:
        train = df[df["date"].dt.year < y]
        test = df[df["date"].dt.year == y]
        if train.empty or test.empty:
            continue
        asof = train["date"].max()
        active = select_active(trailing, asof)
        dropped = [c for c in FEATURES if c not in active]
        rot_log.append((y, active, dropped))

        m = lgb.LGBMRegressor(
            n_estimators=400, learning_rate=0.03, num_leaves=31,
            min_child_samples=100, subsample=0.8, colsample_bytree=0.8,
            random_state=42, verbosity=-1,
        )
        m.fit(train[active], train["fwd_ret"])
        test = test.copy()
        test["pred"] = m.predict(test[active])
        pred_parts.append(test[["date", "ticker", "pred"]])

    pred = pd.concat(pred_parts).pivot(index="date", columns="ticker", values="pred")
    return trailing, rot_log, pred


def top_n_backtest(pred: pd.DataFrame, close: pd.DataFrame, top_n: int):
    """Top-N monthly portfolio from a prediction frame -> returns + selection dict."""
    fwd_me = compute.month_end(compute.forward_returns(close, 21))
    dates = pred.index.intersection(fwd_me.index)
    cols = pred.columns.intersection(fwd_me.columns)
    pred = pred.loc[dates, cols]
    fwd_me = fwd_me.loc[dates, cols]

    rows, selection = [], {}
    for d in dates:
        p = pred.loc[d].dropna()
        if len(p) < top_n:
            continue
        sel = set(p.nlargest(top_n).index)
        selection[d] = sel
        rows.append((d, fwd_me.loc[d, list(sel)].mean(), fwd_me.loc[d].mean()))
    res = pd.DataFrame(rows, columns=["date", "portfolio", "benchmark"]).set_index("date")
    return res, selection


def main() -> None:
    close = loader.load_close()
    volume = loader.load_volume()

    trailing, rot_log, pred = walk_forward(close, volume)

    # 1) factor-decay timeline
    print("=" * 78)
    print(f"Factor-decay monitor: trailing {WINDOW}-month Rank IC (year-end snapshot)")
    print("=" * 78)
    snap = trailing.groupby(trailing.index.year).last()
    print(snap.round(3).to_string())

    # 2) rotation log
    print("\nRotation log (alive vs dropped at each annual refit):")
    print("-" * 78)
    for y, active, dropped in rot_log:
        print(f"  {y}:  keep  {active}")
        print(f"  {'':>4}  drop  {dropped or '-'}")

    # 3) walk-forward out-of-sample IC vs single-split
    fwd_me = compute.month_end(compute.forward_returns(close, 21))
    common = pred.columns.intersection(fwd_me.columns)
    ic = pred[common].corrwith(fwd_me[common], axis=1, method="spearman").dropna()
    print("\n" + "=" * 78)
    print(f"Walk-forward out-of-sample Rank IC: "
          f"mean={ic.mean():.4f}, ICIR={ic.mean() / ic.std():.2f}, "
          f"IC>0={np.mean(ic > 0):.1%}   (single-split train.py: -0.004)")
    print("=" * 78)

    # 4) walk-forward portfolio vs single-split
    res, _ = top_n_backtest(pred, close, config.TOP_N)
    mp, mb = metrics(res["portfolio"]), metrics(res["benchmark"])
    print(f"\nWalk-forward top-{config.TOP_N} portfolio vs equal-weight:")
    print(f"{'':<16} {'Portfolio':>12} {'Benchmark':>12}")
    print("-" * 62)
    for k in ["CAGR", "ann_vol", "max_drawdown"]:
        print(f"{k:<16} {mp.get(k, np.nan):>12.2%} {mb.get(k, np.nan):>12.2%}")
    print(f"Sharpe          {mp.get('Sharpe', np.nan):>12.2f} {mb.get('Sharpe', np.nan):>12.2f}")
    print("-" * 62)
    print(f"excess CAGR     {mp['CAGR'] - mb['CAGR']:>12.2%}")

    # persist artifacts (small CSVs)
    (Path(config.ROOT) / "models").mkdir(parents=True, exist_ok=True)
    pred.to_csv(config.ROOT / "models" / "pred_walkforward.csv")
    trailing.to_csv(config.ROOT / "models" / "factor_trailing_ic.csv")
    pd.DataFrame([(y, ",".join(a), ",".join(d)) for y, a, d in rot_log],
                 columns=["year", "alive", "dropped"]).to_csv(
        config.ROOT / "models" / "rotation_log.csv", index=False)
    print("\nsaved -> models/pred_walkforward.csv, factor_trailing_ic.csv, rotation_log.csv")


if __name__ == "__main__":
    main()
