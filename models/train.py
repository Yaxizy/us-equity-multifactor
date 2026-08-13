# -*- coding: utf-8 -*-
"""LightGBM cross-sectional scoring: combine factors into a forward-return score.

The model learns the (nonlinear) combination of factors that best predicts the
next-month cross-sectional return. Trained strictly on TRAIN_END and earlier,
evaluated out-of-sample on the later period — no look-ahead.

Every feature is cross-sectionally z-scored per date, which removes the
market-wide time component and lets the model focus on *relative* ranking.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import lightgbm as lgb

import config
from data import loader
from factors import compute

FEATURES = ["momentum_12_1", "reversal_1m", "volatility_60d",
            "trend_ma_120", "illiquidity_60d"]


def build_panel(close: pd.DataFrame, volume: pd.DataFrame) -> pd.DataFrame:
    """Stack month-end cross-sections into a long DataFrame (feature cols + label)."""
    factors = compute.compute_factors(close, volume)
    fwd_me = compute.month_end(compute.forward_returns(close, 21))

    cols = []
    for name, f in factors.items():
        f_me = compute.month_end(f)
        # cross-sectional z-score (demean + scale across stocks, per date)
        f_z = f_me.sub(f_me.mean(axis=1), axis=0).div(f_me.std(axis=1), axis=0)
        cols.append(f_z.stack().rename(name))

    X = pd.concat(cols, axis=1)
    y = fwd_me.stack().rename("fwd_ret")
    df = X.join(y).dropna()
    df.index.names = ["date", "ticker"]
    return df.reset_index()


def main() -> None:
    close = loader.load_close()
    volume = loader.load_volume()
    df = build_panel(close, volume)

    train = df[df["date"] <= config.TRAIN_END]
    test = df[df["date"] > config.TRAIN_END]
    print(f"panel: {len(df)} rows; train={len(train)} (<= {config.TRAIN_END}), "
          f"test={len(test)} (out-of-sample)")

    model = lgb.LGBMRegressor(
        n_estimators=400, learning_rate=0.03, num_leaves=31,
        min_child_samples=100, subsample=0.8, colsample_bytree=0.8,
        random_state=42, verbosity=-1,
    )
    model.fit(train[FEATURES], train["fwd_ret"])

    # out-of-sample predictions -> date x ticker
    test = test.copy()
    test["pred"] = model.predict(test[FEATURES])
    pred_wide = test.pivot(index="date", columns="ticker", values="pred")

    # out-of-sample Rank IC of the *combined* score
    fwd_me = compute.month_end(compute.forward_returns(close, 21))
    common = pred_wide.columns.intersection(fwd_me.columns)
    ic = pred_wide[common].corrwith(fwd_me[common], axis=1, method="spearman").dropna()
    print(f"\nOut-of-sample combined-score Rank IC: "
          f"mean={ic.mean():.4f}, ICIR={ic.mean()/ic.std():.2f}, "
          f"IC>0={np.mean(ic > 0):.1%}")

    imp = pd.Series(model.booster_.feature_importance(importance_type="gain"),
                    index=FEATURES).sort_values(ascending=False)
    print("\nFeature importance (gain):")
    for k, v in imp.items():
        print(f"  {k:<18} {v:.3f}")

    out = Path(config.ROOT) / "models" / "pred_test.csv"
    pred_wide.to_csv(out)
    print("\nsaved ->", out)


if __name__ == "__main__":
    main()
