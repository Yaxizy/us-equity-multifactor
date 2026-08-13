# US Equity Multi-Factor Strategy

A cross-sectional multi-factor stock-selection pipeline that combines **time-series
price signals** (momentum, reversal, volatility, trend) with a **LightGBM ranker**
to score stocks, plus a rigorous no-look-ahead backtest. Validated on the **S&P 1500**
(large + mid + small cap US equities).

The pipeline is **market-agnostic by design**: the factor engine, validation,
model, and backtest layers only consume `data/loader.py`'s `load_close()` /
`load_volume()` interface. Swapping the data source (e.g. US → A-share via akshare)
touches only `data/download.py`.

---

## Why this project

Two ideas are deliberately combined:

1. **Multi-factor selection** — compute a panel of classic cross-sectional factors.
2. **Time-series prediction** — those factors (momentum, reversal, volatility,
   trend) are sequential signals extracted from price history; the ML stage learns
   to combine them into a single forward-return score.

The project's emphasis is **validation, not backtest vanity**. Every result is
reported with the statistic that matters (Rank IC / ICIR), the failure modes are
named (survivorship bias, factor decay, transaction costs), and the out-of-sample
split is strict.

## Architecture

```
us-equity-multifactor/
├── config.py            # universe, dates, rebalance, split
├── run_all.py           # one-command reproduction
├── evolve.py            # walk-forward retrain + factor-decay monitor + rotation
├── data/
│   ├── download.py      # scrape universe + fetch daily bars (akshare/Sina)
│   └── loader.py        # <-- the market-agnostic seam
├── factors/
│   ├── compute.py       # 5 price/volume factors + forward returns
│   └── validation.py    # Rank IC / ICIR + quintile spread
├── models/
│   └── train.py         # LightGBM cross-sectional scoring
└── backtest/
    └── backtest.py      # Top-N portfolio vs equal-weight benchmark
```

## Quickstart

```bash
pip install -r requirements.txt
python data/download.py    # fetch S&P 1500 daily bars (~30 min)
python run_all.py          # validate -> train -> backtest
python evolve.py           # walk-forward loop (retrain + factor-decay + rotation)
```

## Methodology

**Universe.** S&P 1500 composite: S&P 500 (large) + S&P 400 (mid) + S&P 600
(small), scraped from Wikipedia. Mid/small caps are where factor effects
concentrate; an S&P 500-only universe misses them.

**Data cleaning.** We fetch RAW close and rebuild the adjusted series ourselves:
akshare's `qfq` forward-adjustment is unreliable for US stocks (it injects
hundreds of fake >30% daily moves, e.g. 259 such days for SBUX vs 5 in raw).
Daily returns are winsorized at ±25% (`config.RET_CLIP`) to absorb split
discontinuities (2:1 = -50%, 3:2 = -33%) and compounded back into a smooth
adjusted price. This is a documented approximation, not a proper split-factor
adjustment.

**Factors** (all computed from adjusted close + volume, daily):

| Factor | Definition | Source signal |
|---|---|---|
| `momentum_12_1` | `close[-21]/close[-252] - 1` | 12-month momentum, skip last month |
| `reversal_1m` | `close/close[-21] - 1` | short-term reversal |
| `volatility_60d` | `std(daily return, 60d)` | realized volatility |
| `trend_ma_120` | `close/MA(120) - 1` | price vs 6-month moving average |
| `illiquidity_60d` | `mean(|ret|/volume, 60d)` | Amihud illiquidity |

**Target.** Forward 21-trading-day return (`close[-21]/close - 1`). At each
month-end factor date this is the return over the *following* month, so there is
no look-ahead.

**Validation.** For each factor, monthly cross-sectional **Rank IC** (Spearman
correlation between factor and next-month return). Reported as IC mean, ICIR
(mean/std), and % of positive-IC months — the robust metrics that measure *typical*
monthly predictive power, not compounded tail returns.

**Model.** Each feature is cross-sectionally z-scored per date (removes the
market-wide time component). A LightGBM regressor learns the factor combination
that predicts next-month return. Trained strictly on `<= TRAIN_END`, evaluated
out-of-sample after.

**Backtest.** Each month, rank stocks by the model's out-of-sample score, hold the
top `TOP_N` equal-weight, take next-month return. Benchmark = equal-weight universe.

## Results

S&P 1500, 2016-01 .. 2025-12, monthly rebalance, next-month forward return as
target. All ICs are monthly cross-sectional Spearman (Rank IC).

| Factor | IC mean | ICIR | IC>0% | Quintile long-short |
|---|---|---|---|---|
| momentum_12_1 | +0.006 | 0.04 | 50.0% | +19.7% |
| reversal_1m | +0.003 | 0.01 | 51.3% | +11.3% |
| **volatility_60d** | **+0.050** | **0.19** | **61.9%** | **+572%** |
| trend_ma_120 | +0.003 | 0.02 | 54.8% | +0.9% |
| illiquidity_60d | +0.013 | 0.12 | 51.7% | +55.4% |

**Combined LightGBM score** — out-of-sample Rank IC **-0.004** (train ≤ 2020,
test 2021–2025). Feature importance (gain) is spread roughly evenly across all
five factors, i.e. no single factor dominates the model.

**Top-50 portfolio vs equal-weight benchmark** (2021–2025, out-of-sample):

| | Portfolio | Benchmark |
|---|---|---|
| CAGR | 23.98% | 10.80% |
| ann. vol | 26.79% | 17.52% |
| Sharpe | 0.90 | 0.62 |
| max drawdown | -26.66% | -18.49% |

### Reading the result honestly

The +13% excess CAGR is **not** selection alpha. The only factor with a stable
signal is volatility (+0.05 IC, +572% quintile spread), so the model's ranking
is effectively a **high-volatility tilt** — and 2021–2025 was a risk-on regime
where high-vol names (AI/tech) led. The combined model's out-of-sample IC is
~0, so the ML combination adds no predictive power beyond that single factor
tilt, and the excess comes with meaningfully higher vol and drawdown. This is
the honest, decomposable reading: the pipeline measures and reports *where* the
edge is (and where it isn't), rather than presenting an opaque backtest number.


## Evolution loop (walk-forward)

`evolve.py` turns the single-split pipeline above into a self-updating loop. The
single split is the "stale model" control — this is its honest counterpart. Three
mechanics run as one loop:

1. **Walk-forward retraining** — instead of one train/test split, refit the model
   every year on all history to date and predict only the following year, so the
   model never goes stale.
2. **Factor-decay monitoring** — track each factor's trailing 24-month Rank IC.
   A falling column is a factor losing predictive power.
3. **Factor rotation** — at each annual refit, drop factors whose trailing IC is
   no longer positive, so the model stops leaning on signals that stopped working.

**Factor-decay timeline** (trailing 24-month Rank IC, year-end snapshot):

| Year | momentum_12_1 | reversal_1m | volatility_60d | trend_ma_120 | illiquidity_60d |
|---|---|---|---|---|---|
| 2020 | -0.013 | +0.012 | **+0.107** | +0.001 | +0.020 |
| 2021 | -0.027 | +0.027 | +0.069 | +0.025 | -0.002 |
| 2022 | -0.017 | -0.038 | +0.008 | -0.019 | +0.004 |
| 2023 | +0.016 | -0.026 | 0.000 | -0.028 | +0.033 |
| 2024 | +0.054 | +0.017 | -0.004 | +0.006 | +0.012 |
| 2025 | +0.008 | +0.075 | +0.040 | +0.025 | -0.006 |

`volatility_60d` peaked at +0.107 in 2020 and decayed to 0.000 by 2023 — the
exact trajectory the monitor is designed to catch.

**Rotation log** (dropped at each annual refit):

| Year | Dropped |
|---|---|
| 2021 | momentum_12_1 |
| 2022 | momentum_12_1, illiquidity_60d |
| 2023 | momentum_12_1, reversal_1m, trend_ma_120 |
| 2024 | reversal_1m, trend_ma_120 |
| 2025 | volatility_60d |

In 2025 the loop retired `volatility_60d` — the factor that had been carrying the
whole model — right as its regime ended, without being told to.

**Out-of-sample read** (2021–2025):

| | Single split | Walk-forward |
|---|---|---|
| Rank IC | -0.004 | +0.0016 (ICIR 0.01, IC>0 48.3%) |
| Top-50 excess CAGR | +13.18% | **+6.35%** |
| Portfolio CAGR | 23.98% | 17.15% |
| Sharpe | 0.90 | 0.64 |
| max drawdown | -26.66% | -36.11% |

Retraining annually and rotating dead factors cuts the naive +13% excess roughly
in half (to +6.35%) and Rank IC to zero (ICIR 0.01). The single-split +13% was a
high-volatility tilt amplified by one lucky regime — walk-forward *confirms* that
rather than hiding it.

## Caveats & limitations

- **Survivorship bias** — the universe uses *today's* index lists, so it excludes
  stocks that were listed in the past but have since delisted/declined. This
  upward-biases returns. A point-in-time universe is the main TODO.
- **Price-only factors** — no fundamental data (value/quality/growth), so the
  factor set is deliberately limited to price/volume signals.
- **Transaction costs not modeled** — the reported turnover (72%/month) is high
  enough that real costs would materially reduce the edge; a cost model is a TODO.
- **Adjusted-close caveat** — akshare's forward adjustment uses future split/
  dividend information to rescale history, a mild look-ahead common to adjusted
  price series.

## Next steps

1. Point-in-time universe (historical constituents) to remove survivorship bias.
2. Fundamental factors (value/quality/growth) from a financials feed.
3. Transaction-cost model + capacity/turnover control.
4. Market-agnostic proof: run the same code on A-shares (swap `data/download.py`).
5. Smarter rotation triggers — retire factors on IC-decay thresholds (not fixed annual), plus online/incremental refits.
