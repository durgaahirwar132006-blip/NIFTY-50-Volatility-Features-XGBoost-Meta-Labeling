# NIFTY 50 Volatility Features & XGBoost Meta-Labeling Framework

An independent quantitative research project: can an **XGBoost meta-model**, fed with
**volatility-regime features**, decide *which* breakout trades on NIFTY 50 are worth taking -
after transaction costs and under leak-free, chronological validation?

> **Scope note (important).** The dataset is **NIFTY 50 daily index data** (OHLC, shares traded,
> turnover; 741 trading days, Apr-2023 to Mar-2026). It contains **no options prices**, so this
> project does **not** compute option implied-volatility skew. Volatility is measured from the
> index itself (realized, Parkinson, Garman-Klass). An options-skew extension is outlined in
> [Roadmap](#roadmap).

## Research question
1. Does a simple primary signal (Donchian breakout, long & short) have an edge net of costs?
2. Does a meta-model that predicts *P(trade is profitable)* improve trade selection (meta-labeling)?
3. Does breakout performance depend on the volatility regime?

## Method in one picture
```
Daily OHLCV -> causal features -> Donchian-10 breakout events -> triple-barrier labels
   -> purged walk-forward XGBoost (P(win)) -> trade filter / sizing -> cost-aware backtest
```
| Step | Choice | Why |
|---|---|---|
| Primary signal | 10-day Donchian breakout, long & short | Simple, transparent baseline |
| Labels | Triple barrier: +1.5 ATR / -1.5 ATR / 10 days, entry at next open | Path-dependent, realistic exits |
| Meta-label | 1 if trade **net of costs** > 0 | Model learns *when the baseline works* |
| Features | Momentum, realized/Parkinson/Garman-Klass vol, vol ratio, vol-of-vol, vol percentile, ATR, EMA distance, RSI, gap, candle location, turnover/volume z-scores | All computed with data up to day *t* only (unit-tested) |
| Sample weights | Average uniqueness (Lopez de Prado) | Overlapping trades are not independent |
| Validation | Expanding **purged walk-forward** + embargo | No random split, no look-ahead |
| Costs | 5 bps per side (**assumption**, NIFTY-futures proxy) + sensitivity 0-20 bps | Net-of-cost results |
| Execution rules | One position at a time; stop assumed first if both barriers touched in a bar | Conservative |
| Explainability | SHAP (full-sample model, interpretation only) | |
| Sanity test | Permutation test vs. random subsets of the same size | Is the filter better than luck? |

## Results (actual output - see `results/reports/results_summary.md`)
Out-of-sample window 2024-08-06 to 2026-03-30, 87 OOS events, net of 5 bps/side:

| Strategy | Total ret % | Sharpe | Max DD % | Trades | Hit % |
|---|---:|---:|---:|---:|---:|
| Baseline (all breakouts) | -11.97 | -0.70 | -21.2 | 47 | 51.1 |
| Meta-filter (p >= 0.5) | -2.16 | -0.19 | -8.0 | 25 | 48.0 |
| Meta-sized (size = p) | -1.52 | -0.20 | -5.4 | 25 | 48.0 |
| Buy & hold NIFTY 50 | -7.68 | -0.31 | -15.8 | - | - |

**Honest reading**
* The baseline breakout had **no edge** in this sample (profit factor 0.73).
* The meta-filter lost less mainly because it **traded less** (35% vs 67% exposure). The model itself
  showed **no statistically meaningful skill**: OOS AUC = 0.48 and permutation p-value = 0.43 (a random
  selection of the same size does about as well).
* Only 87 OOS trades and a single market regime (3 years): results are fragile and are **not** evidence
  of a tradable strategy. A negative result with a leak-free pipeline is still a valid research outcome.
* Descriptive finding: breakouts were least unprofitable in the low-volatility tercile (see `07_vol_regime.png`).

## Repository
```
data/raw/            original NSE CSVs (3 files)
data/processed/      cleaned merged daily file
src/                 config, data_loader, features, signals, labeling, validation, model, backtest, metrics
tests/               causality, purging, labeling, weights tests (pytest)
results/charts/      8 charts      results/reports/  metrics, sensitivities, OOS trades, summary
run_pipeline.py      one-command end-to-end run
INTERVIEW_QA.md      likely interview questions with answers
```

## Run
```bash
pip install -r requirements.txt
python run_pipeline.py        # regenerates every chart and report
pytest -q                     # 4 tests
```
All assumptions (breakout length, barriers, costs, thresholds) are in `src/config.py`.

## Limitations
* Daily bars only; intraday path inside a bar is unknown (stop-first assumption).
* Index is not directly tradable; costs approximate futures execution. Real slippage may be higher.
* Small sample, one regime, one primary signal. The baseline design (Donchian-10, every breakout day,
  1.5/1.5 ATR) was fixed after a first design (Donchian-15, first-day-only, 2:1 ATR) produced only 72
  events; it was chosen for sample size / class balance, not for performance. Threshold sensitivity is
  reported for information only; the 0.5 threshold was pre-set.
* Features are computed on the same data the model is validated on, so a longer history is needed
  before any conclusion about a real edge.

## Roadmap
* Add NSE F&O Bhavcopy -> Black-Scholes IV solver, 25-delta skew, ATM IV term structure as features.
* India VIX as a regime feature; more years of data; combinatorial purged CV; multiple primary signals.
