# HK–ADR Premium Arbitrage: a Session-Aware Backtest

Do US ADRs of Hong Kong–listed companies trade at a premium or discount to their Hong Kong shares that reliably mean-reverts, and does anything survive **realistic session timing, trading costs, financing, and out-of-sample testing**?

This repo is a research toolkit for that question. It covers 34 HK/ADR pairs (Tencent, Alibaba, Meituan, HSBC, BeiGene, JD, and others), a threshold mean-reversion rule, a full HK/US cost model, and a walk-forward evaluation. The walk-forward shows how much of a grid-searched backtest is real and how much is overfitting.

> Research code, not investment advice. All cost numbers are public fee schedules or clearly labelled illustrative assumptions.

---

## The idea

Many large HK companies are also listed in the US as ADRs. One ADR represents a fixed number of HK shares, for example 1 BABA ADR = 8 shares of 9988.HK. Once you convert the ADR price into HK-share terms at the USD/HKD rate, the two prices should be almost identical:

```
premium_t = (ADR_price × ADRs_per_share × USDHKD) / HK_price − 1
```

When the premium is unusually high, **sell the ADR and buy the HK shares**. When it falls back, unwind both legs and keep the difference.

## Why this is harder than it looks: the markets never overlap

```
HKT   09:30 ─── HK session ─── 16:00          21:30 ─── US session ─── 04:00 (+1)
                               │                │
                     signal computed here       ADR leg fills here
                (HK close vs. last US close)    (next US session)
```

A naive backtest puts the HK close and the US close for the *same calendar date* side by side and assumes both legs trade at those prices. That uses information that doesn't exist at decision time: the US close on date *d* happens hours after the HK close on *d*. This repo builds every row on the **Hong Kong trading date**, computes the signal only from data available at the HK close, and prices each leg at the session in which it could trade (`src/adr_hk_arb/data.py`):

| column | meaning | known when |
|---|---|---|
| `hk` | HK close on date *d* | 16:00 HKT, *d* |
| `adr_sig`, `fx_sig` | last US close / FX strictly **before** *d* | 16:00 HKT, *d* |
| `adr_exec`, `fx_exec` | first US close **on or after** *d* | after the next US close (the ADR fill) |

The signal uses only `hk`, `adr_sig`, and `fx_sig`; a test in `tests/test_core.py` asserts this. The P&L prices the ADR leg at `adr_exec`, so the ADR's move between the HK close and the next US close is in the results.

**What this is not.** It is a close-to-close approximation, not an asynchronous execution simulation:

- The HK leg is assumed to fill at the same HK close the signal is computed from. Knowing the final close does not by itself mean you can still trade at it; the realistic version is a signal from a pre-close price and a fill in the HK closing auction.
- The ADR order placed after the HK close, and the one-legged position held until it fills, are not tracked as separate state. Both legs are booked on the HK date row.

**Walk-forward and the US calendar.** Several HK dates can share one ADR fill date, for example when the US is closed on an HK trading day. A training row whose ADR fill falls on or after the first test day has a P&L that is not yet known when the test window starts, so `walk_forward` drops those rows from the training window (reported as `train_rows_dropped` per fold). A test covers the US-holiday case.

## Strategy

- **Enter** (long HK, short an equal notional of ADR) when `premium > mean + entry_k·σ`
- **Exit** when `premium ≤ mean + exit_k·σ` (a hysteresis band, `entry_k > exit_k`)
- Optional time stop (`max_hold_days`), and an optional mirror trade that is off by default because it requires shorting the HK line
- Static hedge within each trade, P&L measured on one leg's notional, equity compounding across trades

## Costs (`src/adr_hk_arb/costs.py`)

| component | default | source / note |
|---|---|---|
| HK stamp duty | 0.10% per side | IRD; 0.13% before the Nov 2023 cut — check the current rate |
| SFC levy / AFRC levy / HKEX trading fee | 0.0027% / 0.00015% / 0.00565% | HKEX fee schedule |
| Commissions | 1 bp per leg | assumption |
| Slippage | 2 bp per leg per side | assumption |
| Funding the HK long | 50 bp/yr | illustrative, set to your broker |
| Borrowing the short ADR | 30 bp/yr | illustrative; hard-to-borrow names can cost far more |

With these defaults a round trip costs about **34 bp**. That is a large hurdle for a premium whose standard deviation is typically around 1–3%.

## Evaluation: in-sample grid vs. walk-forward

1. **In-sample optimum (baseline).** Compute the premium's mean and σ on the full history, backtest a 20 × 21 grid of `(entry_k, exit_k)`, and report the best cell. This is what a single-pass grid search produces, and it is optimistic twice over: the bands use future data, and the reported cell is the luckiest of about 400.
2. **Walk-forward (the honest number).** Fit the mean, σ, and best thresholds on a trailing 2-year window, trade the next 6 months with those parameters frozen, then roll forward. Only the stitched test windows are reported.

The gap between the two is the headline result for each pair.

## Results: 26 pairs, daily closes, Jan 2019 → Aug 2026

<p align="center">
  <img src="docs/universe_is_vs_oos.png" width="95%" alt="In-sample vs walk-forward Sharpe for 26 HK–ADR pairs">
</p>

| | In-sample optimum | Walk-forward (out of sample) |
|---|---|---|
| Median Sharpe (after costs) | 0.21 | **0.02** |
| Pairs with Sharpe > 0 | 21 / 26 | 14 / 26 |
| Pairs with Sharpe > 0.3 | 8 / 26 | 4 / 26 |
| Median annual return | — | −1.6% |
| Median max drawdown | — | −23% |

**What this says**

- **Once session timing and costs are modelled, there is no robust edge in daily closes.** The median pair earns roughly nothing out of sample, and the best walk-forward Sharpe is 0.44 (XPeng, on only 12 trades).
- **The grid search overfits.** 23 of 26 pairs do worse out of sample than their in-sample optimum; the median pair loses 0.17 of Sharpe. GDS drops from 0.56 to 0.34, and Tencent and Bilibili flip from positive to clearly negative.
- **In-sample rank still carries some information** (rank correlation 0.69 between in-sample and out-of-sample Sharpe), so the pairs that look better are somewhat more likely to hold up, just far less well than the in-sample numbers suggest.
- An earlier version of this research, which compared same-day HK and US closes and optimised on the full sample, showed far higher Sharpe ratios. Most of that gap is the look-ahead and overfitting this repository is designed to remove.

Full per-pair numbers are in [`results/universe_summary.csv`](results/universe_summary.csv), produced by `python scripts/run_universe.py --start 2019-01-01 --end 2026-09-01`.

**Caveats on these numbers**

- **Survivorship:** 8 of the 34 pairs could not be tested because their ADRs are delisted or renamed on Yahoo Finance (LFC, SNP, PTR, SHI, CEA, ZNH, HNP and BGNE), so the tested universe leans toward names that are still listed.
- **ADR ratios:** `pairs.csv` ratios are as of early 2022. `run_universe.py` now reports each pair's median premium and flags `CHECK RATIO` when it is above 10%, which usually means a ratio change during the sample. In the current run this flags Aluminum Corp of China (its in-sample Sharpe of 3.49 is the outlier in the chart and should not be trusted), New Oriental and BYD.

**Sensitivity: excluding the three ratio-flagged pairs.** Their premiums are probably mis-scaled, so their results may not mean anything. Dropping them leaves 23 pairs and makes the headline slightly *weaker*, not stronger. All three had positive walk-forward Sharpe, so the conclusion that there is no robust edge does not depend on them.

| | All 26 pairs | Excl. ACH, EDU, BYDDY (23) |
|---|---|---|
| Median Sharpe, in-sample → walk-forward | 0.21 → 0.02 | 0.21 → −0.00 |
| Walk-forward Sharpe > 0 | 14 / 26 | 11 / 23 |
| Walk-forward Sharpe > 0.3 | 4 / 26 | 3 / 23 |
| Median walk-forward annual return | −1.6% | −2.4% |
| Median walk-forward max drawdown | −23% | −23% |
| Pairs worse out of sample / median Sharpe decay | 23 / 26, 0.17 | 20 / 23, 0.18 |
| Rank correlation, in-sample vs walk-forward | 0.69 | 0.62 |

Reproduce with `python scripts/summarize_universe.py`.

The synthetic-data figures below illustrate the method on a pair with a known, mean-reverting premium.

<p align="center">
  <img src="docs/synthetic_heatmap_sharpe.png" width="48%" alt="Sharpe heatmap over entry/exit thresholds (synthetic demo data)">
  <img src="docs/synthetic_equity.png" width="48%" alt="In-sample vs walk-forward equity (synthetic demo data)">
</p>
<p align="center"><em>Synthetic data, not market data.</em></p>

## Quick start

```bash
pip install -r requirements.txt

# offline demo on synthetic data
python scripts/run_pair.py --synthetic

# one real pair (Yahoo Finance data)
python scripts/run_pair.py --hk 9988.HK --adr BABA --ratio 0.125 --start 2019-01-01

# the whole universe in config/pairs.csv, then the summary chart
python scripts/run_universe.py --start 2019-01-01
python scripts/plot_universe.py

# tests (14 correctness tests in tests/test_core.py)
pytest -q
```

Each run writes to `results/<pair>/`: Sharpe and return heatmaps, the premium chart with bands, an equity curve (in-sample vs. walk-forward), trade logs, per-fold parameters, and `summary.json`.

You can also use vendor data (Bloomberg, Refinitiv) through `--csv path.csv` with columns `date,series,close`, where `series` is one of `hk`, `adr`, `fx`.

## Repository layout

```
src/adr_hk_arb/
  data.py       download + HK/US session alignment
  costs.py      fee, slippage and financing model
  strategy.py   premium, threshold state machine, static-hedge backtest
  metrics.py    Sharpe, drawdown, win rates, trade statistics
  optimize.py   grid search, in-sample baseline, walk-forward
  plots.py      heatmaps, premium bands, equity curves
scripts/        run_pair.py, run_universe.py, plot_universe.py, summarize_universe.py
results/        universe_summary.csv (latest universe run)
config/         pairs.csv (HK ticker, ADR ticker, ADRs per HK share)
tests/          correctness tests (alignment, walk-forward cutoff, costs, hedge P&L, drawdown)
```

## Known limitations

- **Execution timing is approximated.** See "What this is not" above: same-close HK fills and no separate state for the pending ADR order or the overnight one-legged position.
- **Daily closes only.** Real execution would use the HK closing auction and a US order around the open or close. Intraday data would let you measure the premium at genuinely synchronous times, for example through HK-listed futures or the US pre-market.
- **Dividends and corporate actions.** Closes are split-adjusted but not dividend-adjusted, so ex-dividend dates on either leg show up as small premium jumps. ADR ratios and tickers change over time; verify `pairs.csv` (ratios listed are as of early 2022) before a run.
- **Conversion is not modelled.** The trade relies on convergence, not on creating or cancelling ADRs through the depositary, which is where the real arbitrage bound comes from, with its own fees and settlement delays.
- **Borrow availability.** A constant borrow rate is assumed. In practice some ADRs become hard to borrow exactly when their premium is largest.
- **Survivorship and capacity.** No market-impact model; positions are assumed small relative to volume.

## Background

This repository is a clean re-implementation of an earlier research notebook on the same idea. It is rebuilt from scratch using only public data and published fee schedules. Compared with that first version, the main changes are session-aware alignment, walk-forward parameter selection in place of full-sample optimization, an ADR leg priced at the next US close instead of the same-date close, a configurable cost model, and unit tests.

## License

MIT. See [LICENSE](LICENSE).

Author: Iris (Hewenjia) Tang · [LinkedIn](https://www.linkedin.com/in/hewenjia-iris-tang-686718194)
