# V3 · Hourly stock rankings and transaction costs

[Data audit](data.json) · [Validation](validation.json) · [Test and forward results](test.json) · [Cost audit](old_signal_costs.json) · [KAP events](kap_events.json)

Which stocks will outperform the average BIST stock over the next hour? The selected model ranked stocks consistently, but the gross return advantage of 10.1 basis points per hour was smaller than the estimated 15.8 bp round-trip cost. The top-five portfolio gained 5.15% before costs and lost 12.86% after costs. The equal-weighted universe lost 6.72% before costs.

The app exposes V3 as an experiment at `/rankings/v3`. V4 supplies the default rankings. Both have automated trading disabled.

## Why change the target?

The [intraday](../intraday/README.md), [forward](../forward/README.md) and [global](../global/reference.json) experiments predicted sell, hold or buy for the next five-minute close.

1. A rule that predicted hold after ten flat bars and reversed the latest move otherwise reached 45.4% accuracy. Hold represented 57% of cases for stocks with large relative ticks and 18% for those with small ticks.
2. Even knowing the majority direction at each bar in advance would give a common market-wide prediction just 49.1% accuracy.
3. Among the most confident 5% of forecasts, accuracy reached 84.9%, yet 97% predicted hold. The highest buy probabilities concentrated in stocks priced below TRY 1.

| Old 5-minute model, buy probability | Signals | Direction accuracy | Median price | Gross (next open to close) | Round trip | Realistic net | Net at unavailable close | Profitable trades |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Top 10% | 20,640 | 55.83% | 10.48 TL | +4.60 bp | 42.29 bp | −37.69 bp | −20.57 bp | 15.3% |
| Top 1% | 2,064 | 70.98% | 0.86 TL | +15.17 bp | 126.58 bp | −111.41 bp | −40.60 bp | 1.3% |
| Top 0.1% | 207 | 80.19% | 0.71 TL | +24.44 bp | 160.24 bp | −135.81 bp | −38.42 bp | 0.0% |

The top 0.1% of buy signals were 80.2% directionally correct, but none of the simulated trades covered costs.

## Experiment design

The 59 sessions from September 25 to December 17, 2026 contain 3,126,889 clean five-minute bars for 628 stocks in `data/intraday/forward/*.csv.gz`. The first two sessions provide history. Of 2,635,236 eligible decision points, 2,529,275 had an observed next open.

**Target.** At bar `t`, measure the return from the next open (`O[t+1]`) to `C[t+12]`. Subtract the equal-weighted return of stocks trading over the same interval to obtain `excess`. No position crosses into another session.

**Cost.** Each side costs 5 bp commission plus half a tick divided by price. The tick schedule in `package/v3.py` uses TRY 0.01 below 20, 0.02 below 50, 0.05 below 100, 0.10 below 250, 0.25 below 500, 0.50 below 1,000, 1.00 below 2,500 and 2.50 thereafter. Across all observations, median round-trip cost was 19.2 bp and the mean was 30.6 bp.

**Inputs.** The 41 features include returns over 1/3/6/12/24/48 bars, volatility, flat-bar frequency, moving-average deviations, relative volume, 48-bar range position, returns since the open and previous close, 1/5/20-day returns, five-day turnover, time slot and relative tick size. Cross-sectional returns, breadth, volatility, excess moves and ranks use information through bar `t`. See `tests/test_v3.py` for the timing check.

| Partition in 2026 | Sessions | Complete rows | Liquid 150 |
| --- | ---: | ---: | ---: |
| Training, Sep 29–Oct 30 | 23 | 1,015,225 | — |
| Validation, Nov 2–20 | 15 | 680,061 | 189,000 |
| Test, Nov 23–Dec 15 | 17 | 746,361 | 214,200 |
| Forward, Dec 16–17 | 2 | 87,628 | 25,200 |

## Validation

We ranked four LightGBM candidates by the difference in returns between the highest and lowest deciles (`top_minus_bottom_bps`). We used validation net return to choose a portfolio size of 5, 10, 20 or 40 and to compare raw scores with `score − 2 × side_cost`.

| Model or baseline | Iteration | All 628 IC | Liquid 150 IC | Top vs. bottom decile (bp) | Binary accuracy | Extreme 5% accuracy |
|---|---:|---:|---:|---:|---:|---:|
| `binary_15` (`excess > 0`) | 14 | +0.0652 | +0.0414 | +17.80 | 52.18% | 55.36% |
| `binary_63` (`excess > 0`) | 9 | +0.0607 | +0.0392 | +16.36 | 51.89% | 55.01% |
| **`huber_31` (`excess` regression, selected)** | **34** | **+0.0635** | **+0.0340** | **+17.83** | **51.64%** | **55.00%** |
| `cost_aware_31` (`excess > cost`) | 62 | +0.0058 | −0.0009 | +4.79 | 50.13% | 51.11% |
| Baseline · `reversal_60m` (−60 min move) | — | +0.0573 | +0.0266 | +21.38 | 51.88% | 54.75% |
| Baseline · `reversal_15m` (−15 min move) | — | +0.0573 | +0.0314 | +21.22 | 51.79% | 55.84% |
| Baseline · `momentum_60m` (+60 min move) | — | −0.0573 | −0.0266 | −21.18 | 48.12% | 45.16% |

Training directly on `excess > cost` favored small ticks and high volatility. The resulting IC was only 0.0058. Applying costs at decision time to `huber_31` reduced average cost from 27.5 to 15.8 bp and improved validation net return from −19.5 to −12.35 bp per period.

The fixed policy in `saved_models/v3/policy.json` uses `huber_31`, `net_of_cost`, `top=5` and `trade=false`. The validation thresholds were `q90=-0.000966` and `q95=-0.000596`. The SHA-256 digest of `model.txt` is `88c613b6218860783b2002c07a2b93e7add609a082c66206b9d03bbb9eca26b8`.

## Test and forward results

### Ranking quality

| Period and universe | Rows | IC | Bars with IC > 0 | Decile spread (bp) | Accuracy | Outer 10% | Outer 5% | Outer 1% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Test — All 628 (`huber_31`) | 746,361 | **+0.0861** | **80.5%** | **+23.39** | 52.60% | 55.71% | 56.78% | 59.02% |
| Test — All 628 (`reversal_15m`) | 746,361 | +0.0589 | 78.8% | +19.09 | 51.99% | 54.78% | 55.84% | 57.07% |
| Test — All 628 (random) | 746,361 | −0.0012 | 49.4% | −0.59 | 49.95% | 49.82% | 49.51% | 49.58% |
| **Test — Liquid 150 (`huber_31`)** | 214,200 | **+0.0664** | **63.7%** | **+23.27** | 51.94% | 54.26% | 55.34% | 56.21% |
| Test — Liquid 150 (`reversal_15m`) | 214,200 | +0.0342 | 60.0% | +20.48 | 51.00% | 53.54% | 54.53% | 54.76% |
| Test — Liquid 150 (`reversal_60m`) | 214,200 | +0.0287 | 55.3% | +21.66 | 50.68% | 52.64% | 53.51% | 53.38% |
| Forward — All 628 (`huber_31`) | 87,628 | **+0.1138** | **95.2%** | **+37.08** | 54.15% | 59.23% | 61.06% | 63.16% |
| **Forward — Liquid 150 (`huber_31`)** | 25,200 | **+0.1378** | **86.3%** | **+55.40** | 55.63% | 61.46% | 63.55% | 66.80% |
| Forward — Liquid 150 (`reversal_15m`) | 25,200 | +0.0294 | 59.5% | +19.97 | 50.35% | 52.53% | 53.77% | 54.17% |

The largest gain shares were `sma_12` (15.0%), `log_turnover5` (5.7%), `mkt_vol_48` (5.3%), `mkt_since_open` (5.1%), `mkt_ret_48` (5.0%), `vs_prev_close` (4.4%), `range_pos_48` (4.3%), `ex_ret_3` (4.1%), `ret_1` (3.8%) and `slot` (3.6%). Liquidity, volatility and time of day helped the model distinguish different mean-reversion conditions.

### Non-overlapping 60-minute trades in the Liquid 150

| Period and strategy | Trades | Mean gross (bp) | Cumulative gross | Cost (bp) | Mean net (bp) | Cumulative net | Max net drawdown |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Test — V3 (`net_of_cost`, top 5)** | 119 | **+4.34** | **+5.15%** | 15.78 | −11.45 | −12.86% | −14.30% |
| Test — V3 (raw ranking, top 5) | 119 | +6.47 | +7.82% | 34.37 | −27.91 | −28.42% | −28.42% |
| Test — V3 selection threshold (`q90`) | 91 | +4.25 | +3.83% | 15.98 | −11.73 | −10.23% | −10.23% |
| Test — V3 selection threshold (`q95`) | 73 | +0.53 | +0.29% | 16.07 | −15.54 | −10.82% | −11.75% |
| Test — Liquid 150 equal-weight index | 119 | −5.73 | −6.72% | 24.31 | −30.04 | −30.19% | −30.19% |
| Test — Baseline `reversal_60m` | 119 | — | — | — | −19.66 | −21.68% | −22.12% |
| Test — Baseline `momentum_60m` | 119 | — | — | — | −46.94 | −43.36% | −43.42% |
| **Forward — V3 (`net_of_cost`, top 5)** | 14 | **+10.98** | **+1.53%** | 15.39 | −4.41 | −0.63% | −1.26% |
| Forward — V3 selection threshold (`q90`) | 13 | +28.79 | +3.77% | 14.80 | +13.99 | +1.80% | −0.72% |
| Forward — V3 selection threshold (`q95`) | 10 | +32.53 | +3.27% | 13.50 | +19.03 | +1.89% | −0.54% |
| Forward — Liquid 150 equal-weight index | 14 | −14.60 | −2.04% | 23.69 | −38.28 | −5.24% | −5.24% |

Positive forward results for `q90` and `q95` covered only 10–13 bars over two sessions. The same thresholds lost 11.7 and 15.5 bp per period in the 17-session test.

## Disclosure events after 30 and 60 minutes

We grouped 5,825 KAP disclosures from `data/v2/kap/events.csv.gz` by five-minute bar and retained 339 intraday events between 10:00 and 17:00. Entry uses the first bar opening strictly after publication. The archive ends on December 14, before the two forward sessions.

| Horizon and tone (±0.25) | Events | Stocks | Mean excess (bp) | Excess hit rate | Cost (bp) | Mean net (bp) |
|---|---:|---:|---:|---:|---:|---:|
| 30 min — All | 339 | 53 | +0.25 | 49.9% | 26.45 | −27.29 |
| 30 min — Positive (`>= 0.25`) | 162 | 36 | +0.71 | 47.5% | 19.99 | −24.29 |
| 30 min — Negative (`<= -0.25`) | 33 | 7 | −3.65 | 51.5% | 64.75 | −56.59 |
| 60 min — All | 311 | 51 | −1.87 | 48.2% | 26.65 | −34.43 |
| 60 min — Positive (`>= 0.25`) | 149 | 35 | −0.02 | 48.3% | 20.25 | −31.95 |
| 60 min — Negative (`<= -0.25`) | 28 | 6 | −20.35 | 42.9% | 67.50 | −73.95 |

For positive disclosures, 60-minute excess return moved from +11.8 bp in training to −5.1 bp in validation and −11.4 bp in testing. Negative disclosures produced −24.7, −13.1 and −22.3 bp respectively, but covered only 28 events in six stocks. The delay to the next bar and costs of 67.5 bp limited practical use. Every group lost money after costs.

## Limitations and reproduction

The five-minute Yahoo Finance window covers roughly one quarter. Using active listings introduces survivorship bias. The simulation lacks order books, observed bid–ask spreads, market impact and locked price limits. Actual costs may exceed the half-tick estimate.

Run from the project root with Python 3.12.11 in `.venv`.

~~~powershell
cd bist-app-backend
..\.venv\Scripts\python.exe -m scripts.v3_prepare
..\.venv\Scripts\python.exe -m scripts.v3_train
..\.venv\Scripts\python.exe -m scripts.v3_evaluate
..\.venv\Scripts\python.exe -m scripts.v3_signal_cost
..\.venv\Scripts\python.exe -m scripts.v3_kap_events
..\.venv\Scripts\python.exe -m pytest -q tests/test_v3.py
~~~
