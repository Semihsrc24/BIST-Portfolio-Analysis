# V4 · Weekly and biweekly stock rankings, 2000–2026

[Data audit](data.json) · [Validation and model selection](validation.json) · [Held-out test](test.json)

V3 earned 10.1 basis points of gross excess return per hour, less than its estimated trading costs. V4 extends the holding period to five or ten sessions and tests whether keeping existing positions can reduce turnover.

**The ten-session strategy reduced turnover from 52.0% to 29.5%.** Costs fell from 15.6 to 8.8 bp per period under the default assumption, or to 5.7 bp with a half-tick spread and 5 bp commission per side. Average net return across ten starting dates improved from −23.28% to −13.00%.

The strategy beat the equal-weight Liquid-100 by 9.06 percentage points but fell behind the capitalization-weighted BIST 100, which gained 9.39%. Results varied sharply by starting date and year. V4 provides research rankings through the API. Automated trading remains disabled.

## Design

The local files `data/v2/prices.csv.gz` and `data/v2/calendar.csv` cover 631 stocks across 6,593 trading days from May 10, 2000 to December 15, 2026. The first 60 days provide indicator history.

- **Timing.** After observing the close on day `t`, enter at `open[t+1]` and exit at `open[t+1+h]`. Consecutive periods include overnight gaps. Retained shares incur no turnover cost.
- **Eligibility.** The Liquid-100 comprises the 100 stocks with the highest TRY turnover over the preceding 20 days. At each rebalance, hold `top` stocks. Keep a current holding while it remains eligible and ranks within `keep`. Fill vacancies from the highest remaining ranks.
- **Costs.** The default is 15 bp per side, or 30 bp round trip. Alternatives include 10 bp, 25 bp and the BIST half-tick estimate plus 5 bp commission.
- **Features.** The 59 inputs in `package/v4.py` include 1/2/3/5/10/20/60/120/250-day returns, 12–1 month momentum, gaps and candle shape, 5/20/60/120-day volatility, downside risk, 60/250-day range position, 10/20/60/200-day moving averages, RSI-14, 20/60-day Sharpe ratios, turnover, Amihud illiquidity and market breadth and dispersion. Same-day ranks and excess values normalize cross-sectional inputs. `tests/test_v4.py` checks that changing future prices leaves earlier features identical.

### Chronological splits

Exclude trades whose exits cross into the next partition. The ten-session test matches the V2 test period.

| Partition | Rule | Sessions | Complete rows | Liquid rows |
| --- | --- | ---: | ---: | ---: |
| Training | Exit before January 1, 2023 | 5,514 | 1,623,591 | 548,946 |
| Validation | Decision in 2023–2024 and exit before 2025 | 487 | 253,644 | 48,642 |
| Test | Decision from January 1, 2025, last exit December 15, 2026 | 479 | 285,343 | 47,810 |

## Selection on 2023–2024 data

Results average all starting offsets at 15 bp per side. IC is the Spearman correlation between model scores and subsequent excess returns across stocks.

| Candidate | Horizon | Iteration | Overall IC | Liquid-100 IC | Best policy | Active (bp/period) | Net return | Benchmark net | Turnover |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| `h5_huber_decay` | 5 sessions | 561 | +0.1339 | +0.1517 | `top10_keep30` | +90.6 | +211.5% | +28.8% | 0.34 |
| `h5_huber_unif` | 5 sessions | 609 | +0.1369 | +0.1569 | `top10_keep20` | +105.1 | +255.4% | +28.8% | 0.43 |
| `h5_huber_liq` | 5 sessions | 768 | +0.1199 | +0.1504 | `top10_keep20` | +78.2 | +180.5% | +28.8% | 0.35 |
| `h5_binary_decay` | 5 sessions | 429 | +0.1156 | +0.1406 | `top10_keep30` | +100.2 | +239.0% | +28.8% | 0.27 |
| `h10_huber_decay` | 10 sessions | 209 | +0.1243 | +0.1498 | `top10_keep10` | +138.7 | +175.3% | +40.6% | 0.67 |
| **`h10_huber_liq` (selected)** | **10g** | **453** | **+0.1083** | **+0.1578** | **`top10_keep20`** | **+140.3** | **+177.4%** | **+40.6%** | **0.38** |

We fixed `h10_huber_liq`, `horizon=10`, `top=10` and `keep=20` before testing. The SHA-256 digest of `model.txt` is `70ad48cf84f2a298059a67300093ac9f7476af518def788aef65f6583a4e0704`.

The archived [validation](validation.json) and [test](test.json) files use `trade=true` to record positive validation IC and relative performance. The current `saved_models/v4/policy.json` records that result as `validation_relative_edge=true` and sets `trade=false`. Every V4 endpoint returns `trade_enabled=false`. Weights, selection rules and historical results are unchanged.

We checked the unusually high validation IC against raw THYAO prices. Five-session open-to-open returns matched to five decimals. Removing days locked at price limits left IC at 0.150. Using the following closes gave 0.137. The simple `-vol_60d` rule alone produced 0.111, consistent with a large low-volatility effect.

## Held-out results, 2025–2026

### Rank quality over 479 sessions

| Model or baseline | All 628 IC | Overall decile spread | Liquid-100 IC | Liquid days with IC > 0 | Liquid decile spread | Liquid accuracy | Liquid outer 5% |
|---|---:|---:|---:|---:|---:|---:|---:|
| **V4 (`h10_huber_liq`)** | **+0.0950** | +150.9 bp | **+0.0792** | **63.9%** | +102.6 bp | 52.58% | 57.11% |
| Baseline · `momentum_60d` | +0.0182 | +195.3 bp | +0.0692 | 68.3% | +492.9 bp | 53.22% | 60.91% |
| Baseline · `low_span_1d` | +0.0612 | +2.3 bp | +0.0568 | 63.3% | −113.4 bp | 51.59% | 52.04% |
| Baseline · `low_vol_60d` | +0.0642 | +91.9 bp | +0.0486 | 54.5% | −13.4 bp | 51.18% | 49.90% |
| Baseline · `momentum_12_1` | +0.0275 | +13.9 bp | +0.0407 | 56.8% | −34.9 bp | 51.94% | 53.37% |
| Baseline · `reversal_5d` | +0.0150 | −72.3 bp | −0.0462 | 34.9% | −426.9 bp | 47.65% | 42.50% |
| Random | −0.0019 | −12.8 bp | — | — | — | 49.97% | 50.07% |

The largest shares of gain came from `rank_vol_60d` (6.3%), `span_mean_20` (5.0%), `vol_120d` (5.0%), `vol_z_20` and `mkt_vol_20d` (4.7% each), `vol_20d` and `mkt_ret_20d` (4.5% each), `rank_mom_12_1` (3.7%) and `log_turnover_20` (3.6%).

### Portfolio results across ten starting offsets

| Strategy or benchmark (default 15 bp per side) | Net return (TRY) | Active (bp/2 weeks) | Sharpe | IR | Max drawdown | Turnover | Cost (bp/2 weeks) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **V4 Fixed policy (`top=10, keep=20`)** | **−13.00%** | **+32.7** | +0.04 | +0.32 | −53.3% | 0.295 | 8.8 |
| V4 No buffer (`top=10, keep=10`) | −23.28% | +9.5 | −0.11 | +0.12 | −56.6% | 0.520 | 15.6 |
| V4 Half a BIST tick + 5 bp | −11.66% | +34.8 | +0.06 | +0.34 | −53.2% | 0.295 | 5.7 |
| V4 25 bp per side (50 bp round trip) | −15.51% | +29.4 | +0.00 | +0.29 | −53.6% | 0.295 | 14.7 |
| Baseline · `low_vol_60d` (`top=10, keep=20`) | −13.87% | +28.2 | +0.00 | +0.34 | −47.6% | 0.230 | 6.9 |
| Baseline · `momentum_60d` (`top=10, keep=20`) | +122.74% | +242.0 | +1.12 | +1.84 | −63.2% | 0.276 | 8.3 |
| Baseline · `momentum_12_1` (`top=10, keep=20`) | −67.70% | −62.6 | −0.32 | −0.30 | −88.9% | 0.159 | 4.8 |
| Baseline · `low_span_1d` (`top=10, keep=20`) | −65.92% | −130.0 | −0.72 | −0.89 | −77.8% | 0.635 | 19.0 |
| Baseline · `reversal_5d` (`top=10, keep=20`) | −88.95% | −296.5 | −1.12 | −1.54 | −93.5% | 0.750 | 22.5 |
| Equal-weight Liquid-100 benchmark | −22.06% | 0.0 | — | — | — | — | — |
| **Official BIST 100 (`XU100`, passive)** | **+9.39%** | — | — | — | — | — | — |
| **USD/TRY / gold per gram (TRY)** | **+44.88% / +39.43%** | — | — | — | — | — | — |

- In US dollars, V4 returned −40.0%, the Liquid-100 returned −46.2% and passive XU100 returned −24.5%.
- For `phase0`, the strategy gained 37.4% in 2025 against 20.4% for its benchmark (Sharpe 1.27, information ratio 1.07). In 2026 it lost 53.9% against a benchmark loss of 34.6% (Sharpe −1.29).
- Across ten starting dates, two-year net return ranged from −36.7% for `phase0` to +11.0%. Concentration in ten stocks makes timing consequential.

### Changes in factor performance

| Factor (`H=10`) | 2023–2024 validation (liquid IC / net) | 2025–2026 test (liquid IC / net) |
|---|---|---|
| `low_vol_60d` | +0.1092 / **+134.7%** (IR +1.50) | +0.0486 / **−13.9%** (IR +0.34) |
| `momentum_60d` | −0.0222 / **+8.8%** (IR −0.50) | +0.0692 / **+122.7%** (IR +1.84) |
| `reversal_5d` | +0.0056 / **−8.0%** (IR −1.31) | −0.0462 / **−89.0%** (IR −1.54) |
| **V4 (`h10_huber_liq`)** | +0.1578 / **+177.4%** | +0.0792 / **−13.0%** (IR +0.32) |

The 453-tree model favored low volatility during validation. On the test set it finished close to the simple low-volatility rule. Momentum strengthened dramatically after validation. Choosing that rule in hindsight would use test information.

## Limitations and reproduction

No verified history was available for 177 delisted companies, so survivorship bias remains. The simulation excludes dividends, failed fills at price limits, market impact and taxes. The archive lacks point-in-time accounting ratios for valuation and profitability features.

Use a separate working copy with Python 3.12 to preserve the original experiment. These commands write weights and reports. Starting the existing API does not require a new training or test run.

~~~powershell
cd bist-app-backend
..\.venv\Scripts\python.exe -m scripts.v4_prepare
..\.venv\Scripts\python.exe -m scripts.v4_train
..\.venv\Scripts\python.exe -m scripts.v4_evaluate
..\.venv\Scripts\python.exe -m pytest -q tests/test_v4.py
~~~
