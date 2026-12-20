# Do five-minute observations improve BIST forecasts?

[Offline report](portfolio.html) · [Five-minute results](minute.json) · [Five-session results](matched.json) · [Buy threshold experiment](calibration.json) · [Data audit](audit.json)

The study missed its 85% accuracy target. Increasing the weight on buys improved short-term recall. For the five-session target, the most frequent class outperformed all tested models on this sample. The experiment left daily V2 and the web application unchanged.

## Five sessions on matched stock dates

The comparison covers 3,164 matched observations across 464 stocks and 12 sessions from November 23 to December 8, 2026. We compared the official close with the close five sessions later. A gain of at least 2% meant buy, a loss of at least 3% meant sell and everything else meant hold. The last outcome was December 15. We applied no confidence filter.

| Input and rule | Accuracy | Buy precision | Buy recall | Buy F1 | Macro F1 |
|---|---:|---:|---:|---:|---:|
| Daily V2 | 34.77% | 26.13% | 60.28% | 36.46% | 34.56% |
| Five-minute LSTM | 40.80% | 32.08% | 2.19% | 4.09% | 26.21% |
| 75% V2 + 25% LSTM | 41.02% | 29.03% | 34.96% | 31.72% | 38.55% |
| Always sell | 41.43% | 0% | 0% | 0% | 19.53% |
| Always buy | 24.59% | 24.59% | 100% | 39.47% | 13.16% |
| Ensemble with extra buy rule | 34.01% | 27.64% | 61.95% | 38.22% | 32.60% |

Of 7,242 daily forecasts, 4,078 lacked an eligible intraday window. Unique symbol and date matches covered only 43.69%. The LSTM predicted sell 2,748 times and caught 17 of 778 actual buys. The original combination caught 272 and daily V2 caught 469.

We used the fixed probabilities and decisions from the [daily test archive](../v2.md) and excluded the later live refit. Intraday inputs end with the 17:55–18:00 bar. Daily inputs include the official close and available news, so the blend must wait for those inputs. Differences in timing and training history prevent us from isolating the effect of sampling frequency.

## Direction of the next five-minute close

The November 23–December 15 test covers 206,396 observations on 526 stocks across 17 sessions. Any rise means buy, a flat close means hold and any decline means sell. This target differs from the five-session thresholds.

| Method | Accuracy | Buy precision | Buy recall | Buy F1 |
|---|---:|---:|---:|---:|
| Reverse last move | 44.94% | 44.41% | 49.08% | 46.63% |
| XGBoost | 49.81% | 48.00% | 40.40% | 43.87% |
| LightGBM | 49.71% | 47.31% | 42.29% | 44.66% |
| LSTM | 49.86% | 47.76% | 41.24% | 44.26% |
| Three models, standard decision | 49.88% | 47.69% | 41.52% | 44.39% |
| Rule chosen on validation | 49.56% | 45.41% | 55.43% | 49.92% |
| Additional buy experiment | 47.88% | 42.96% | 74.85% | 54.59% |
| Always buy | 34.33% | 34.33% | 100% | 51.11% |

The selected blend gave XGBoost and LightGBM 37.5% each and the LSTM 25%. Multiplying the buy score by 1.15 caught 39,268 of 70,848 rises. The exploratory rule caught 53,027, with 70,395 incorrect calls among 123,422 predicted buys. Precision measures the share of buy calls that were correct. Recall measures the share of rises detected. F1 is their harmonic mean. We did not measure costs, slippage or portfolio returns.

The [İZÜ study](https://openaccess.izu.edu.tr/server/api/core/bitstreams/53c85038-7ea0-44a0-ba72-ba675956876f/content) inspired the five-minute interval, 50-bar window and four-layer LSTM. This implementation uses native five-minute bars, 50 units per layer, 2% dropout, three output classes and an auxiliary return regression. Next-price mean absolute percentage error was 0.22490% for the LSTM and 0.22463% when carrying the last price forward. Low price error alone says little about direction.

## Design and data checks

- yfinance returned 3,222,324 rows for 628 of 631 symbols over 60 sessions from September 22 to December 15, 2026. ISATR, ISKUR and UMPAS had no data. Following [BIST trading hours](https://www.borsaistanbul.com/piyasalar/pay-piyasasi/islem-saatleri), we kept bars beginning at 10:00–17:55 Istanbul time, excluding 37,436 outside the window and 145 without positive volume.
- Checks covered timestamps, price and volume validity, symbol changes, delistings and labels. We found no duplicates and flagged 301 consecutive price moves above 8% for review without automatically removing them. Current listings introduce survivorship bias.
- We kept gaps and left 4,811 windows without a valid next bar unlabeled. Each feature window requires 50 uninterrupted bars in one session, reducing coverage early in the day, on half days and for illiquid stocks. Timestamps denote bar starts. Signals are computed only after completion.
- Training outcomes precede November 2. Validation outcomes precede November 23. We removed 2,454 five-session rows crossing boundaries. The five-session train/validation/test counts are 7,128 / 3,136 / 3,164. Five-minute counts are 375,877 / 220,060 / 206,396. Overlapping windows and same-day price moves are dependent.
- Initial selection weighted accuracy 50%, macro F1 20% and buy F1 30%. We preferred candidates with buy recall of at least 40%. No initial five-session candidate met that threshold. See the [five-minute](minute_validation.json) and [five-session](matched_validation.json) validation records.

**Exploratory follow-up.** After seeing the initial test results, we reselected costs on validation, requiring 60% buy recall and 15% each for hold and sell. The score weighted buy F1 50%, macro F1 25% and accuracy 25%. No standalone five-session LSTM qualified. Ensemble sell recall dropped to 12.66% on test. This change needs evaluation on fresh dates.

## Reproduce the experiment

The original local demo archive included the price snapshot, daily V2 predictions, models and outputs. Raw inputs and weights are excluded from Git. Keep the data archive private. Install dependencies from the project root in a Python 3.12 environment.

~~~powershell
python -m pip install -r requirements-deep.txt -r requirements-dev.txt
cd bist-app-backend
python -m scripts.intraday_replay
python -m scripts.intraday_replay --task minute
python -m scripts.intraday_report
python -m pytest -q tests/test_intraday.py
~~~

The replay commands check SHA-256 digests and compare CPU predictions for THYAO on December 1, 2026 with stored results. Run full training in a separate working copy because it replaces outputs. The original training used CUDA, so hardware changes can cause small numerical differences.

~~~powershell
python -m scripts.intraday_prepare --snapshot 2026-12-15
python -m scripts.intraday_train
python -m scripts.intraday_evaluate
python -m scripts.intraday_calibrate
python -m scripts.intraday_report
~~~

For newer observations, run `python -m scripts.intraday_download` after 19:00 Istanbul time. The provider returns a rolling window. Refresh the calendar, daily prices and test predictions to the same cutoff and define split boundaries before evaluating a new period.
