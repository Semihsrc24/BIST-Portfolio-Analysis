# KAP disclosures and forecast accuracy

December 15, 2026 · [Data audit](kap_data.json) · [Financial reports and disclosures](kap.json) · [Calibration](calibration.json) · [Market breadth](breadth.json)

Adding KAP disclosures to calibration reduced the number of correct predictions by 18. Calibration alone got 2,594 of 6,417 right (40.42%). The combined model got 2,576 right (40.14%), compared with 39.86% for the earlier hybrid on the same 42 stocks. On the 30-stock watchlist it got 1,761 of 4,545 right. The target was 60%.

| Change to the monthly hybrid | Correct | Overall accuracy | 30-stock accuracy | Macro F1 | Log loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| Monthly price model and BERTurk | 2,558 | 39.86% | 37.95% | 0.397 | 1.0844 |
| Balance sheet ratios only | 2,523 | 39.32% | 36.68% | 0.389 | 1.0861 |
| Material disclosures only | 2,512 | 39.15% | 36.96% | 0.389 | 1.0871 |
| Both KAP sources with a linear adjustment | 2,490 | 38.80% | 36.08% | 0.383 | 1.0886 |
| Market breadth and Extra Trees | 2,445 | 38.10% | 35.09% | 0.375 | 1.0923 |
| Calibration | 2,594 | 40.42% | 39.36% | 0.373 | 1.0906 |
| KAP model with release-week timing | 2,569 | 40.03% | 38.13% | 0.389 | 1.0832 |
| Calibration and KAP model | 2,576 | 40.14% | 38.75% | 0.36 | 1.0875 |

Evaluation covered 156 trading days from April 21 to December 4, 2026. A gain of at least 2% by the fifth close means buy, a decline of at least 3% means sell and the rest mean hold. No prediction was filtered by confidence or data availability. All 6,417 observations had an eligible financial statement and 5,751 had a material disclosure within 30 days. Always predicting hold yielded 36.90% overall accuracy and 38.72% on the watchlist.

## Interpreting the difference

Stocks share market movements and five-session targets overlap. We resampled consecutive ten-session blocks 4,000 times, keeping each day's stocks together. The approximate 95% interval for combined accuracy was 36.74%–43.46%. The gain over the previous model was 0.28 percentage points, with an interval of −3.10 to +3.45 points. This includes zero and omits model-selection uncertainty.

The combined model predicted hold more frequently. Macro F1 fell from 0.397 to 0.36. Rows show actual classes and columns show predictions.

| Actual class | Sell | Hold | Buy |
| --- | ---: | ---: | ---: |
| Sell | 548 | 1,419 | 415 |
| Hold | 305 | 1,669 | 394 |
| Buy | 392 | 916 | 359 |

| Condition | Observations | Previous hybrid | Calibration and KAP |
| --- | ---: | ---: | ---: |
| First 7 days after a report | 696 | 37.50% | 35.92% |
| Other days | 5,721 | 40.15% | 40.66% |
| Material disclosure in the last 7 days | 3,001 | 40.45% | 40.79% |
| No material disclosure in the last 7 days | 3,416 | 39.34% | 39.58% |

The first two rows group observations by financial statement date. The final two group them by material disclosure. Summing the four rows counts each observation twice.

## Sources and validation

- We matched 88 firms against the [KAP company list](https://www.kap.org.tr/tr/bist-sirketler). The local archive covers December 15, 2025 to December 14, 2026 with 9,447 notifications, including 5,825 material disclosures. Company and notification ID pairs were unique. Earlier disclosures are outside this archive.
- All 410 financial reports were present and passed format and amount checks. Consolidated statements, standalone filings and corrections remain separate. The latest reporting period was Q3 2026 for 87 companies and Q2 2026 for KONTR.
- The [THYAO filing](https://www.kap.org.tr/tr/Bildirim/1691983) and [consolidated AKBNK report](https://www.kap.org.tr/tr/Bildirim/1688323) provided spot checks against API amounts. Values retain their TRY, thousand TRY or million TRY units. For banks, domestic and foreign currency columns are summed. Assets must reconcile with liabilities and equity.
- Revenue and profit accumulate from the start of the year. The ten ratios cover annual revenue growth, asset growth since the previous statement, equity share, liabilities to equity, current and cash ratios, net and gross margins, profit to assets and profit change to assets. Missing values and nonpositive denominators leave a ratio undefined. Net margin was available in 309 reports and the current ratio in 338. Some banking statements omit revenue or current assets.
- BERTurk scores disclosure summaries, falling back to titles. Sentiment equals positive probability minus negative probability. Features include counts over seven and 30 days, average sentiment and recent dividend, buyback, contract or capital announcements. Headline accuracy has not been independently verified on disclosures.

## Timing controls

1. Select the latest period published before the forecast date in Istanbul time. Prefer consolidated accounts and the latest revision available then. Never backdate corrections. Statements expire after 185 days.
2. Monthly fits use only outcomes known before the first prediction date. Training excludes 18 stocks outside the 70-stock training list. Calibration uses 67,892 out-of-period predictions over 48 months starting in 2023. Each month uses only previously resolved predictions. KAP training starts 30 calendar days after the first disclosure.
3. Regularized multinomial logistic regression adjusts log class probabilities. The first layer learns from historical technical-model errors. The second uses ratios, disclosures and the first seven days after a report. Each adjustment is bounded at ±0.25. The live coefficients were refitted after evaluation.
4. Earlier experiments informed the technical model settings. The 2023–2025 calibration history is development data. Current listings, missing past constituents and revised prices may bias estimates. The build fitted after the December 14 close has no independent forward results. Earlier forecast logs are retained.

## Run the historical demo

The demo archive includes processed tables and coefficients. The stock detail view links to financial reports, ratios and the last three material disclosures. The offline version uses precomputed sentiment and local trading dates and needs only the root `requirements.txt`. Run in PowerShell from the backend directory.

~~~powershell
$env:BIST_OFFLINE="1"
$env:BIST_MODEL_VARIANT="current"
$env:BIST_KAP_MODEL="1"
$env:BIST_SERVE_WEB="1"
python -m uvicorn package.main:app --port 8001
~~~

[Open the demo](http://127.0.0.1:8001/) and create a local test account. The interface shows archive dates. The one-day chart displays the last two closes. The news screen uses archived disclosures and opening source links requires internet access. Alert polling is paused.

For live news, complete the [BERTurk setup](deep_learning.md), set `BIST_OFFLINE=0` and restart the server. The historical `BIST_KAP_MODEL` options were `0` for the previous model, `calibration` for calibration alone and `1` for both adjustments. Check `calibrated` and `kap.applied` in the response. Offline mode uses local prices and KAP files without external news. This release's coefficients applied December 14–21, 2026. The interface warned about stale data and reverted to the previous model after expiration.

To rescore the demo files offline, run the following commands.

~~~powershell
python -m scripts.train_kap
python -m scripts.breadth
python -m scripts.calibrate
python check_stats.py
~~~

To refresh the archive, first [update the prices and base model](deep_learning.md). Recreating the original panel requires `scripts.rolling` with original news and price files. The demo excludes raw news and KAP pages. The initial download requires network access and BERTurk.

~~~powershell
python -m scripts.collect_kap
python -m scripts.kap_sentiment
python -m scripts.parse_kap
python -m scripts.rolling_calibration
python -m scripts.train_kap
python -m scripts.calibrate
~~~

After the notification list exists, `python -m scripts.collect_kap --resume` resumes an interrupted download without discarding existing files. Restart the server after changing data or weights.
