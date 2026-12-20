# Data quality and model evaluation

[December 14 update on neural models and monthly retraining](deep_learning.md)

## Expanded training and the control group

We downloaded 160,707 price records covering up to 15 years for 48 symbols. We found no exact duplicates or conflicting keys and excluded 3,053 zero-volume rows and eight inconsistent prices. ENKAI and SAHOL already appeared in earlier groups. Excluding both and reserving dates after April 20, 2026 left 142,723 additional price records. After indicator and target windows, we added 133,109 labels from 46 companies to 54,411 from the original 24. The last training outcome was April 20. The sample favors companies still trading today.

The refit kept the same 34 features and time-validated settings. We fitted the news adjustment on 5,390 earlier validation forecasts with headlines. The revised version uses the age-weighted difference between positive and negative probabilities to reduce dependence on provider-specific news volume.

| Same 3,609 predictions on 24 stocks | Accuracy | Macro F1 |
| --- | ---: | ---: |
| Previous hybrid | 35.47% | 0.294 |
| Expanded training with all news inputs | 35.88% | 0.304 |
| Expanded training with sentiment spread | 36.85% | 0.313 |
| Spread and inverse square-root class weights | 36.27% | 0.356 |

The default hybrid chooses the most probable class. It identified just 54 of 1,268 sells in the first group. Class weighting raised that to 299 but reduced overall accuracy, so it remained experimental. See [expanded results](expanded.json) and [decision rules](decisions.json).

From April 21 to December 4, 2026, the 24 original stocks plus six additions produced 1,696 correct predictions out of 4,545 (37.32%). After fixing the model, we evaluated 12 other stocks on the same dates. Of 1,872 predictions, 723 were correct (38.62%) and 260 had news. Across all 42 stocks, the hybrid scored 2,419/6,417 (37.70%), prices alone 2,437/6,417 (37.98%) and always holding 2,368/6,417 (36.90%).

We revised the model after reviewing the first two groups. The [12-stock control](control.json) tests company coverage within the same market period. Shared dates and overlapping five-session windows make observations dependent.

## Original 24-stock data audit

We standardized tickers to uppercase with a consistent `.IS` suffix and keyed rows by symbol and date. Exact price and volume duplicates count once. Conflicting keys are excluded in full. Raw files remain unchanged.

| Source | Rows | Duplicates | Conflicting rows | Zero volume | Retained |
| --- | ---: | ---: | ---: | ---: | ---: |
| 10 years | 60,469 | 0 | 0 | 972 | 59,497 |
| 3 years | 19,803 | 0 | 0 | 64 | 19,739 |
| Previous training table | 19,133 | 0 | 0 | 17 | 19,116 |
| Two years for an independent forward test | 12,000 | 0 | 0 | 156 | 11,844 |

The previous training table was audited only for prices and volumes. We rebuilt labels. All 19,739 valid keys from the three-year file also occurred in the ten-year file, within relative tolerance 10⁻⁶ and absolute tolerance 10⁻⁸ for OHLCV. We kept those datasets separate.

The ten-year file spans April 20, 2016 to April 20, 2026. Dates, finite OHLCV, nonnegative volume and price ranges passed checks. High and low differed on 63 zero-volume rows. SASA accounted for all 156 zero-volume rows in the forward file. Zero volume alone does not establish a permanent delisting.

| Change between consecutive valid closes | 1st percentile | 25th | Median | 75th | 99th |
| --- | ---: | ---: | ---: | ---: | ---: |
| 10 years | −6.74% | −1.21% | 0% | +1.42% | +7.76% |
| 3 years | −6.82% | −1.44% | 0% | +1.59% | +8.06% |

Fourteen absolute moves exceeded 20%. AYGAZ on September 1, 2022 (+72.53%) and HEKTS on September 9, 2024 (−64.85%) warrant review for corporate actions and gaps. We kept extremes pending those checks. Closing-price returns exclude dividends.

### Delistings and ticker changes

The [Borsa İstanbul records](https://borsaistanbul.com/veriler/pay-piyasasi-verileri) contained 183 delistings and 168 ticker changes on December 14, 2026. See the [local event table](../data/symbol_events.json), [update script](../scripts/update_symbols.py) and [KOZAL announcement](https://www.kap.org.tr/tr/Bildirim/1519372). KOZAL became TRALT on November 24, 2025.

- Current requests exclude known permanent delistings. Valid history before a dated delisting remains available for training. Missing dates stay unknown.
- Network failures and temporary suspensions do not count as delistings. Live signals require the previous weekday close in Istanbul time, which can suppress valid signals after a holiday. Suspension coverage is incomplete.
- No permanent delisting matched the original 24 tickers. Historical index membership, reused codes and complete delisted histories remain outside the study. Survivorship bias may remain.

## Price model

We compute 34 features per stock using information through the decision day. The longest average needs 200 valid closes. A five-session gain of at least 2% means buy, a loss of at least 3% means sell and the rest mean hold. A missing common date invalidates the window. A date absent for every stock is undetectable by this check.

We reserved the last 20% by trading date and removed 120 crossing targets. Of 54,411 labeled rows, 43,353 remained for development and 10,938 for the first test. Each of three expanding training windows ended before the next validation period.

- The previous model weighted sell, hold and buy at 1.7, 1.0 and 1.1 using 20 inputs. The new model selects the highest probability. Random Forest uses the original 20 inputs.
- Among six XGBoost and LightGBM settings, the 34-feature average reached 42.95% validation accuracy. Adjusting probabilities using realized class frequencies from 180 closes raised it to 45.02%. Selected strength was 0.75 and temperature 1.25.
- The best of three [market-index variants](market_experiment.json) with BIST 100 and lagged USD/TRY reached 40.65% and stayed outside the service.
- From June 12, 2024 to April 13, 2026, accuracy was 35.93% for the previous model, 38.14% for the new price model and 39.20% for always holding. We refitted with outcomes known through April 20, 2026.

## Headline sentiment

The [ITU Perceptron Turkish finance corpus](https://huggingface.co/datasets/ituperceptron/turkish-financial-sentiment-256k) contains 255,849 dated entries with provider sentiment labels. We normalized headlines and removed training duplicates.

| Sentiment model | Value |
| --- | ---: |
| Training headlines, 2018–2020 | 84,294 |
| Evaluation headlines, 2021 | 29,603 |
| TF-IDF unigrams and bigrams | 50,000 |
| Majority-class accuracy | 68.21% |
| Logistic regression accuracy | 76.81% |
| Macro F1 | 0.693 |

Sentiment accuracy measures headline classification separately from price movements. We match each headline to one company only and deduplicate within the 72 hours preceding midnight on the price date in Istanbul. Same-day and future headlines are excluded. Weight halves every 24 hours.

Inputs include average sentiment spread, neutral probability, log headline count and availability. On 5,390 past validation observations with news, we fitted coefficients to adjust log probabilities using L2-regularized multiclass log loss. The last fusion outcome was June 11, 2024. Rows without news keep their price probabilities. From June 12, 2024 to July 1, 2025, 1,601 of 6,264 observations matched news. Accuracy rose from 37.13% to 37.34%.

## 2026 results

Forecasts span April 21 to December 4, with the last outcome on December 11. Google News RSS supplied 6,897 matched headlines for 30 stocks. Incomplete historical coverage, approximate timestamps, revisions and search ranking limit retrospective analysis. We had seen these dates during development. The six additional stocks were held out but shared the same dates.

| 3,609 examples on 24 stocks | Accuracy | Macro F1 | Macro ROC AUC | Log loss ↓ |
| --- | ---: | ---: | ---: | ---: |
| Fixed priors, always hold | 38.38% | 0.185 | 0.500 | 1.140 |
| Random Forest | 33.47% | 0.334 | 0.530 | 1.104 |
| Previous model | 32.89% | 0.328 | 0.529 | 1.127 |
| Current price model | 36.71% | 0.308 | 0.546 | 1.108 |
| Hybrid | 35.47% | 0.294 | 0.537 | 1.117 |

Of 2,312 examples with news, 255 changed decisions. Price-only accuracy was 36.63% and hybrid accuracy 34.69% in that subset. Across the original group the hybrid identified only 23 of 1,268 actual declines. News matched 587 of 936 examples for six added stocks. Their price, hybrid and always-hold accuracies were 38.25%, 38.78% and 40.06%.

| Hybrid class probability threshold | Retained | Correct | Accuracy |
| --- | ---: | ---: | ---: |
| 40% | 2,326 | 824 | 35.43% |
| 45% | 654 | 232 | 35.47% |
| 50% | 92 | 40 | 43.48% |
| 55% | 12 | 8 | 66.67% |
| 60%, 65% or 70% | 0 | 0 | Undefined |

The 55% threshold covers only 0.33% of 3,609 observations. Those predictions cannot represent overall performance. Five-session targets overlap. No trading costs, slippage or strategy returns were measured. A stronger test would capture headlines at publication and hold the model fixed over new dates.

[Audit](data_quality.json) · [Validation](evaluation.json) · [Price comparison](forward.json) · [Sentiment](sentiment.json) · [Hybrid](hybrid.json)

Confusion matrices use actual classes as rows and predicted classes as columns in sell, hold, buy order.
