# Hybrid models for five-minute stock direction

[Offline overview](portfolio.html) · [Decision weights](policy.json) · [Initial test](test.json) · [Test with RSS](test_rss.json) · [Walk-forward validation](walk.json) · [Costs](simulation.json)

The target compares consecutive five-minute closes. A higher price means buy, the same price means hold and a lower price means sell. Accuracy counts every eligible stock prediction. Headline classification accuracy and the daily five-session V2 task are separate measures.

## Forward test on December 16–17, 2026

We requested 631 symbols. ISATR, ISKUR and UMPAS returned no data. Of the remaining 628, 418 had 50 consecutive bars and valid consecutive closes in the same session. We scored all 24,350 eligible observations without confidence filtering.

| Decision rule | Correct | Accuracy | Buy F1 | Buy recall | Buy precision |
|---|---:|---:|---:|---:|---:|
| Previous ensemble | 12,149 | 49.89% | 49.61% | 58.50% | 43.06% |
| Previous buy-focused rule | 11,639 | 47.80% | 52.45% | 74.86% | 40.36% |
| New technical LightGBM | 12,410 | 50.97% | 45.78% | 46.00% | 45.57% |
| Hybrid | 12,411 | 50.97% | 45.54% | 45.21% | 45.87% |
| Buy-focused hybrid | 11,845 | 48.64% | 53.28% | 75.35% | 41.21% |

The models missed the 85% accuracy target. The buy-focused hybrid detected 5,705 of 7,571 rises, but 8,139 of 13,844 buy calls were wrong. One additional correct prediction over technical LightGBM gives little evidence of a news effect. The previous ensemble also used a different training period and different inputs.

## Contribution of news

The V2 Turkish TF-IDF logistic regression gives a positive-minus-negative probability spread. Inputs include the latest stock-specific news score within three days and the latest KAP disclosure sentiment within seven days. We averaged simultaneous releases. The latest statement within 180 days supplies equity ratio, current ratio, net margin, return on assets and sales growth. Publication must precede the bar start. LightGBM handles missing values internally.

The initial news archive ended December 15, yielding 50.98% hybrid accuracy. We added 610 RSS headlines for 29 symbols using historical publication times, leaving training, thresholds and sample keys fixed. Retrospective retrieval cannot establish when a headline first reached the system.

News matched 2,714 predictions, disclosures 2,866 and equity ratios 7,176. Masking news changed 119 buy probabilities and two decisions, yielding 50.98% accuracy. For the buy-focused hybrid it changed 269 probabilities and no decisions. Limited coverage, survivorship bias, correlated stocks and overlapping windows restrict interpretation.

## Model selection

Of 802,333 examples in 2026, training used 683,317 and validation used 119,016 over the last ten sessions, December 2–15. We recorded decisions and model SHA-256 digests before reviewing the next two sessions.

The [2023 minute archive](https://huggingface.co/datasets/umarigan/stock_intraday_data) contains 3,177,810 rows. We removed four duplicates, 33,513 conflicting timestamp rows, incomplete groups and invalid prices. The ratio of the last complete intraday price to the archived daily price had to remain within a 10% tolerance across at least five dates. Only the extended LightGBM training set used the resulting 36,192 labels from 161 stocks. This archive does not provide continuous multiyear intraday coverage.

- **Standard hybrid.** Extended LightGBM contributes 50%, PatchTST 25% and a Temporal Fusion Transformer (TFT) 25%.
- **Buy-focused hybrid.** Current-period LightGBM and TFT each contribute 50%. The two neural models are compact single-horizon classifiers. The TFT variant uses variable selection, an LSTM, gated residual connections and attention.
- **Rule selection.** Each of two blends had 21 cost settings. One rule maximized accuracy. The other required 60% buy recall and at least 20% recall for every class, then weighted accuracy and buy F1 at 40% each and macro F1 at 20%. The selected multipliers were 0.85 for sell and 1.20 for buy.

## Additional TCN + GRU experiment

After reviewing the first test, we trained a separate model on 683,317 examples. Four causal convolution layers feed a GRU and attention layer. The final layer includes news and KAP sentiment, five financial ratios and availability indicators. We selected the [decision policy](tcn_policy.json) on ten validation sessions.

| Method | Accuracy | Buy F1 | Buy recall | Buy precision |
|---|---:|---:|---:|---:|
| TCN + GRU | 50.80% | 45.29% | 45.23% | 45.34% |
| 75% TCN + GRU and 25% LightGBM | 50.81% | 44.60% | 43.52% | 45.74% |
| Buy-focused equal-weight blend | 48.90% | 53.24% | 74.71% | 41.35% |

The [December 16–17 comparison](tcn.json) is exploratory. A [partial session on December 18](partial.json) yielded 300 observations for 30 stocks by 15:00. News ended December 17. The 75% TCN + GRU and 25% LightGBM blend made 151 correct calls (50.33%). Its buy-focused counterpart detected 75 of 76 rises but made 180 false calls out of 255. We kept the smaller universe, different market average and partial day separate.

## Trading costs

Expanding-window LightGBM retraining over three ten-session periods produced 49.89% accuracy on 396,091 predictions. The simulation assigned 1/631 of capital to each buy from the next bar's open to its close. Missing prices prevented trades and unused capital remained in cash. The simulation omitted latency, liquidity, price limits and market impact.

Over 30 sessions, gross compounded return was 2.89%. At 5 bp per side, net return and maximum drawdown both reached −16.96%. The unannualized daily Sharpe ratio was −3.35 at a zero risk-free rate. Over the two separate forward sessions, net returns were −1.07% for the hybrid and −2.16% for the buy-focused rule. We report no Sharpe ratio for that short period.

## Local reproduction

Check PatchTST and TFT against the [recorded digests](policy.json). See [model availability and backups](../model_archive.md). Reports remain readable without weights. Install `requirements-deep.txt` and `requirements-dev.txt` in a Python 3.12 environment and work from `bist-app-backend`. To regenerate the shareable overview from aggregate JSON alone, run the following command.

~~~powershell
python -m scripts.forward_report
~~~

Full reproduction requires the V2 daily archive, December 15 matrices, previous models and December 16–17 price snapshot. The Yahoo Finance window changes over time. Without local archives, use `scripts.forward_download` for prices and `scripts.forward_news` for headlines. Run in a separate working copy because the scripts replace research outputs.

~~~powershell
python -m scripts.forward_legacy
python -m scripts.forward_trees
python -m scripts.forward_deep
python -m scripts.forward_select
python -m scripts.forward_score
python -m scripts.forward_score --supplement
python -m scripts.forward_sim
python -m scripts.forward_tcn
python -m scripts.forward_download --partial
python -m scripts.forward_tcn_score
python -m scripts.forward_report
python -m pytest -q
~~~
