# BIST Portfolio Analysis · Developer and research notes

These notes record the deployed components, experiment results and constraints for future work. Keep project documentation in English.

## Application and research archive

The FastAPI backend lives in `bist-app-backend/package/`. The Flutter web and mobile client lives in `bist_mobile_app/`. Paths below are relative to the backend unless stated otherwise.

- **V4** is the current two-week ranking model (`h10_huber_liq`). With `BIST_MODEL_VARIANT=auto` and `saved_models/v4/policy.json` present, the API selects V4 for `/analyze/{symbol}`, `/signals/all`, `/rankings/v4` and `/rankings/v4/{symbol}`.
- **V3** serves experimental 60-minute rankings (`huber_31`) at `/rankings/v3` with `trade_enabled=false`. The `/rankings/status` endpoint reports model availability and digest checks.
- **Local inventory.** Earlier weights under `saved_models/{v2,intraday,forward,global,turkey}` and caches under `data/v2/matrix` and `data/intraday/{global,research,matrix,turkey,quotes,partial}` were removed from the research machine, freeing approximately 2.38 GB. The remaining local files include V3 and V4 weights, `data/v2/prices.csv.gz`, `data/v2/kap/`, `data/intraday/forward/`, `data/v4/` and `data/intraday/v3/`. Aggregate reports remain under `reports/`.

## Environment

Use Python 3.12.11 from the root environment (`.\.venv\Scripts\python.exe`) for training and tests. In Windows PowerShell 5.1, run commands on separate lines or use `;` as the separator.

| Root dependency file | Purpose |
| --- | --- |
| `requirements.txt` | LightGBM, XGBoost, FastAPI and core dependencies |
| `requirements-dev.txt` | pytest and httpx. The backend CI job installs this file and runs `pytest -q`. |
| `requirements-deep.txt` | PyTorch 2.8 and safetensors |
| `requirements-research.txt` | CatBoost and Optuna |

Package imports and core tests must work with development dependencies alone, including when PyTorch and CatBoost are absent. Keep `saved_models/`, `data/v2/`, `data/v4/`, `data/intraday/`, `data/forecasts/`, databases and ZIP archives out of Git. Track the JSON and Markdown reports.

## Experiment history

The [initial daily experiments](bist-app-backend/reports/README.md) used groups of 24–48 stocks. Later experiments expanded the universe, changed forecast horizons and compared rankings with direction classification.

| Experiment | Inputs and target | Evaluation | Interpretation |
| --- | --- | --- | --- |
| [Daily V2](bist-app-backend/reports/v2.md) | 631 stocks, 25% XGBoost, 25% LightGBM, 50% four-layer LSTM and TF-IDF news. Five sessions with +2% and −3% thresholds. | 39.80% accuracy on 279k examples | Buy F1 fell below the always-buy rule's 50.2%. Removing news left buy probabilities unchanged at six decimals. |
| [Intraday](bist-app-backend/reports/intraday/README.md) | 628 stocks, next five-minute close. XGBoost and LightGBM at 37.5% each, LSTM at 25%. | 49.56% accuracy on 206k examples | A simple flat-or-reverse rule reached 45.4%. Tick size explains much of the pattern. |
| [Forward hybrid](bist-app-backend/reports/forward/README.md) | 50% LightGBM, 25% PatchTST, 25% TFT with news, KAP and ratios. Additional TCN + GRU experiment. | December 16–17 accuracy 50.97%, or 50.98% with news masked | News covered 2,714 of 24,350 rows and changed two decisions. The 30-session simulation lost 16.96% at 5 bp per side. |
| [Global hybrid](bist-app-backend/reports/global/reference.json) | Optuna-tuned CatBoost and TCN + GRU, equal weights, with commodities, exchange rates, hourly indicators and Turkish news | 50.64% on December 16–17 and 49.39% on December 18 | A single market-wide direction forecast reached just 49.1% even with advance knowledge of the majority class. |
| [V3 buy audit](bist-app-backend/reports/v3/old_signal_costs.json) | Top 0.1% of five-minute buy probabilities, 207 signals | 80.2% direction accuracy, −135.8 bp net | Median price TRY 0.71, round-trip cost 160.2 bp, zero profitable trades. |
| [V3 rankings](bist-app-backend/reports/v3/README.md) | LightGBM Huber, 41 time-valid features, hourly excess return from the next open | Test IC 0.0861 overall and 0.0664 for the liquid 150. Forward IC 0.1138 and 0.1378. | Gross return 5.15% vs. −6.72% for the index. Costs of 15.8 bp per hour reduced net return to −12.86%. |
| [V3 disclosure study](bist-app-backend/reports/v3/kap_events.json) | 339 intraday KAP events, 30 and 60 minutes from the first subsequent bar | Positive tone at 60 minutes yielded +11.8 bp in training, −5.1 in validation and −11.4 in testing. | All groups lost 24–74 bp after costs. |
| [V4 rankings](bist-app-backend/reports/v4/README.md) | 59 inputs over 2000–2026, 5 or 10 sessions. Selected `top=10, keep=20`. | Test IC 0.0950 overall, 0.0792 for Liquid-100. Ten-offset net −13.0% vs. −22.1%, IR 0.32. | Turnover fell from 52% to 29.5% and costs to 8.8 bp. Passive XU100 gained 9.4%. Low-volatility exposure hurt in 2026. |

## Implementation map

- `package/v3.py` implements `tick_size`, `side_cost`, `partition`, `features`, `targets`, `liquid_mask`, `backtest` and `summary`. It covers costs, the 41 features, 60-minute returns and non-overlapping trades.
- `scripts/v3_prepare.py` reads `data/intraday/forward/*.csv.gz` and writes `data/intraday/v3/{x.npy, rows.npz, columns.json, codes.json}` and `reports/v3/data.json`.
- `scripts/v3_train.py` compares `binary_15`, `binary_63`, `huber_31` and `cost_aware_31`. It records the cost-adjusted ranking, `q90` and `q95` thresholds in `saved_models/v3/{model.txt, policy.json}` and `reports/v3/validation.json`.
- `scripts/v3_evaluate.py` verifies the digest before the November 23–December 15 test and December 16–17 forward evaluation. It writes `reports/v3/test.json`. The signal cost and disclosure studies use `scripts/v3_signal_cost.py` and `scripts/v3_kap_events.py`. Nine checks in `tests/test_v3.py` cover tick sizes, feature timing, session boundaries, missed entries, thresholds and publication times.
- `package/v4.py` builds the daily panel, 59 features, open-to-open targets, partitions, `backtest_hysteresis` and `perf_summary`. Run `scripts/v4_prepare.py`, `scripts/v4_train.py` and `scripts/v4_evaluate.py` for the six candidates, five baselines and digest-checked holdout. The V4 report includes XU100, USD, costs and retention effects. Four checks in `tests/test_v4.py` cover feature timing, target alignment, split boundaries and turnover on retained holdings.
- `package/services/ranking_service.py`, `package/routers/rankings.py` and `tests/test_rankings_api.py` implement and test the V4 and V3 API and digest checks.
- `data/forecasts/paper_2026-12-18.json` records V2, V3 and V4 paper forecasts at 17:25 on December 18, 2026.

## Research rules

1. Split chronologically. No future bars, full-sample scaling or execution at an already observed close. The first eligible entry is `open[t+1]`.
2. Select models, hyperparameters, portfolio sizes and thresholds on validation alone. Record the digest in `policy.json` before evaluating each test or forward period once. Do not tune against those outcomes.
3. For profitability claims, deduct at least 5 bp commission plus half a BIST tick per side.
4. Compare with reversal, momentum and equal-weight baselines and report net returns. The experiments do not support an 85% all-bar direction target.
5. For strategies that lose money after costs, keep `trade=false` and report the loss explicitly.

## What the experiments ruled out

Five-minute XGBoost, LightGBM, CatBoost, LSTM, PatchTST, TFT and TCN + GRU models clustered near 50%. Adding daily or hourly macro variables to five-minute samples did not resolve that limitation. Training on `excess > cost` selected tick size and volatility and reduced IC to about 0.006. Subtracting `2 × side_cost` from the score at decision time worked better. Full hourly turnover cost roughly 16 bp against 10 bp of gross excess return.

## Possible follow-up studies

- Compare 20–30 holdings combining low volatility and medium-term momentum with market-neutral portfolios or a cash allocation based on the 200-day XU100 trend. Low volatility led in validation and momentum in testing.
- For 20-session horizons, source historical point-in-time earnings multiples, book values, return on equity and cash flows. Current statements alone cannot reconstruct that history.
- For intraday work, investigate multiyear data, actual bid and ask levels, order books and trade flow.
- Keep the interface focused on research and relative rankings. V4 is the default and V3 is experimental. Neither issues guaranteed trading recommendations.
