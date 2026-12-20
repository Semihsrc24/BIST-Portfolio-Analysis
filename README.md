# BIST-Portfolio-Analysis

A Flutter client and FastAPI backend for tracking Borsa İstanbul portfolios, watchlists, price alerts and company disclosures. The research models rank stocks by expected return relative to the market. **Automated trading is disabled.**

The default V4 model ranks stocks over ten trading sessions. V3 is an experimental 60-minute model. Both use local data archives. The repository includes source code, tests and research results. You need the data files and trained weights listed below to serve rankings.

## Research results

| Model | Evaluation | Main result | Limitation |
| --- | --- | --- | --- |
| [V4 · Two-week rankings](bist-app-backend/reports/v4/README.md) | 2025–2026 | Net return of −13.0% vs. −22.1% for the equal-weighted Liquid-100 | The passive BIST 100 gained 9.4% over the same period. |
| [V3 · Hourly rankings](bist-app-backend/reports/v3/README.md) | 17 held-out sessions | The top five stocks returned 5.15% before costs. | Net return fell to −12.86% after commissions and the estimated spread. |
| [V2 · Five-session classification](bist-app-backend/reports/v2.md) | 279,046 observations | The validation-selected ensemble reached 39.80% accuracy. | Most predicted buys missed the return threshold. |

### V4 and portfolio turnover

We tested weekly and biweekly open-to-open rankings on daily records for 631 stocks from 2000 to 2026. The LightGBM model uses 59 features available at decision time. We selected `h10_huber_liq` on 2023–2024 data and fixed the rules before testing. The model's daily Spearman rank correlation with subsequent excess returns averaged **0.0950** across all stocks and **0.0792** among the 100 most liquid.

The portfolio holds ten stocks and retains existing positions while they remain eligible and rank in the top 20. This reduced turnover from 52% to 29.5%. At 15 basis points per side, costs fell to 8.8 basis points per holding period. Net return improved from −23.3% to −13.0%, beating the equal-weighted Liquid-100 by 9.1 percentage points. A separate cost model using half a BIST tick and a 5 bp commission per side produced −11.66%.

Exposure to low-volatility stocks made performance sensitive to changes in market conditions. One starting schedule gained 37.4% in 2025 and lost 53.9% in 2026. In US dollars the strategy returned −40.0% over the test period, compared with −24.5% for the BIST 100.

[Validation results](bist-app-backend/reports/v4/validation.json) · [Test results](bist-app-backend/reports/v4/test.json)

### V3 and intraday costs

V3 asks which of 628 stocks will outperform the average stock over the next hour. The LightGBM Huber model (`huber_31`) uses 41 features. Its information coefficient (IC) was 0.0861 overall and 0.0664 for the most liquid 150 stocks. On December 16–17, the forward test produced ICs of 0.1138 and 0.1378 respectively.

The top-five portfolio earned 10.1 bp per hour above the equal-weighted benchmark before costs. The benchmark lost 6.72% overall. Estimated round-trip costs averaged 15.8 bp, enough to eliminate the advantage. The strongest 0.1% of earlier five-minute buy signals were 80.2% directionally correct but had a median share price of TRY 0.71, cost 160.2 bp per round trip and lost 135.8 bp net. Positive language in 339 intraday KAP disclosures did not predict excess returns consistently over 30 or 60 minutes.

[Hourly results](bist-app-backend/reports/v3/test.json) · [Buy signal audit](bist-app-backend/reports/v3/old_signal_costs.json) · [Disclosure study](bist-app-backend/reports/v3/kap_events.json)

## Local setup

We tested with Python 3.12 and Flutter 3.41.5. Training data, model weights and compiled web assets are excluded from Git. Older V2 demo archives do not include V4.

| Variant | Files required under `bist-app-backend/` |
| --- | --- |
| V4 | `saved_models/v4/model.txt`, `saved_models/v4/policy.json`, `data/v2/prices.csv.gz` and `data/v2/calendar.csv` |
| V3 | `saved_models/v3/` and `data/intraday/v3/` |

See the [V4 experiment](bist-app-backend/reports/v4/README.md) for training steps and the [model archive](bist-app-backend/reports/model_archive.md) for file checks and backups. V4 does not require PyTorch or Transformers.

From the project root in PowerShell, run the following commands. Skip installation and the web build if they are already up to date.

~~~powershell
if (!(Test-Path .venv)) { python -m venv .venv }
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Set-Location bist_mobile_app
flutter pub get
flutter build web --release --no-web-resources-cdn
Set-Location ..\bist-app-backend
$env:BIST_OFFLINE="1"
$env:BIST_SERVE_WEB="1"
$env:BIST_MODEL_VARIANT="v4"
..\.venv\Scripts\python.exe -m uvicorn package.main:app --host 127.0.0.1 --port 8001
~~~

[Web app](http://127.0.0.1:8001) · [API documentation](http://127.0.0.1:8001/docs) · [Model status](http://127.0.0.1:8001/rankings/status) · [Mobile setup](bist_mobile_app/README.md)

Offline mode disables alert polling and live price requests. Set `BIST_OFFLINE=0` to allow live data on the market screen. V4 uses the last archived session in either mode. Restart the server after refreshing the archive.

Use `bist-app-backend/.env.example` as the configuration template. Set `JWT_SECRET` for persistent sessions. News sources include Google News RSS and optional NewsAPI access. Keep API keys and SQLite databases private. Check older Git history for credentials and databases before sharing it. The alert scheduler assumes a single server process.

## Read the API output

- `BIST_MODEL_VARIANT=auto` selects V4 if its policy file exists and falls back to V2 otherwise. Set it to `v4` to require V4. Incomplete or corrupt files make analysis unavailable.
- `GET /rankings/status` reports the active model and trading status. `GET /rankings/v4`, `GET /rankings/v4/{symbol}` and `GET /rankings/v3` return archived rankings. Check `as_of` for the data date.
- With V4, `GET /analyze/{symbol}` and `GET /signals/all` return `model_mode="ranking"`, `all_rank`, `all_count`, `liquid_rank`, `liquid_count`, `score_bps` and `trade_enabled=false`. The list orders tracked stocks by overall rank. Stocks outside the Liquid-100 have no liquid rank.
- The score estimates relative return in basis points. One hundred basis points equal one percentage point. V4 excludes news and KAP inputs. Only the legacy classifiers return buy, hold and sell probabilities. Historical `trade=true` values record a validation rule and do not enable trading.
- Update the Flutter client with the API. Older builds may treat missing fields as zero or as a hold signal.

## Earlier experiments

### Five-minute forecasts

We trained XGBoost, LightGBM and a four-layer LSTM on 3,184,743 cleaned five-minute bars from 628 stocks. On 206,396 test examples the ensemble achieved 49.56% direction accuracy, 49.92% buy F1 and 55.43% buy recall. A reversal rule reached 44.94%.

For a five-session target on the same 3,164 stock-date pairs, the daily model reached 34.77% accuracy, the intraday model 40.80% and the combination 41.02%. An always-sell rule reached 41.43% in that short window.

[Experiment and thresholds](bist-app-backend/reports/intraday/README.md) · [Offline report](bist-app-backend/reports/intraday/portfolio.html) · [Data audit](bist-app-backend/reports/intraday/audit.json)

### News and market data

On December 16–17, 2026, LightGBM combined Turkish news sentiment, disclosures, financial ratios and price features with PatchTST and Temporal Fusion Transformer predictions. Across 24,350 predictions for 418 stocks, accuracy was 50.97%. A buy-focused decision rule produced 53.28% buy F1 and 75.35% buy recall at 48.64% overall accuracy.

[Forward report](bist-app-backend/reports/forward/portfolio.html) · [Design and limitations](bist-app-backend/reports/forward/README.md) · [Results](bist-app-backend/reports/forward/test_rss.json)

A second hybrid used CatBoost and TCN + GRU with company trends, news, disclosures, financial ratios, gold, oil, exchange rates and market indicators. It reached 50.64% vs. 51.15% for the earlier hybrid after aligning the market average. On 2,940 new observations on December 18, the figures were 49.39% and 48.61%. One partial session cannot establish a persistent advantage.

[Global report](bist-app-backend/reports/global/portfolio.html) · [Aligned comparison](bist-app-backend/reports/global/reference.json)

### V2 classification · December 15, 2026

Of 2,207,079 cleaned daily records, 1,979,513 had valid labels. Five-session returns of at least 2% counted as buys, returns of −3% or less as sells, and the rest as holds. The table includes every eligible test observation in 2025–2026.

| Method | Accuracy | Buy precision | Buy recall | Buy F1 |
| --- | ---: | ---: | ---: | ---: |
| XGBoost | 39.40% | 36.83% | 48.41% | 41.83% |
| LightGBM | 39.37% | 36.59% | 50.27% | 42.35% |
| LSTM | 40.69% | 38.21% | 38.23% | 38.22% |
| Validation-selected ensemble | 39.80% | 36.61% | 55.74% | 44.19% |
| Always buy | 33.49% | 33.49% | 100% | 50.17% |

The model missed the 85% target. The refit that includes newer closes has no forward score yet. All results are for research.

[Class metrics](bist-app-backend/reports/v2_results.json) · [Data quality](bist-app-backend/reports/v2_data.json) · [Test suite](bist-app-backend/tests)

## Run the tests

Use an activated Python environment at the project root. `check_stats.py` prints historical V2 metrics. See the [research notes](AGENTS.md) and [BERTurk study](bist-app-backend/reports/deep_learning.md) for older experiments.

~~~powershell
python -m pip install -r requirements-dev.txt
Set-Location bist-app-backend
python -m pytest -q
python check_stats.py
Set-Location ../bist_mobile_app
flutter pub get
flutter test
flutter analyze
~~~
