# Neural networks and monthly retraining

> **Historical experiment.** The demo commands below belong to an earlier release. The current service supports `auto`, `v4`, `v2` and `base`. Check the [V4 setup](../../README.md) and [availability of archived weights](model_archive.md) first.

## Results

Training used PyTorch 2.8 on an NVIDIA RTX 4050. In [headline validation](bert.json), BERTurk reached 77.81% accuracy and 0.704 macro F1 on 29,603 headlines. TF-IDF reached 76.81% and 0.693 on the same sample.

The price evaluation includes every prediction from April 21 to December 4, 2026. The last target closed on December 11. The first accuracy column covers the 30-stock watchlist. The second adds 12 control stocks.

| Method | 4,545 predictions | 6,417 predictions | Overall macro F1 |
| --- | ---: | ---: | ---: |
| Trees | 37.54% | 37.98% | 0.347 |
| Previous hybrid | 37.32% | 37.70% | 0.340 |
| Price GRU | 35.45% | 35.59% | 0.323 |
| GRU with market inputs | 29.50% | 29.76% | 0.242 |
| TCN with market inputs | 32.04% | 30.95% | 0.258 |
| Trees and neural networks | 33.03% | 32.54% | 0.275 |
| Trees, neural networks and BERTurk | 32.52% | 32.16% | 0.271 |
| Trees and BERTurk | 37.54% | 37.99% | 0.347 |
| Monthly refit and BERTurk | 37.16% | 37.88% | 0.352 |
| Monthly refit, 90-day adjustment and BERTurk | 37.95% | 39.86% | 0.397 |

All three [networks](deep.json) reached their lowest validation loss in the first epoch. [Blend weights](sequence_fit.json) came from the first validation period. Including the networks reduced subsequent accuracy. The [two-stage classifier](two_stage.json) reached 36.78% with prices and 32.16% with market inputs.

The [monthly experiment](rolling.json) refitted on 70 stocks with outcomes available before the month's first prediction. Another 18 stocks stayed outside training. We smoothed 90-day class frequencies toward the training frequencies using 1,000 observations of prior weight. We multiplied probabilities by the square root of the recent-to-training frequency ratio and normalized again. BERTurk coefficients came from previous validation.

Without news, overall accuracy was 39.75%. News added seven correct predictions. Always holding scored 36.90% on 42 stocks and 38.72% on the watchlist. We tested new approaches after viewing this period, so the results are exploratory.

## Updated archive and forward logging

The original local file `../data/raw/bist_ohlcv_10y.csv` ended on April 20, 2026. The new archive includes the December 14 close for all 88 stocks. Among 319,401 rows, 6,488 had zero volume and 17 had inconsistent prices. No duplicate or conflicting keys were found. We used [312,896 clean prices](current.json) to fit a new tree model on [294,263 labels](current_fit.json). The latest five-session outcome known on December 14 belongs to December 7. This refit was excluded from earlier-period evaluation.

We logged 30 forecasts for December 14 before the outcomes were known. Twenty-seven had eligible news. The model predicted 27 sells and three holds. This concentration warrants inspection. A single day cannot establish accuracy. We did not measure costs or trading returns.

## Target and comparison

Five sessions after the last observed close, returns at or below −3% mean sell and returns at or above +2% mean buy. Other outcomes mean hold. Every stock-date pair counts. On dates without news the model uses available price and market inputs. The horizon, thresholds and class count match the previous experiment.

We had examined all stock groups before. A prospective test requires a fixed model and predictions recorded before outcomes. RSS history may be incomplete. Selecting companies from today's list can introduce bias.

## Methods

- **Headlines.** We froze [BERTurk](https://huggingface.co/dbmdz/bert-base-turkish-cased), limited each headline to 64 tokens and averaged final-layer vectors excluding padding. A financial classifier maps the 768-dimensional representation through 192 hidden units to three sentiment classes. Deduplicated [Turkish headlines](https://huggingface.co/datasets/ituperceptron/turkish-financial-sentiment-256k) from 2018–2020 supplied training, with 2021 reserved for validation.
- **Networks.** The GRU processes 20 observed sessions through two recurrent layers. The TCN has four left-padded convolutions with dilations 1, 2, 4 and 8. Both classifiers also receive the latest features directly.
- **Inputs.** The price branch uses 38 technical features. The market branch adds 1/5/20-day returns and 20-day volatility for BIST 100, USD/TRY, gold, Brent and VIX, plus three stock returns relative to BIST 100, for 61 inputs. The index may use the same close. Other series require prior dates. Missing observations and values older than seven calendar days use training means.
- **Selection.** Scaling uses only training rows. Training outcomes precede June 12, 2024. Validation log loss from June 12, 2024 to June 30, 2025 determines epochs, class-frequency adjustment and blend weights summing to one.
- **News timing.** Use the previous three calendar days of headlines matching one company. The positive-minus-negative probability spread has a one-day half-life. Validation coefficients adjust price log probabilities. Forecast-day news is excluded.
- **Final fit.** Refit with known outcomes through April 20, 2026. We resampled ten-session blocks 2,000 times, keeping companies together by date to reflect overlapping targets. Intervals apply to this period only.

## Reproduction

Complete the base and expanded training described in the [project documentation](../../README.md). This experiment requires the original headline archive and two RSS files. Provider revisions can change subsequent downloads.

Activate the virtual environment at the repository root. The first command is specific to the original Windows CUDA installation. Skip it on CPU.

```sh
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-nlp.txt
cd bist-app-backend
python -m scripts.download_macro
python -m scripts.prepare_sequences
python -m scripts.two_stage
python -m scripts.download_bert
python -m scripts.train_bert
python -m scripts.score_bert
python -m scripts.train_temporal
python -m scripts.evaluate_temporal
python check_stats.py
```

## Historical demo

The earlier package included a classifier, three networks and combination coefficients. Download the base BERTurk weights separately. Start from the repository root in PowerShell.

```powershell
python -m pip install -r requirements-nlp.txt
cd bist-app-backend
python -m scripts.download_bert
$env:BIST_MODEL_VARIANT="current"
$env:BIST_SERVE_WEB="1"
python -m uvicorn package.main:app --port 8001
```

Open the [local app](http://127.0.0.1:8001). Restart the API after changing `BIST_MODEL_VARIANT`. In this release, `expanded` used the lightweight hybrid, `current` combined a newly fitted tree model with BERTurk, `bert` kept the price model fixed and `deep` included the experimental GRU and TCN. Archive mode omitted news. The response fields `model_variant` and `missing_indicators` describe the active variant and unavailable series.

The API excludes incomplete intraday observations. After 19:00 Istanbul time, it uses the day's close if the daily bar is available. Holiday gaps may suppress signals.

### Refresh and prospective evaluation

Downloads leave the first experiment's test files unchanged. To repeat monthly training, use the same frozen 2026 price and news snapshots.

```powershell
python -m scripts.refresh_history
python -m scripts.rolling
python -m scripts.train_current
$env:BIST_MODEL_VARIANT="current"
python -m scripts.forward_log --record
python -m scripts.forward_log
```

`--record` logs a completed live close once per date. After five sessions, refresh with `scripts.refresh_history` and score with `scripts.forward_log`. Missing observations, pending outcomes and unavailable signals appear separately. The demo ZIP excludes headline text. Obtain the original archive and RSS inputs separately for initial training.
