# Model files and backups

V4 and V3 use local LightGBM models. Archived Transformer studies are independent of the running application. The inventory below describes the research machine. The Git repository excludes trained weights.

| Model | Local files | Status at the time of the audit |
| --- | --- | --- |
| V4 and V3 | `model.txt` and `policy.json` under `saved_models/v4/` and `saved_models/v3/` | Both present. SHA-256 digests matched the policies. |
| PatchTST and TFT | `saved_models/forward/patch.safetensors` and `fusion.safetensors` | Weights missing. The [forward policy](forward/policy.json) records expected digests. |
| BERTurk | Base model and `classifier.safetensors` under `saved_models/bert/` | Weights missing. The [news report](bert.json) identifies the base version. No original classifier digest was recorded. |

## Verify and back up files

Start at the project root in PowerShell. The inventory checks available files. The backup command writes them to a new ZIP and compares the archive with its sources.

~~~powershell
Set-Location bist-app-backend
..\.venv\Scripts\python.exe -m scripts.model_archive
..\.venv\Scripts\python.exe -m scripts.model_archive --backup
~~~

Each ZIP in `model_backups/` contains selected model files and `sha256.json`. It excludes prices, personal data and environment settings. Extract into an empty directory, verify the checksums and move only the required model directory into `saved_models/`. V4 also needs `data/v2/prices.csv.gz` and `data/v2/calendar.csv`. V3 needs the matrix under `data/intraday/v3/`.

## Rebuild earlier experiments

- **BERTurk.** In a separate working copy, install `python -m pip install -r requirements-nlp.txt` from the project root. From the backend directory, `python -m scripts.download_bert` fetches the recorded base version. Training reads `data/processed/headlines.csv.gz` or falls back to `data/v2/headlines.csv.gz`. Run `python -m scripts.train_bert` to train the financial classifier and write `reports/bert.json`.
- **PatchTST and TFT.** The [forward experiment](forward/README.md) needs the original networks or training matrices through December 15, 2026 in `data/intraday/matrix/`. The current forward data do not cover that training set. Retraining cannot establish that the old weights were recovered exactly. Use a new directory and evaluation period.

The LSTM files in earlier demo archives are incompatible with these networks. The inventory check does not load models or rerun the test period.
