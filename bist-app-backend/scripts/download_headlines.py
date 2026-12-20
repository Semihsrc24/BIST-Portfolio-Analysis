"""Keep only time, title and sentiment from the public Turkish finance archive."""
from pathlib import Path
from tempfile import TemporaryFile

import pandas as pd
import pyarrow.parquet as pq
import requests
from .download_checks import archive

DATASET = "ituperceptron/turkish-financial-sentiment-256k"


def download():
    response = requests.get("https://datasets-server.huggingface.co/parquet",
                            params={"dataset": DATASET}, timeout=30)
    response.raise_for_status()
    tables = []
    for part in response.json()["parquet_files"]:
        url = part["url"]
        if not url.startswith(f"https://huggingface.co/datasets/{DATASET}/resolve/"):
            raise ValueError("Unexpected dataset location")
        print("Reading", part["size"], "bytes", flush=True)
        with TemporaryFile() as handle, requests.get(url, stream=True, timeout=90) as stream:
            stream.raise_for_status()
            for chunk in stream.iter_content(chunk_size=1024*1024):
                handle.write(chunk)
            handle.seek(0)
            tables.append(pq.read_table(handle, columns=["tarih", "saat", "konu", "label"]).to_pandas())
    data = pd.concat(tables, ignore_index=True)
    archive("headlines", data)
    path = Path("data/v2/headlines.csv.gz")
    path.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(path, index=False)
    print(len(data), data.tarih.min(), data.tarih.max(), data.label.value_counts())


if __name__ == "__main__":
    download()
