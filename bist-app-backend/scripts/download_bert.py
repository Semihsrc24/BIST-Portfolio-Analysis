"""Fetch the public BERTurk encoder without executing remote code."""
import hashlib
from pathlib import Path
import requests

MODEL = "dbmdz/bert-base-turkish-cased"
DIR = Path(__file__).resolve().parents[1] / "saved_models/bert"


def fetch(revision="b6e1de16c983e0f2c70664591ea3f22810072608"):
    url = "https://huggingface.co"
    metadata = requests.get(f"{url}/api/models/{MODEL}/revision/{revision}?blobs=true", timeout=30)
    metadata.raise_for_status()
    meta = metadata.json()
    commit = meta["sha"]
    files = {s["rfilename"]: s for s in meta["siblings"]}
    DIR.mkdir(parents=True, exist_ok=True)
    print(commit, flush=True)
    for name in ("vocab.txt", "config.json", "model.safetensors"):
        target = DIR / name
        entry = files[name]
        temp = target.with_suffix(".part")
        with requests.get(f"{url}/{MODEL}/resolve/{commit}/{name}", stream=True, timeout=120) as r:
            r.raise_for_status()
            with temp.open("wb") as out:
                for chunk in r.iter_content(1024 * 1024):
                    out.write(chunk)
        if temp.stat().st_size != entry["size"]:
            raise ValueError(f"Size mismatch: {name}")
        if "lfs" in entry:
            with temp.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != entry["lfs"]["sha256"]:
                    raise ValueError("Invalid encoder checksum")
        temp.replace(target)
        print(name, target.stat().st_size, flush=True)
    (DIR / "revision.txt").write_text(commit)


if __name__ == "__main__":
    import sys
    fetch(*sys.argv[1:])
