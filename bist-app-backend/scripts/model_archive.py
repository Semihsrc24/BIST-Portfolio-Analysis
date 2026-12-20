"""Check local model files and optionally save a verified, model-only ZIP."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[1]
FILES = {
    "v3": ("policy.json", "model.txt"),
    "v4": ("policy.json", "model.txt"),
    "forward": ("patch.safetensors", "fusion.safetensors", "extended.txt", "full.txt", "tech.txt"),
    "bert": ("classifier.safetensors", "revision.txt", "config.json", "vocab.txt", "model.safetensors"),
}


def digest(stream):
    return hashlib.file_digest(stream, "sha256").hexdigest()


def inventory(root):
    hashes = {}
    missing = []
    for variant, names in FILES.items():
        folder = root / "saved_models" / variant
        if variant == "forward":
            policy = root / "reports/forward/policy.json"
        else:
            policy = folder / "policy.json"
        expected = json.loads(policy.read_text(encoding="utf-8"))["sha256"] if policy.is_file() else {}
        for name in names:
            path = folder / name
            key = path.relative_to(root).as_posix()
            if not path.is_file():
                missing.append(key)
                continue
            if path.resolve() != path.absolute():
                raise ValueError(f"Linked file outside model layout: {key}")
            with path.open("rb") as stream:
                hashes[key] = digest(stream)
            if variant != "bert" and name != "policy.json" and hashes[key] != expected.get(name):
                raise ValueError(f"Missing or mismatched SHA-256: {key}")
    return hashes, missing


def backup(root, hashes):
    if not hashes:
        raise ValueError("No model files to back up")
    directory = root / "model_backups"
    directory.mkdir(exist_ok=True)
    target = directory / f"models-{datetime.now():%Y%m%d-%H%M%S-%f}.zip"
    with ZipFile(target, "x", compression=ZIP_DEFLATED) as archive:
        for key in hashes:
            archive.write(root / key, key)
        archive.writestr("sha256.json", json.dumps(hashes, indent=2))
    with ZipFile(target) as archive:
        for key, expected in hashes.items():
            with archive.open(key) as stream:
                if digest(stream) != expected:
                    raise ValueError(f"Backup verification failed: {key}")
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backup", action="store_true", help="Save available model files outside saved_models")
    args = parser.parse_args()
    hashes, missing = inventory(ROOT)
    print(f"{len(hashes)} files present, {len(missing)} missing")
    for name in missing:
        print("Missing:", name)
    if args.backup:
        print("Verified:", backup(ROOT, hashes))


if __name__ == "__main__":
    main()
