import hashlib
import json
from zipfile import ZipFile

import pytest

from scripts.model_archive import backup, inventory


def test_model_backup_is_selective_and_verified(tmp_path):
    folder = tmp_path / "saved_models/v4"
    folder.mkdir(parents=True)
    model = folder / "model.txt"
    model.write_bytes(b"sample")
    policy = {"sha256": {"model.txt": hashlib.sha256(model.read_bytes()).hexdigest()}}
    (folder / "policy.json").write_text(json.dumps(policy))
    (folder / ".env").write_text("unrelated")
    hashes, missing = inventory(tmp_path)
    assert "saved_models/forward/patch.safetensors" in missing
    assert "saved_models/bert/classifier.safetensors" in missing
    with ZipFile(backup(tmp_path, hashes)) as archive:
        assert sorted(archive.namelist()) == ["saved_models/v4/model.txt", "saved_models/v4/policy.json", "sha256.json"]
        assert json.loads(archive.read("sha256.json")) == hashes
        assert archive.read("saved_models/v4/model.txt") == b"sample"
    model.write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        inventory(tmp_path)
