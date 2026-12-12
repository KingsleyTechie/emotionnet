import json

import pytest

import push_to_hub


def test_prepare(tmp_path):
    model = tmp_path / "my_model.keras"
    model.write_bytes(b"weights")
    out = push_to_hub.prepare(model, tmp_path / "up")
    assert (out / "efficientnetb0_emotion_best.keras").read_bytes() == b"weights"
    assert json.loads((out / "class_names.json").read_text())[0] == "happiness"
    assert (out / "README.md").read_text().startswith("---")


def test_prepare_rejects_other_files(tmp_path):
    bad = tmp_path / "model.h5"
    bad.write_bytes(b"x")
    with pytest.raises(FileNotFoundError):
        push_to_hub.prepare(bad, tmp_path / "up")


def test_dry_run(tmp_path):
    model = tmp_path / "m.keras"
    model.write_bytes(b"x")
    assert push_to_hub.main(["--model", str(model), "--work-dir", str(tmp_path / "w"), "--dry-run"]) == 0
