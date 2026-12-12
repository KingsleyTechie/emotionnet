import csv
import json

import pytest

from emotionnet import cli


@pytest.fixture(autouse=True)
def no_model(monkeypatch, net):
    monkeypatch.setattr(cli, "_load", lambda args: net)


def test_predict_text_output(bright_png, capsys):
    assert cli.main(["predict", str(bright_png), "-v"]) == 0
    out = capsys.readouterr().out
    assert "bright.png: happiness" in out and "whole image" in out


def test_predict_folder_json(bright_png, dark_png, capsys):
    assert cli.main(["predict", str(bright_png.parent), "--json"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert {r["label"] for r in rows} == {"happiness", "sadness"}


def test_predict_csv_and_annotate(bright_png, tmp_path):
    out_csv, out_dir = tmp_path / "res.csv", tmp_path / "ann"
    assert cli.main(["predict", str(bright_png), "--csv", str(out_csv), "--annotate", str(out_dir)]) == 0
    rows = list(csv.DictReader(out_csv.open(encoding="utf-8")))
    assert rows[0]["label"] == "happiness" and "p_neutral" in rows[0]
    assert (out_dir / "bright_annotated.png").is_file()


def test_missing_file(tmp_path):
    assert cli.main(["predict", str(tmp_path / "nope.jpg")]) == 2
