import pandas as pd
import pytest
from PIL import Image

import prepare_data


def make_tree(root, per_class=12):
    folders = {"FER 2013/train/happy": "happiness", "FER 2013/train/sad": "sadness", "FER 2013/train/angry": "anger",
               "FER 2013/train/surprise": "surprise", "FER 2013/train/neutral": "neutral", "FER 2013/train/fear": None,
               "RAF-DB/train/4": "happiness", "RAF-DB/train/2": None}
    value = 0
    for rel in folders:
        d = root / rel
        d.mkdir(parents=True)
        for i in range(per_class):
            for suffix in ("", "b"):
                value += 1
                img = Image.new("L", (8, 8), 0)
                img.putpixel((0, 0), value % 256)
                img.putpixel((1, 0), value // 256)
                img.save(d / f"{i}{suffix}.png")
    # a duplicate inside the same class and a conflicting duplicate across classes
    (root / "FER 2013/train/happy/dup.png").write_bytes((root / "FER 2013/train/happy/0.png").read_bytes())
    (root / "FER 2013/train/sad/conflict.png").write_bytes((root / "FER 2013/train/angry/0.png").read_bytes())
    (root / "FER 2013/train/neutral/broken.png").write_bytes(b"not an image")


def test_collect_maps_labels_and_sources(tmp_path):
    make_tree(tmp_path)
    df, skipped = prepare_data.collect(str(tmp_path))
    assert set(df["label"]) == set(prepare_data.CLASSES)
    assert set(df["source"]) == {"FER-2013", "RAF-DB"}
    assert skipped["fear"] == 24 and skipped["2"] == 24


def test_deduplicate_removes_conflicts(tmp_path):
    make_tree(tmp_path)
    df, _ = prepare_data.collect(str(tmp_path))
    out, removed, conflicts = prepare_data.deduplicate(df)
    assert conflicts == 1
    assert removed == 3  # dup.png, plus both copies of the conflicting image
    assert out["md5"].is_unique


def test_full_split(tmp_path):
    make_tree(tmp_path)
    out = tmp_path / "split.csv"
    assert prepare_data.main(["--data-root", str(tmp_path), "--out", str(out), "--per-class", "30"]) == 0
    split = pd.read_csv(out)
    counts = pd.crosstab(split["label"], split["split"])
    assert (counts["train"] == 24).all() and (counts["val"] == 3).all() and (counts["test"] == 3).all()
    assert "broken.png" not in " ".join(split["path"])
    held_out = set(split.loc[split["split"] != "train", "md5"])
    assert not held_out & set(split.loc[split["split"] == "train", "md5"])


def test_too_small_class_raises(tmp_path):
    make_tree(tmp_path, per_class=1)
    df, _ = prepare_data.collect(str(tmp_path))
    df, _, _ = prepare_data.deduplicate(df)
    with pytest.raises(ValueError):
        prepare_data.balanced_split(df, per_class=100)
