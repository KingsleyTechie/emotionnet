"""Collect, de-duplicate and split FER-2013 + RAF-DB into a balanced 5 class set.

    python training/prepare_data.py --data-root data/facial-emotion-recognition2 --out data/split.csv

Mirrors cells 2 to 9 of the notebook:
  * folder names are mapped to five classes (fear and disgust are dropped),
  * exact duplicate files are removed by MD5, images with conflicting labels
    are removed completely,
  * unreadable files are dropped,
  * every class is split into 4,000 train / 500 validation / 500 test images;
    if a class has too few unique images, only the training part is topped up
    by repeating images (augmentation makes each repeat different).
The output CSV has the columns path, label, source, md5, split.
"""

from __future__ import annotations

import argparse
import hashlib
import os
from collections import Counter

import pandas as pd

CLASSES = ["happiness", "sadness", "anger", "surprise", "neutral"]
IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp")

NAME_MAP = {
    "happy": "happiness", "happiness": "happiness",
    "sad": "sadness", "sadness": "sadness",
    "angry": "anger", "anger": "anger",
    "surprise": "surprise", "surprised": "surprise",
    "neutral": "neutral",
}
# RAF-DB numeric folders: 1 Surprise, 2 Fear, 3 Disgust, 4 Happiness, 5 Sadness, 6 Anger, 7 Neutral
RAF_NUMERIC = {"1": "surprise", "4": "happiness", "5": "sadness", "6": "anger", "7": "neutral"}


def detect_source(path: str, root: str) -> str:
    p = os.path.relpath(path, root).lower()
    if "raf" in p:
        return "RAF-DB"
    if "fer" in p:
        return "FER-2013"
    return "unknown"


def collect(root: str) -> tuple[pd.DataFrame, Counter]:
    records, skipped = [], Counter()
    for dirpath, _, filenames in os.walk(root):
        folder = os.path.basename(dirpath).strip().lower()
        label = NAME_MAP.get(folder) or RAF_NUMERIC.get(folder)
        for f in filenames:
            if not f.lower().endswith(IMG_EXTS):
                continue
            if label is None:
                skipped[folder] += 1
                continue
            full = os.path.join(dirpath, f)
            records.append({"path": full, "label": label, "source": detect_source(full, root)})
    return pd.DataFrame(records, columns=["path", "label", "source"]), skipped


def file_md5(path: str) -> str:
    with open(path, "rb") as fh:
        return hashlib.md5(fh.read()).hexdigest()  # noqa: S324 - fingerprint, not security


def deduplicate(df: pd.DataFrame) -> tuple[pd.DataFrame, int, int]:
    df = df.assign(md5=[file_md5(p) for p in df["path"]])
    labels_per_hash = df.groupby("md5")["label"].nunique()
    conflicting = labels_per_hash[labels_per_hash > 1].index
    before = len(df)
    df = df[~df["md5"].isin(conflicting)].drop_duplicates("md5").reset_index(drop=True)
    return df, before - len(df), len(conflicting)


def readable(path: str) -> bool:
    from PIL import Image

    try:
        with Image.open(path) as im:
            im.load()
        return True
    except Exception:  # noqa: BLE001 - any decode failure means unusable
        return False


def balanced_split(df: pd.DataFrame, per_class: int = 5000, val_frac: float = 0.1, test_frac: float = 0.1,
                   seed: int = 42) -> pd.DataFrame:
    n_test, n_val = round(per_class * test_frac), round(per_class * val_frac)
    n_train = per_class - n_test - n_val
    parts = []
    for c in CLASSES:
        sub = df[df["label"] == c].sample(frac=1.0, random_state=seed).reset_index(drop=True)
        if len(sub) < n_test + n_val + 1:
            raise ValueError(f"class '{c}' has only {len(sub)} unique images")
        use = sub.iloc[:per_class]
        test = use.iloc[:n_test].assign(split="test")
        val = use.iloc[n_test:n_test + n_val].assign(split="val")
        train = use.iloc[n_test + n_val:]
        if len(train) < n_train:
            deficit = n_train - len(train)
            train = pd.concat([train, train.sample(n=deficit, replace=True, random_state=seed)])
            print(f"'{c}': {len(sub)} unique images, {deficit} training images repeated")
        parts += [train.assign(split="train"), val, test]
    out = pd.concat(parts).reset_index(drop=True)
    tr, va, te = (set(out.loc[out["split"] == s, "md5"]) for s in ("train", "val", "test"))
    assert not (tr & va) and not (tr & te) and not (va & te), "leakage between splits"
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out", default="data/split.csv")
    ap.add_argument("--per-class", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip-verify", action="store_true", help="do not open every image to check it")
    args = ap.parse_args(argv)

    df, skipped = collect(args.data_root)
    if df.empty:
        raise SystemExit(f"no labelled images under {args.data_root}")
    print("skipped folders (unused classes):", dict(skipped))
    df, removed, conflicts = deduplicate(df)
    print(f"removed {removed} duplicate or conflicting images ({conflicts} with contradictory labels)")
    if not args.skip_verify:
        ok = df["path"].map(readable)
        print(f"removed {int((~ok).sum())} unreadable images")
        df = df[ok].reset_index(drop=True)
    print(pd.crosstab(df["label"], df["source"], margins=True))

    split = balanced_split(df, args.per_class, seed=args.seed)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    split.to_csv(args.out, index=False)
    print(pd.crosstab(split["label"], split["split"], margins=True).reindex(CLASSES + ["All"]))
    print(f"saved {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
