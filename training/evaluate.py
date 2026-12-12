"""Evaluate a trained model on the test split (with and without mirror TTA).

    python training/evaluate.py --model models/efficientnetb0_emotion_best.keras --split data/split.csv
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import pandas as pd

from common import CLASSES, IMG_SIZE, load_images, make_dataset, predict_probs


def metrics(y_true: np.ndarray, probs: np.ndarray, sources: np.ndarray | None = None) -> dict:
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score

    y_pred = probs.argmax(1)
    rep = classification_report(y_true, y_pred, labels=list(range(len(CLASSES))), target_names=CLASSES,
                                output_dict=True, zero_division=0)
    auc = {c: float(roc_auc_score((y_true == i).astype(int), probs[:, i])) for i, c in enumerate(CLASSES)}
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": rep["macro avg"]["precision"], "macro_recall": rep["macro avg"]["recall"],
        "macro_f1": rep["macro avg"]["f1-score"], "macro_auc": float(np.mean(list(auc.values()))),
        "per_class": {c: {"precision": rep[c]["precision"], "recall": rep[c]["recall"], "f1": rep[c]["f1-score"],
                          "auc": auc[c]} for c in CLASSES},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=list(range(len(CLASSES)))).tolist(),
    }
    if sources is not None:
        out["per_source_accuracy"] = {s: float(accuracy_score(y_true[sources == s], y_pred[sources == s]))
                                      for s in sorted(set(sources))}
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--split", default="data/split.csv")
    ap.add_argument("--out", default="results/eval")
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args(argv)

    import tensorflow as tf
    from tensorflow import keras

    model = keras.models.load_model(args.model, compile=False)
    split = pd.read_csv(args.split)
    test = split[split["split"] == "test"].reset_index(drop=True)
    images, index, failed = load_images(test["path"], IMG_SIZE)
    test = test[~test["path"].isin(set(failed))].reset_index(drop=True)
    ds = make_dataset(images, index, test, args.batch_size, training=False)
    y = test["label"].map(CLASSES.index).to_numpy()

    plain = predict_probs(model, ds, tta=False)
    tta = predict_probs(model, ds, tta=True)
    result = {"test_images": int(len(y)), "no_tta": metrics(y, plain),
              "tta": metrics(y, tta, test["source"].to_numpy())}

    infer = tf.function(lambda x: model(x, training=False), reduce_retracing=True)
    xb, _ = next(iter(ds))
    for _ in range(5):
        infer(xb[:32])
        infer(xb[:1])
    t = time.perf_counter()
    for _ in range(30):
        infer(xb[:32]).numpy()
    result["ms_per_image_batch32"] = (time.perf_counter() - t) / 30 / 32 * 1000
    single = []
    for _ in range(100):
        t = time.perf_counter()
        infer(xb[:1]).numpy()
        single.append(time.perf_counter() - t)
    result["single_image_ms"] = float(np.median(single)) * 1000

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "metrics.json"), "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)
    print(f"test accuracy {result['no_tta']['accuracy']:.4f} (no TTA), {result['tta']['accuracy']:.4f} (flip TTA)")
    print(f"macro F1 {result['tta']['macro_f1']:.4f}, macro AUC {result['tta']['macro_auc']:.4f}")
    print(f"{result['ms_per_image_batch32']:.2f} ms/image at batch 32, {result['single_image_ms']:.2f} ms single")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
