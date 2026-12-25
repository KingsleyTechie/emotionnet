"""Fine-tuning of EfficientNet-B0 for five facial expressions.

    python training/prepare_data.py --data-root data/facial-emotion-recognition2 --out data/split.csv
    python training/train.py --split data/split.csv --out models                                  # proposed method
    python training/train.py --split data/split.csv --out models/standard --recipe standard       # standard model

Recipes
-------
proposed     4 epochs head only (Adam 1e-3), then 26 epochs on the whole network with
             BatchNorm frozen (AdamW, weight decay 1e-4, 2 epoch warmup to 1e-4, cosine
             decay). Label smoothing 0.1, augmentation, MixUp (alpha 0.2) or CutMix
             (alpha 1.0) on half of the batches.
standard     standard head, whole network from the first epoch, 30 epochs, no label
             smoothing, no augmentation, no mixing.
v1           recipe of release 1.0.0: 6 head epochs, up to 50 epochs, patience 15.
v1-baseline  first run of release 1.0.0: no mixing, up to 40 epochs, patience 8.

The other configurations of the ablation, the other networks, the cross dataset
test, the robustness test and the timing are in
notebooks/controlled_experiments.ipynb.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import pandas as pd

from common import CLASSES, IMG_SIZE, build_model, load_images, make_dataset


RECIPES = {
    "proposed": dict(head="proposed", augment=True, head_epochs=4, epochs=26, patience=0,
                     label_smoothing=0.1, mix_prob=0.5),
    "standard": dict(head="standard", augment=False, head_epochs=0, epochs=30, patience=0,
                     label_smoothing=0.0, mix_prob=0.0),
    "v1": dict(head="proposed", augment=True, head_epochs=6, epochs=50, patience=15,
               label_smoothing=0.1, mix_prob=0.5),
    "v1-baseline": dict(head="proposed", augment=True, head_epochs=6, epochs=40, patience=8,
                        label_smoothing=0.1, mix_prob=0.0),
}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="data/split.csv")
    ap.add_argument("--out", default="models")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--recipe", choices=sorted(RECIPES), default="proposed")
    ap.add_argument("--head-epochs", type=int, help="override the recipe")
    ap.add_argument("--epochs", type=int, help="fine-tuning epochs, override the recipe")
    ap.add_argument("--patience", type=int, help="early stopping patience, 0 for none, override the recipe")
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--label-smoothing", type=float, help="override the recipe")
    ap.add_argument("--mix-prob", type=float, help="share of mixed batches, override the recipe")
    ap.add_argument("--no-mixed-precision", action="store_true")
    ap.add_argument("--weights", default="imagenet", help="backbone start weights: imagenet or none")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    recipe = RECIPES[args.recipe]
    for key in ("head_epochs", "epochs", "patience", "label_smoothing", "mix_prob"):
        if getattr(args, key) is None:
            setattr(args, key, recipe[key])

    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers

    random.seed(args.seed)
    np.random.seed(args.seed)
    tf.random.set_seed(args.seed)
    gpus = tf.config.list_physical_devices("GPU")
    for g in gpus:
        tf.config.experimental.set_memory_growth(g, True)
    if gpus and not args.no_mixed_precision:
        cc = tf.config.experimental.get_device_details(gpus[0]).get("compute_capability", (0, 0))
        if cc[0] >= 7:
            keras.mixed_precision.set_global_policy("mixed_float16")

    split = pd.read_csv(args.split)
    images, index, failed = load_images(split["path"], IMG_SIZE)
    if failed:
        print(f"dropping {len(failed)} unreadable images")
        split = split[~split["path"].isin(set(failed))]
    frames = {s: split[split["split"] == s].reset_index(drop=True) for s in ("train", "val", "test")}
    frames["train"] = frames["train"].sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
    train_ds = make_dataset(images, index, frames["train"], args.batch_size, True, args.mix_prob, seed=args.seed)
    val_ds = make_dataset(images, index, frames["val"], args.batch_size, False)
    steps = int(train_ds.cardinality())

    model, base = build_model(weights=None if args.weights.lower() == "none" else args.weights,
                              head=recipe["head"], augment=recipe["augment"])
    loss = keras.losses.CategoricalCrossentropy(label_smoothing=args.label_smoothing)

    head_history: dict[str, list[float]] = {}
    if args.head_epochs:
        model.compile(optimizer=keras.optimizers.Adam(args.head_lr), loss=loss, metrics=["accuracy"])
        head_history = model.fit(train_ds, validation_data=val_ds, epochs=args.head_epochs, verbose=2).history

    base.trainable = True
    for layer in base.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False
    warmup = 2 * steps
    schedule = keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=1e-6, decay_steps=max(1, args.epochs * steps - warmup), alpha=0.01,
        warmup_target=args.lr, warmup_steps=warmup)
    model.compile(optimizer=keras.optimizers.AdamW(learning_rate=schedule, weight_decay=args.weight_decay),
                  loss=loss, metrics=["accuracy"])
    os.makedirs(args.out, exist_ok=True)
    best_path = os.path.join(args.out, "efficientnetb0_emotion_best.keras")
    t0 = time.time()
    callbacks = [keras.callbacks.ModelCheckpoint(best_path, monitor="val_accuracy", save_best_only=True, verbose=1),
                 keras.callbacks.CSVLogger(best_path.replace(".keras", "_log.csv"))]
    if args.patience:
        callbacks.append(keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=args.patience, verbose=1))
    h2 = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, verbose=2, callbacks=callbacks)
    minutes = (time.time() - t0) / 60

    with open(os.path.join(args.out, "class_names.json"), "w", encoding="utf-8") as fh:
        json.dump(CLASSES, fh)
    history = {k: head_history.get(k, []) + h2.history[k] for k in ("accuracy", "val_accuracy", "loss", "val_loss")}
    with open(os.path.join(args.out, "history.json"), "w", encoding="utf-8") as fh:
        json.dump({"history": history, "head_epochs": args.head_epochs, "finetune_minutes": minutes,
                   "args": vars(args)}, fh, indent=2)
    best = int(np.argmax(history["val_accuracy"]))
    print(f"best epoch {best + 1}: val accuracy {history['val_accuracy'][best]:.4f}; fine-tuning {minutes:.1f} min")
    print(f"next: python training/evaluate.py --model {best_path} --split {args.split}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
