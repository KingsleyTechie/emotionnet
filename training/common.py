"""Shared pieces for training and evaluation (TensorFlow)."""

from __future__ import annotations

import io
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

CLASSES = ["happiness", "sadness", "anger", "surprise", "neutral"]
IMG_SIZE = 224


def decode_gray(path: str, size: int = IMG_SIZE) -> np.ndarray | None:
    """Grayscale, bilinear resize, uint8 (size, size, 1); None if unreadable."""
    try:
        with open(path, "rb") as fh:
            im = Image.open(io.BytesIO(fh.read()))
            im.load()
        return np.asarray(im.convert("L").resize((size, size), Image.BILINEAR), dtype=np.uint8)[:, :, None]
    except Exception:  # noqa: BLE001
        return None


def load_images(paths, size: int = IMG_SIZE, workers: int = 4) -> tuple[np.ndarray, dict[str, int], list[str]]:
    """Load each unique path once into one uint8 array (about 1.25 GB for 25,000 images at 224)."""
    unique = list(dict.fromkeys(paths))
    images = np.zeros((len(unique), size, size, 1), dtype=np.uint8)
    failed = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for i, (p, arr) in enumerate(zip(unique, ex.map(lambda q: decode_gray(q, size), unique))):
            if arr is None:
                failed.append(p)
            else:
                images[i] = arr
    return images, {p: i for i, p in enumerate(unique)}, failed


def augmentation_block():
    from tensorflow import keras
    from tensorflow.keras import layers

    return keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.04),
        layers.RandomZoom(0.12),
        layers.RandomTranslation(0.08, 0.08),
        layers.RandomContrast(0.25),
        layers.RandomBrightness(0.15, value_range=(0, 255)),
    ], name="augmentation")


def build_model(num_classes: int = len(CLASSES), size: int = IMG_SIZE, weights: str | None = "imagenet",
                head: str = "proposed", augment: bool = True):
    """EfficientNet-B0 with the proposed head (dropout, dense 256, dropout) or the standard one (dropout 0.2)."""
    from tensorflow import keras
    from tensorflow.keras import layers

    inputs = keras.Input(shape=(size, size, 3))
    x = augmentation_block()(inputs) if augment else inputs
    base = keras.applications.EfficientNetB0(include_top=False, weights=weights, input_shape=(size, size, 3))
    base.trainable = False
    x = base(x, training=False)  # BatchNorm always in inference mode
    x = layers.GlobalAveragePooling2D()(x)
    if head == "proposed":
        x = layers.Dropout(0.3)(x)
        x = layers.Dense(256, activation="swish", kernel_regularizer=keras.regularizers.l2(1e-4))(x)
        x = layers.Dropout(0.3)(x)
    else:
        x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(num_classes, activation="softmax", dtype="float32")(x)
    return keras.Model(inputs, outputs, name="EmotionNet_B0"), base


def make_dataset(images, index, frame, batch_size: int, training: bool, mix_prob: float = 0.0,
                 mixup_alpha: float = 0.2, cutmix_alpha: float = 1.0, seed: int = 42):
    import tensorflow as tf

    X = images[frame["path"].map(index).values]
    y = tf.one_hot(frame["label"].map(CLASSES.index).values, len(CLASSES)).numpy()
    ds = tf.data.Dataset.from_tensor_slices((X, y))
    if training:
        ds = ds.shuffle(len(X), seed=seed, reshuffle_each_iteration=True)

    def to_input(img, label):
        return tf.image.grayscale_to_rgb(tf.cast(img, tf.float32)), label

    ds = ds.map(to_input, num_parallel_calls=tf.data.AUTOTUNE).batch(batch_size)
    if training and mix_prob > 0:
        size = X.shape[1]

        def beta(alpha, shape):
            g1, g2 = tf.random.gamma(shape, alpha), tf.random.gamma(shape, alpha)
            return g1 / (g1 + g2)

        def mixup(x, t):
            idx = tf.random.shuffle(tf.range(tf.shape(x)[0]))
            lam = beta(mixup_alpha, [tf.shape(x)[0]])
            lx, ly = tf.reshape(lam, [-1, 1, 1, 1]), tf.reshape(lam, [-1, 1])
            return lx * x + (1 - lx) * tf.gather(x, idx), ly * t + (1 - ly) * tf.gather(t, idx)

        def cutmix(x, t):
            idx = tf.random.shuffle(tf.range(tf.shape(x)[0]))
            lam = beta(cutmix_alpha, [])
            cut = tf.cast(tf.sqrt(1.0 - lam) * size, tf.int32)
            cy = tf.random.uniform([], 0, size, dtype=tf.int32)
            cx = tf.random.uniform([], 0, size, dtype=tf.int32)
            y1, y2 = tf.clip_by_value(cy - cut // 2, 0, size), tf.clip_by_value(cy + cut // 2, 0, size)
            x1, x2 = tf.clip_by_value(cx - cut // 2, 0, size), tf.clip_by_value(cx + cut // 2, 0, size)
            r = tf.range(size)
            mask = tf.cast(((r >= y1) & (r < y2))[:, None] & ((r >= x1) & (r < x2))[None, :],
                           tf.float32)[None, :, :, None]
            area = tf.reduce_mean(mask)
            return x * (1 - mask) + tf.gather(x, idx) * mask, (1 - area) * t + area * tf.gather(t, idx)

        def mix(x, t):
            r = tf.random.uniform([])
            return tf.cond(r < mix_prob / 2, lambda: mixup(x, t),
                           lambda: tf.cond(r < mix_prob, lambda: cutmix(x, t), lambda: (x, t)))

        ds = ds.map(mix, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)


def predict_probs(model, ds, tta: bool = True) -> np.ndarray:
    import tensorflow as tf

    out = []
    for x, _ in ds:
        p = model(x, training=False).numpy()
        if tta:
            p = (p + model(tf.image.flip_left_right(x), training=False).numpy()) / 2.0
        out.append(p)
    return np.concatenate(out)
