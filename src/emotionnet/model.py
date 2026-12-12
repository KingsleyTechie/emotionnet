"""Loading the fine-tuned EfficientNet-B0 and running predictions."""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .face import Box, FaceDetector, crop
from .preprocess import IMG_SIZE, ImageInput, batch_inputs, load_image

__all__ = ["CLASSES", "DEFAULT_MODEL_ID", "MODEL_FILENAME", "EmotionNet", "EmotionPrediction"]

#: Hugging Face Hub repository with the weights (override with EMOTIONNET_MODEL).
DEFAULT_MODEL_ID = "Laskenta/emotionnet-b0"
MODEL_FILENAME = "efficientnetb0_emotion_best.keras"
LABELS_FILENAME = "class_names.json"

#: Output order of the network (class_names.json in the notebook).
CLASSES = ("happiness", "sadness", "anger", "surprise", "neutral")


@dataclass(frozen=True)
class EmotionPrediction:
    """Result for one face (or one whole image when no face was found)."""

    label: str
    confidence: float
    probabilities: dict[str, float]
    box: list[int] | None = None  # x, y, width, height of the face in the original image
    face_detected: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _resolve_source(source: str) -> tuple[str, tuple[str, ...]]:
    """Return (path to .keras file, class names) for a file, folder or Hub id."""
    path = Path(source)
    if path.is_file():
        labels_file = path.with_name(LABELS_FILENAME)
        model_file = path
    elif path.is_dir():
        model_file = next((p for p in (path / MODEL_FILENAME, *sorted(path.glob("*.keras"))) if p.is_file()), None)
        if model_file is None:
            raise FileNotFoundError(f"no .keras file in {path}")
        labels_file = path / LABELS_FILENAME
    else:
        from huggingface_hub import hf_hub_download

        model_file = Path(hf_hub_download(source, MODEL_FILENAME))
        try:
            labels_file = Path(hf_hub_download(source, LABELS_FILENAME))
        except Exception:  # noqa: BLE001 - labels file is optional
            labels_file = Path("__missing__")
    labels = tuple(json.loads(labels_file.read_text(encoding="utf-8"))) if labels_file.is_file() else CLASSES
    return str(model_file), labels


class EmotionNet:
    """Recognises happiness, sadness, anger, surprise and neutral faces.

    >>> net = EmotionNet.from_pretrained()                 # doctest: +SKIP
    >>> net.predict("photo.jpg")                           # doctest: +SKIP
    EmotionPrediction(label='happiness', confidence=0.97, ...)
    """

    def __init__(self, predict_fn: Callable[[np.ndarray], np.ndarray], labels: tuple[str, ...] = CLASSES,
                 detector: FaceDetector | None = None, img_size: int = IMG_SIZE, keras_model: Any = None) -> None:
        self._predict_fn = predict_fn
        self.labels = tuple(labels)
        self._detector = detector
        self.img_size = img_size
        self.keras_model = keras_model

    # ------------------------------------------------------------------ loading

    @classmethod
    def from_pretrained(cls, source: str | None = None, detector: FaceDetector | None = None) -> "EmotionNet":
        """Load from a ``.keras`` file, a folder or a Hugging Face Hub repository.

        Resolution order: argument, environment variable ``EMOTIONNET_MODEL``,
        :data:`DEFAULT_MODEL_ID`.
        """
        import tensorflow as tf
        from tensorflow import keras

        source = source or os.environ.get("EMOTIONNET_MODEL") or DEFAULT_MODEL_ID
        model_file, labels = _resolve_source(source)
        model = keras.models.load_model(model_file, compile=False)
        infer = tf.function(lambda x: model(x, training=False), reduce_retracing=True)

        def predict_fn(batch: np.ndarray) -> np.ndarray:
            return np.asarray(infer(tf.convert_to_tensor(batch, dtype=tf.float32)), dtype=np.float32)

        size = int(model.input_shape[1] or IMG_SIZE)
        return cls(predict_fn, labels, detector=detector, img_size=size, keras_model=model)

    @property
    def detector(self) -> FaceDetector:
        if self._detector is None:
            self._detector = FaceDetector()
        return self._detector

    # ------------------------------------------------------------------ predict

    def predict_proba(self, images: list[ImageInput], tta: bool = True, batch_size: int = 32) -> np.ndarray:
        """Probabilities ``(n, n_classes)`` for already cropped face images.

        ``tta`` averages the prediction of each image and its mirror image, as
        in the reported test results.
        """
        out = []
        for start in range(0, len(images), batch_size):
            x = batch_inputs(images[start:start + batch_size], self.img_size)
            p = self._predict_fn(x)
            if tta:
                p = (p + self._predict_fn(x[:, :, ::-1, :].copy())) / 2.0
            out.append(np.asarray(p, dtype=np.float32))
        return np.concatenate(out) if out else np.zeros((0, len(self.labels)), dtype=np.float32)

    def _to_prediction(self, probs: np.ndarray, box: Box | None) -> EmotionPrediction:
        best = int(np.argmax(probs))
        return EmotionPrediction(
            label=self.labels[best],
            confidence=round(float(probs[best]), 6),
            probabilities={lbl: round(float(p), 6) for lbl, p in zip(self.labels, probs)},
            box=box.to_list() if box else None,
            face_detected=box is not None,
        )

    def predict_faces(self, image: ImageInput, tta: bool = True, detect_face: bool = True,
                      max_faces: int = 10) -> list[EmotionPrediction]:
        """One prediction per detected face, largest first.

        When no face is found (or ``detect_face`` is False) the whole image is
        classified, which is right for images that are already face crops.
        """
        img = load_image(image)
        boxes = self.detector.detect(img)[:max_faces] if detect_face else []
        if not boxes:
            return [self._to_prediction(self.predict_proba([img], tta)[0], None)]
        probs = self.predict_proba([crop(img, b) for b in boxes], tta)
        return [self._to_prediction(p, b) for p, b in zip(probs, boxes)]

    def predict(self, image: ImageInput, tta: bool = True, detect_face: bool = True) -> EmotionPrediction:
        """Prediction for the largest face (or the whole image)."""
        return self.predict_faces(image, tta=tta, detect_face=detect_face, max_faces=1)[0]

    def info(self) -> dict[str, Any]:
        params = int(self.keras_model.count_params()) if self.keras_model is not None else None
        return {"labels": list(self.labels), "input_size": self.img_size, "parameters": params,
                "backbone": "EfficientNet-B0"}
