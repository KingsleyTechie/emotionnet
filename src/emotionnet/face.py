"""Face detection with OpenCV's Haar cascade.

The model was trained on face crops (FER-2013 and aligned RAF-DB images), so a
full photo should be cropped to the face first. The frontal face cascade file
is bundled with the package, so no extra download is needed.
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib import resources

import numpy as np
from PIL import Image

from .preprocess import ImageInput, load_image

__all__ = ["Box", "FaceDetector", "crop"]


@dataclass(frozen=True)
class Box:
    x: int
    y: int
    w: int
    h: int

    @property
    def area(self) -> int:
        return self.w * self.h

    def to_list(self) -> list[int]:
        return [self.x, self.y, self.w, self.h]


def crop(image: Image.Image, box: Box, margin: float = 0.15) -> Image.Image:
    """Crop ``box`` with a relative margin, clipped to the image."""
    dx, dy = int(box.w * margin), int(box.h * margin)
    left, top = max(0, box.x - dx), max(0, box.y - dy)
    right, bottom = min(image.width, box.x + box.w + dx), min(image.height, box.y + box.h + dy)
    return image.crop((left, top, right, bottom))


class FaceDetector:
    """Find frontal faces. ``detect`` returns boxes sorted from largest to smallest."""

    def __init__(self, scale_factor: float = 1.1, min_neighbors: int = 5, min_size: int = 40,
                 cascade_path: str | None = None) -> None:
        import cv2

        if cascade_path is None:
            ref = resources.files("emotionnet") / "data" / "haarcascade_frontalface_default.xml"
            with resources.as_file(ref) as p:
                cascade_path = str(p)
        self._cv2 = cv2
        self._cascade = cv2.CascadeClassifier(cascade_path)
        if self._cascade.empty():
            raise RuntimeError(f"could not load face cascade from {cascade_path}")
        self.scale_factor = scale_factor
        self.min_neighbors = min_neighbors
        self.min_size = min_size

    def detect(self, image: ImageInput) -> list[Box]:
        gray = np.asarray(load_image(image).convert("L"))
        gray = self._cv2.equalizeHist(gray)
        found = self._cascade.detectMultiScale(gray, scaleFactor=self.scale_factor,
                                               minNeighbors=self.min_neighbors,
                                               minSize=(self.min_size, self.min_size))
        boxes = [Box(int(x), int(y), int(w), int(h)) for (x, y, w, h) in found]
        return sorted(boxes, key=lambda b: b.area, reverse=True)
