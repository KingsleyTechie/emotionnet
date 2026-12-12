import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "training"))
sys.path.insert(0, str(ROOT / "scripts"))

from emotionnet.face import Box  # noqa: E402
from emotionnet.model import CLASSES, EmotionNet  # noqa: E402


def brightness_model(batch: np.ndarray) -> np.ndarray:
    """Stand-in network: bright images -> happiness, dark -> sadness, left-heavy -> anger."""
    out = np.full((len(batch), len(CLASSES)), 0.05, dtype=np.float32)
    for i, x in enumerate(batch):
        mean = x.mean() / 255.0
        left, right = x[:, : x.shape[1] // 2].mean(), x[:, x.shape[1] // 2:].mean()
        if left - right > 40:
            out[i, 2] = 0.8
        elif mean > 0.6:
            out[i, 0] = 0.8
        else:
            out[i, 1] = 0.8
    return out


class StubDetector:
    def __init__(self, boxes):
        self.boxes = boxes

    def detect(self, image):
        return list(self.boxes)


@pytest.fixture
def net():
    return EmotionNet(brightness_model, CLASSES, detector=StubDetector([]))


@pytest.fixture
def net_with_faces():
    return EmotionNet(brightness_model, CLASSES, detector=StubDetector([Box(10, 10, 40, 40), Box(60, 60, 20, 20)]))


@pytest.fixture
def bright_png(tmp_path) -> Path:
    p = tmp_path / "bright.png"
    Image.new("RGB", (120, 100), (230, 230, 230)).save(p)
    return p


@pytest.fixture
def dark_png(tmp_path) -> Path:
    p = tmp_path / "dark.png"
    Image.new("L", (64, 64), 20).save(p)
    return p
