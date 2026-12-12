import numpy as np
from PIL import Image

from emotionnet.face import Box, FaceDetector, crop


def test_bundled_cascade_loads():
    FaceDetector()


def test_no_face_in_noise():
    rng = np.random.default_rng(0)
    noise = rng.integers(0, 255, (200, 200, 3), dtype=np.uint8)
    assert FaceDetector().detect(noise) == []


def test_crop_with_margin_is_clipped():
    img = Image.new("RGB", (100, 100))
    assert crop(img, Box(0, 0, 50, 50), margin=0.2).size == (60, 60)
    assert crop(img, Box(80, 80, 20, 20), margin=0.5).size == (30, 30)  # clipped at the right and bottom
    assert crop(img, Box(40, 40, 20, 20), margin=0.0).size == (20, 20)


def test_box_helpers():
    b = Box(1, 2, 3, 4)
    assert b.area == 12
    assert b.to_list() == [1, 2, 3, 4]


def test_detects_a_real_face():
    """Uses scikit-image's public domain NASA astronaut photo when scikit-image is installed."""
    import pytest

    data = pytest.importorskip("skimage.data")
    boxes = FaceDetector().detect(data.astronaut())
    assert len(boxes) >= 1
    x, y, w, h = boxes[0].to_list()
    assert 150 < x + w / 2 < 300 and 50 < y + h / 2 < 200  # her face is in the upper middle
