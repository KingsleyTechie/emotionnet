from PIL import Image

from emotionnet.draw import annotate
from emotionnet.model import EmotionPrediction

P = {"happiness": 0.9, "sadness": 0.025, "anger": 0.025, "surprise": 0.025, "neutral": 0.025}


def test_annotate_keeps_size_and_draws():
    img = Image.new("RGB", (200, 150), (128, 128, 128))
    out = annotate(img, [EmotionPrediction("happiness", 0.9, P, [50, 40, 60, 60], True)])
    assert out.size == img.size
    assert out.tobytes() != img.tobytes()
    assert img.getpixel((50, 40)) == (128, 128, 128)  # original untouched


def test_annotate_whole_image_label():
    img = Image.new("RGB", (200, 150), (128, 128, 128))
    out = annotate(img, [EmotionPrediction("happiness", 0.9, P, None, False)])
    assert out.getpixel((2, 2)) != (128, 128, 128)
