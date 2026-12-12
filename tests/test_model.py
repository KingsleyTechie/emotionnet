import json

import numpy as np
import pytest
from PIL import Image

from conftest import brightness_model
from emotionnet.model import CLASSES, DEFAULT_MODEL_ID, EmotionNet, EmotionPrediction, _resolve_source


def test_defaults():
    assert CLASSES == ("happiness", "sadness", "anger", "surprise", "neutral")
    assert DEFAULT_MODEL_ID.endswith("/emotionnet-b0")


def test_predict_whole_image_when_no_face(net, bright_png, dark_png):
    p = net.predict(bright_png)
    assert isinstance(p, EmotionPrediction)
    assert p.label == "happiness" and p.face_detected is False and p.box is None
    assert net.predict(dark_png).label == "sadness"
    assert sum(p.probabilities.values()) == pytest.approx(1.05 + 0.0, abs=0.5)


def test_tta_averages_with_mirror():
    img = np.zeros((100, 100, 3), np.uint8)
    img[:, :50] = 255  # bright left half -> "anger" without TTA, mirror is right-heavy
    calls = []

    def fn(batch):
        calls.append(batch.copy())
        return brightness_model(batch)

    net = EmotionNet(fn, CLASSES)
    no_tta = net.predict_proba([img], tta=False)[0]
    calls.clear()
    with_tta = net.predict_proba([img], tta=True)[0]
    assert len(calls) == 2
    assert np.array_equal(calls[1], calls[0][:, :, ::-1, :])
    assert no_tta.argmax() == 2
    assert with_tta[2] == pytest.approx((0.8 + 0.05) / 2)


def test_predict_faces_uses_detector_boxes(net_with_faces):
    img = Image.new("RGB", (100, 100), (240, 240, 240))
    preds = net_with_faces.predict_faces(img)
    assert [p.box for p in preds] == [[10, 10, 40, 40], [60, 60, 20, 20]]
    assert all(p.face_detected for p in preds)
    assert net_with_faces.predict(img).box == [10, 10, 40, 40]


def test_detect_face_false_skips_detector(net_with_faces):
    p = net_with_faces.predict(Image.new("RGB", (80, 80)), detect_face=False)
    assert p.face_detected is False


def test_batching(net, bright_png):
    assert net.predict_proba([bright_png] * 70, batch_size=32).shape == (70, 5)
    assert net.predict_proba([]).shape == (0, 5)


def test_to_dict_json(net, bright_png):
    json.dumps(net.predict(bright_png).to_dict())


def test_resolve_local_file_and_folder(tmp_path):
    (tmp_path / "efficientnetb0_emotion_best.keras").write_bytes(b"x")
    (tmp_path / "class_names.json").write_text(json.dumps(["a", "b"]))
    assert _resolve_source(str(tmp_path))[1] == ("a", "b")
    path, labels = _resolve_source(str(tmp_path / "efficientnetb0_emotion_best.keras"))
    assert path.endswith(".keras") and labels == ("a", "b")


def test_resolve_folder_without_model(tmp_path):
    with pytest.raises(FileNotFoundError):
        _resolve_source(str(tmp_path))


def test_info_without_keras(net):
    assert net.info()["labels"] == list(CLASSES)
