import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from emotionnet.api import create_app


def png_bytes(color=(230, 230, 230), size=(64, 64)):
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def client(net):
    return TestClient(create_app(net))


def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "model_loaded": True, "version": "1.0.0"}


def test_model(client):
    assert client.get("/model").json()["labels"][0] == "happiness"


def test_predict(client):
    r = client.post("/predict", files={"file": ("a.png", png_bytes(), "image/png")})
    assert r.status_code == 200
    body = r.json()
    assert body["label"] == "happiness"
    assert body["face_detected"] is False


def test_predict_options(client):
    r = client.post("/predict?detect_face=false&tta=false", files={"file": ("a.png", png_bytes((10, 10, 10)))})
    assert r.json()["label"] == "sadness"


def test_faces(net_with_faces):
    client = TestClient(create_app(net_with_faces))
    r = client.post("/predict/faces", files={"file": ("a.png", png_bytes(size=(100, 100)))})
    body = r.json()
    assert body["count"] == 2 and body["image_size"] == [100, 100]
    assert len(body["faces"]) == 2


def test_annotate_returns_png(client):
    r = client.post("/annotate", files={"file": ("a.png", png_bytes())})
    assert r.status_code == 200
    assert r.headers["content-type"] == "image/png"
    assert Image.open(io.BytesIO(r.content)).size == (64, 64)


@pytest.mark.parametrize("content", [b"", b"not an image"])
def test_bad_upload(client, content):
    assert client.post("/predict", files={"file": ("x.png", content)}).status_code == 422


def test_missing_file(client):
    assert client.post("/predict").status_code == 422


def test_health_before_loading():
    assert TestClient(create_app()).get("/health").json()["model_loaded"] is False
