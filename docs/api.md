# REST API

```bat
pip install "emotionnet[api] @ git+https://github.com/KingsleyTechie/emotionnet"
emotionnet serve --port 8000
```

Interactive documentation: <http://localhost:8000/docs>. The model loads on the
first request (downloaded from the Hub the very first time). Images are
processed in memory and never written to disk.

## `GET /health`

```json
{"status": "ok", "model_loaded": false, "version": "1.0.0"}
```

## `GET /model`

```json
{"labels": ["happiness", "sadness", "anger", "surprise", "neutral"],
 "input_size": 224, "parameters": 4378792, "backbone": "EfficientNet-B0"}
```

## `POST /predict`

Multipart upload with the field `file`. Query options:

| Option | Default | Meaning |
|---|---|---|
| `detect_face` | `true` | crop to the largest face first; set `false` for images that are already face crops |
| `tta` | `true` | average with the mirrored image (as in the reported results) |

```bash
curl -X POST "http://localhost:8000/predict" -F "file=@photo.jpg"
```

```json
{
  "label": "happiness",
  "confidence": 0.9412,
  "probabilities": {"happiness": 0.9412, "sadness": 0.0102, "anger": 0.0081, "surprise": 0.0232, "neutral": 0.0173},
  "box": [112, 64, 180, 180],
  "face_detected": true
}
```

`box` is `[x, y, width, height]` in the uploaded image. When no face is found,
the whole image is classified and `face_detected` is `false`.

## `POST /predict/faces`

Every face in the image (largest first, up to `max_faces`, default 10).

```json
{"faces": [{"label": "neutral", "...": "..."}, {"label": "surprise", "...": "..."}],
 "count": 2, "image_size": [1280, 720]}
```

## `POST /annotate`

Returns a PNG of the uploaded image with a box and label drawn on every face.

```bash
curl -X POST "http://localhost:8000/annotate" -F "file=@group.jpg" --output group_annotated.png
```

## Errors

| Code | Meaning |
|---|---|
| 413 | Image larger than 10 MB |
| 422 | Missing, empty or unreadable file |
| 500 | Model could not be loaded (check `EMOTIONNET_MODEL` and network access) |

## Python client

```python
import httpx

with open("photo.jpg", "rb") as fh:
    r = httpx.post("http://localhost:8000/predict", files={"file": fh})
print(r.json()["label"])
```
