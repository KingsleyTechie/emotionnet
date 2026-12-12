"""REST API: ``uvicorn emotionnet.api:app`` or ``emotionnet serve``."""

from __future__ import annotations

import io
from typing import Any

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import StreamingResponse
from PIL import UnidentifiedImageError
from pydantic import BaseModel

from . import __version__
from .preprocess import load_image

MAX_BYTES = 10 * 1024 * 1024


class PredictionOut(BaseModel):
    label: str
    confidence: float
    probabilities: dict[str, float]
    box: list[int] | None = None
    face_detected: bool


class FacesOut(BaseModel):
    faces: list[PredictionOut]
    count: int
    image_size: list[int]


def create_app(net: Any = None) -> FastAPI:
    """Build the application. Pass a loaded :class:`~emotionnet.EmotionNet` (or a test double)."""
    app = FastAPI(title="EmotionNet API", version=__version__,
                  description="Facial emotion recognition (happiness, sadness, anger, surprise, neutral) "
                              "with a fine-tuned EfficientNet-B0.")
    state: dict[str, Any] = {"net": net}

    def get_net() -> Any:
        if state["net"] is None:
            from .model import EmotionNet
            state["net"] = EmotionNet.from_pretrained()
        return state["net"]

    async def read_image(file: UploadFile):
        data = await file.read()
        if not data:
            raise HTTPException(422, "empty file")
        if len(data) > MAX_BYTES:
            raise HTTPException(413, "image larger than 10 MB")
        try:
            return load_image(data)
        except (UnidentifiedImageError, OSError) as exc:
            raise HTTPException(422, "file is not a readable image") from exc

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "model_loaded": state["net"] is not None, "version": __version__}

    @app.get("/model")
    def model_info() -> dict[str, Any]:
        return get_net().info()

    @app.post("/predict", response_model=PredictionOut)
    async def predict(file: UploadFile = File(..., description="JPEG, PNG, BMP or WebP image"),
                      detect_face: bool = Query(True, description="crop to the largest face first"),
                      tta: bool = Query(True, description="average with the mirrored image")) -> dict[str, Any]:
        img = await read_image(file)
        return get_net().predict(img, tta=tta, detect_face=detect_face).to_dict()

    @app.post("/predict/faces", response_model=FacesOut)
    async def predict_faces(file: UploadFile = File(...), tta: bool = Query(True),
                            max_faces: int = Query(10, ge=1, le=50)) -> dict[str, Any]:
        img = await read_image(file)
        preds = get_net().predict_faces(img, tta=tta, max_faces=max_faces)
        faces = [p.to_dict() for p in preds]
        return {"faces": faces, "count": sum(p.face_detected for p in preds), "image_size": [img.width, img.height]}

    @app.post("/annotate", response_class=StreamingResponse,
              responses={200: {"content": {"image/png": {}}}})
    async def annotate_image(file: UploadFile = File(...), tta: bool = Query(True)) -> StreamingResponse:
        from .draw import annotate

        img = await read_image(file)
        out = annotate(img, get_net().predict_faces(img, tta=tta))
        buf = io.BytesIO()
        out.save(buf, format="PNG")
        buf.seek(0)
        return StreamingResponse(buf, media_type="image/png")

    return app


app = create_app()
