# EmotionNet REST API, CPU only.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TF_CPP_MIN_LOG_LEVEL=2 \
    HF_HOME=/models/hf

WORKDIR /app

RUN pip install "tensorflow-cpu>=2.16"

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
# tensorflow-cpu already provides TensorFlow, so skip the full GPU wheel
RUN pip install --no-deps . && \
    pip install "numpy>=1.24" "pillow>=10.0" "opencv-python-headless>=4.8,<5" "huggingface_hub>=0.23" \
                "fastapi>=0.110" "uvicorn[standard]>=0.29" "python-multipart>=0.0.9" "pydantic>=2.6"

ARG PRELOAD_MODEL=0
ARG EMOTIONNET_MODEL=Laskenta/emotionnet-b0
ENV EMOTIONNET_MODEL=${EMOTIONNET_MODEL}
RUN if [ "$PRELOAD_MODEL" = "1" ]; then python -c "from emotionnet import EmotionNet; EmotionNet.from_pretrained()"; fi

RUN useradd --create-home appuser && mkdir -p /models && chown -R appuser /models
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["uvicorn", "emotionnet.api:app", "--host", "0.0.0.0", "--port", "8000"]
