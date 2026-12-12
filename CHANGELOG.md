# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [1.0.0]

### Added
- `emotionnet` Python package: `EmotionNet.from_pretrained`, `predict`, `predict_faces`, `predict_proba`.
- Weights hosted on the Hugging Face Hub (`Laskenta/emotionnet-b0`), downloaded on first use.
- Face detection with a bundled OpenCV Haar cascade, whole-image fallback, mirror test time augmentation.
- CLI: `emotionnet predict` (files, folders, JSON, CSV, annotated images), `webcam`, `serve`, `info`.
- FastAPI service with `/health`, `/model`, `/predict`, `/predict/faces`, `/annotate`.
- Gradio web demo with upload and webcam input.
- Training pipeline: data collection with MD5 de-duplication, balanced split with leakage check,
  two stage fine-tuning with MixUp and CutMix, baseline mode, evaluation with timing.
- `scripts/push_to_hub.py` to publish weights with a model card.
- Docker image, docker compose, Makefile, CI on Python 3.10 to 3.12.
- Original Kaggle notebook, figures and result tables.
