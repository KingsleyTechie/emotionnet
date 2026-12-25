# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [2.0.0]

### Changed
- New released weights: the proposed model trained with seed 42 under the controlled protocol (test accuracy 0.7808).
- `training/train.py` uses named recipes (`proposed`, `standard`, `v1`, `v1-baseline`); `--baseline` is now `--recipe v1-baseline`.
- All documented results now come from repeated seeds. The gain attributed to MixUp and CutMix in 1.0.0 (1.9 points)
  also reflected a longer schedule; under one schedule it is 0.84 points.

### Added
- `notebooks/controlled_experiments.ipynb`: 69 training runs covering the ablation, MobileNet, MobileNetV2, ResNet50,
  DenseNet121, cross dataset tests, 32 altered image conditions, a search for similar images and timing.
- `results/all_training_runs.csv`, `results/all_runs.json` and one table per experiment.
- Figures of the study in `assets/figures/`.

### Moved
- Results, figures and notebook of release 1.0.0 to `results/v1/`, `assets/figures/v1/` and `notebooks/v1_...ipynb`.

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
