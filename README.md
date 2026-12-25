<div align="center">

# EmotionNet

**Facial emotion recognition with an improved EfficientNet-B0.**
Five expressions, one small model, ready for photos, webcams and web APIs.

[![CI](https://github.com/KingsleyTechie/emotionnet/actions/workflows/ci.yml/badge.svg)](https://github.com/KingsleyTechie/emotionnet/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)](pyproject.toml)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.16%2B-orange)](https://www.tensorflow.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Model on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20model-emotionnet--b0-yellow)](https://huggingface.co/Laskenta/emotionnet-b0)
![Test accuracy](https://img.shields.io/badge/test%20accuracy-78.1%25-brightgreen)
![Macro AUC](https://img.shields.io/badge/macro%20AUC-0.945-brightgreen)

</div>

EmotionNet finds the faces in an image and labels each one as **happiness,
sadness, anger, surprise** or **neutral**. It is an EfficientNet-B0 trained on
FER-2013 and RAF-DB with a careful data pipeline (duplicate removal, balanced
classes, a leakage check) and a stronger training method (two stage
fine-tuning, MixUp, CutMix, augmentation, label smoothing).

```text
> emotionnet predict group_photo.jpg --all-faces --annotate out
group_photo.jpg: happiness (94.1%)  [face 1 at [412, 120, 168, 168]]
group_photo.jpg: neutral (71.8%)    [face 2 at [118, 160, 140, 140]]
```

<sub>Illustrative output; your numbers depend on the photo.</sub>

## Contents

* [Highlights](#highlights)
* [Quick start](#quick-start)
* [Python, CLI, webcam, REST API, web demo, Docker](#usage)
* [Results](#results)
* [How it works](#how-it-works)
* [Reproduce the training](#reproduce-the-training)
* [Limitations and responsible use](#limitations-and-responsible-use)
* [Repository layout](#repository-layout)
* [Citation](#citation)

## Highlights

* **78.10% ± 0.12 accuracy over five seeds**, against 76.02% ± 0.77 for the
  standard EfficientNet-B0: a gain of 2.07 points (95% interval 1.23 to 2.91).
* **We know where the gain comes from**: 15 configurations show that it comes
  from the training method and not from the new head, and that no single
  technique explains it.
* **More robust**: ahead of the standard model in 30 of 32 altered image
  conditions, most clearly for turned and covered faces.
* **Compared fairly**: MobileNet, MobileNetV2, ResNet50 and DenseNet121 were
  trained on the same data with the same method. None differs significantly.
* **Tested on unseen data**: 68.61% on RAF-DB when trained on FER2013 only, and
  61.29% the other way round.
* **Honest data pipeline**: 1,470 duplicate or conflicting files removed, no
  identical image in two subsets, an audit of highly similar images, and
  grayscale conversion so that colour cannot reveal the dataset.
* **Small**: 4.4 M parameters. The full pipeline with face detection takes
  43 ms per photo on an NVIDIA T4 and 104 ms on four processor threads.
* **Ready to deploy**: Python package, CLI (files, folders, CSV, annotated
  images), live webcam mode, FastAPI service, Gradio demo, Docker, CI.
* **Weights on the Hugging Face Hub**, downloaded automatically on first use.

## Quick start

```bash
pip install "emotionnet[api] @ git+https://github.com/KingsleyTechie/emotionnet"
emotionnet predict photo.jpg
```

The first run downloads the model from
[huggingface.co/Laskenta/emotionnet-b0](https://huggingface.co/Laskenta/emotionnet-b0)
and caches it.

Windows (Command Prompt), from a clone:

```bat
git clone https://github.com/KingsleyTechie/emotionnet.git
cd emotionnet
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[api,demo]"
emotionnet predict C:\Users\me\Pictures\selfie.jpg -v
```

## Usage

### Python

```python
from emotionnet import EmotionNet

net = EmotionNet.from_pretrained()            # or a local .keras file / folder / another Hub id

p = net.predict("photo.jpg")                  # largest face
print(p.label, p.confidence, p.box)           # e.g. happiness 0.94 [412, 120, 168, 168]
print(p.probabilities)                        # all five classes

for face in net.predict_faces("group.jpg"):   # every face, largest first
    print(face.label, face.box)

net.predict("face_crop.png", detect_face=False)   # image is already a face crop
net.predict(numpy_rgb_array)                      # paths, bytes, PIL images and arrays all work

from emotionnet.draw import annotate
annotate("group.jpg", net.predict_faces("group.jpg")).save("group_annotated.png")
```

### Command line

```bash
emotionnet predict photo.jpg                       # largest face
emotionnet predict photos/ --all-faces             # a whole folder, every face
emotionnet predict photos/ --csv results.csv       # spreadsheet with all probabilities
emotionnet predict photo.jpg --annotate out/       # save images with boxes and labels
emotionnet predict crops/ --no-face                # images are already face crops
emotionnet predict photo.jpg --json -v             # JSON, all probabilities
emotionnet webcam                                  # live, press q to quit
emotionnet serve --port 8000                       # REST API
emotionnet info
```

### Webcam

```bash
pip uninstall -y opencv-python-headless && pip install opencv-python   # desktop build with windows
emotionnet webcam --camera 0 --every 3
```

### REST API

```bash
emotionnet serve
curl -X POST http://localhost:8000/predict -F "file=@photo.jpg"
curl -X POST http://localhost:8000/annotate -F "file=@group.jpg" --output annotated.png
```

Endpoints: `GET /health`, `GET /model`, `POST /predict`, `POST /predict/faces`,
`POST /annotate`. Interactive docs at `http://localhost:8000/docs`. Full
reference: [docs/api.md](docs/api.md).

### Web demo

```bash
pip install -e ".[demo]"
python app/gradio_app.py
```

Upload a photo or use the webcam in the browser. The same file runs as a free
Hugging Face Space ([docs/deployment.md](docs/deployment.md)).

### Docker

```bash
docker compose up --build        # API on http://localhost:8000
```

## Results

69 training runs, one protocol, three to five seeds. Everything, including every
single run, is in [docs/results.md](docs/results.md) and [results/](results).

### Proposed against standard, and the ablation

| Configuration | Seeds | Accuracy (%) | Macro F1 (%) | Gain over standard, points (95% interval) | Adjusted p | Gap to proposed | Adjusted p |
|---|---|---|---|---|---|---|---|
| Standard EfficientNet-B0 | 5 | 76.02 ± 0.77 | 76.02 | reference |  | -2.07 | 0.003 |
| Modified head only | 3 | 76.29 ± 0.21 | 76.22 | +0.45 (-0.24 to +1.17) | 0.424 | -1.81 | 0.007 |
| Head + two stage tuning | 3 | 76.32 ± 0.37 | 76.35 | +0.48 (-0.41 to +1.39) | 0.424 | -1.79 | 0.005 |
| Head + label smoothing | 3 | 76.49 ± 0.32 | 76.53 | +0.65 (-0.07 to +1.37) | 0.258 | -1.61 | 0.009 |
| Head + augmentation | 3 | 76.97 ± 0.43 | 76.99 | +1.13 (+0.24 to +2.00) | 0.061 | -1.13 | 0.034 |
| Head + Mixup | 3 | 76.84 ± 0.17 | 76.86 | +1.00 (+0.28 to +1.75) | 0.053 | -1.27 | 0.034 |
| Head + CutMix | 3 | 76.79 ± 0.44 | 76.76 | +0.95 (+0.17 to +1.71) | 0.067 | -1.32 | 0.032 |
| **Proposed (full method)** | 5 | 78.10 ± 0.12 | 78.15 | +2.07 (+1.23 to +2.91) | 0.003 | reference |  |
| Full without modified head | 3 | 77.85 ± 0.43 | 77.90 | +2.01 (+1.09 to +2.96) | 0.003 | -0.25 | 1.000 |
| Full without two stage tuning | 3 | 77.85 ± 0.47 | 77.86 | +2.01 (+1.13 to +2.87) | 0.003 | -0.25 | 1.000 |
| Full without label smoothing | 3 | 77.93 ± 0.09 | 77.97 | +2.09 (+1.16 to +3.04) | 0.003 | -0.17 | 1.000 |
| Full without augmentation | 3 | 77.39 ± 0.41 | 77.43 | +1.55 (+0.67 to +2.45) | 0.006 | -0.72 | 0.566 |
| Full without Mixup | 3 | 78.03 ± 0.38 | 78.08 | +2.19 (+1.25 to +3.13) | 0.003 | -0.08 | 1.000 |
| Full without CutMix | 3 | 77.65 ± 0.40 | 77.69 | +1.81 (+0.91 to +2.72) | 0.004 | -0.45 | 0.566 |
| Full without Mixup and CutMix | 5 | 77.26 ± 0.13 | 77.33 | +1.23 (+0.45 to +2.03) | 0.018 | -0.84 | 0.020 |

<p align="center"><img src="assets/figures/ablation_gain.png" width="80%" alt="Gain of each configuration over the standard model"></p>

### Other networks trained the same way

| Network | Seeds | Accuracy (%) | Macro F1 (%) | AUC | Parameters | Difference from proposed, points (95% interval) | Adjusted p |
|---|---|---|---|---|---|---|---|
| **EfficientNet-B0 (proposed)** | 5 | 78.10 ± 0.12 | 78.15 | 0.945 | 4,378,792 | reference |  |
| MobileNet | 3 | 77.32 ± 1.06 | 77.40 | 0.948 | 3,492,549 | -0.79 (-1.87 to +0.27) | 0.291 |
| MobileNetV2 | 3 | 77.92 ± 0.04 | 77.97 | 0.949 | 2,587,205 | -0.19 (-1.27 to +0.89) | 0.742 |
| ResNet50 | 3 | 79.39 ± 0.36 | 79.42 | 0.949 | 24,113,541 | +1.28 (+0.24 to +2.32) | 0.066 |
| DenseNet121 | 3 | 78.99 ± 0.70 | 79.05 | 0.950 | 7,301,189 | +0.88 (-0.11 to +1.88) | 0.239 |

EfficientNet-B0 is not the most accurate network here, and MobileNetV2 matches it
with fewer parameters.

### Classes

| Class | Standard precision | Standard recall | Standard F1 | Proposed precision | Proposed recall | Proposed F1 |
|---|---|---|---|---|---|---|
| happiness | 85.64 | 86.84 | 86.21 | 87.84 | 87.52 | 87.68 |
| sadness | 68.66 | 65.04 | 66.79 | 70.15 | 67.60 | 68.84 |
| anger | 73.89 | 70.88 | 72.31 | 79.54 | 71.32 | 75.20 |
| surprise | 87.33 | 87.16 | 87.23 | 88.89 | 88.60 | 88.73 |
| neutral | 65.09 | 70.20 | 67.54 | 65.86 | 75.44 | 70.32 |

<p align="center"><img src="assets/figures/confusion_matrices.png" width="85%" alt="Confusion matrices"></p>

### A dataset never used in training

| Trained on | Tested on | Images | Accuracy (%) | Macro F1 (%) | AUC |
|---|---|---|---|---|---|
| FER2013 | FER2013 (own test images) | 2,297 | 73.95 | 74.61 ± 0.31 | 0.932 |
| FER2013 | RAF-DB (unseen) | 14,087 | 68.61 | 62.20 ± 1.09 | 0.905 |
| RAF-DB | RAF-DB (own test images) | 1,312 | 87.27 | 86.37 ± 1.05 | 0.973 |
| RAF-DB | FER2013 (unseen) | 28,749 | 61.29 | 57.63 ± 0.38 | 0.857 |

### Altered images

<p align="center"><img src="assets/figures/robustness.png" width="85%" alt="Accuracy under 32 altered conditions"></p>

### Time for one photograph (ms)

| Device | Decoding | Face detection | Crop and resize | Network, one pass | Network, with mirror | Full pipeline |
|---|---|---|---|---|---|---|
| Tesla T4 GPU | 1.1 | 28.7 | 0.5 | 10.3 | 12.4 | 42.7 |
| Processor, four threads | 1.3 | 30.1 | 0.5 | 41.9 | 71.4 | 103.9 |
| Processor, one thread | 1.2 | 62.3 | 0.4 | 43.5 | 93.8 | 158.5 |

### Release 1.0.0

The first release reported 78.68% from one run on another split with a longer
schedule. Those files are kept in [results/v1/](results/v1). They are not
comparable with the numbers above.

## How it works

```
 image ──► face detection ──► crop + 15% margin ──► grayscale, 224 x 224 ──► EfficientNet-B0 ──► softmax
            (Haar cascade)        (each face)          (3 equal channels)    + head 256        5 emotions
                                                                                   │
                                                          mirror image ────────────┘ (average = TTA)
```

1. **Data.** FER-2013 and RAF-DB, five classes (fear and disgust left out).
   Exact duplicates removed by MD5 and conflicting labels discarded, leaving
   42,836 unique images. Per class: 4,000 train, 500 validation, 500 test.

   <img src="assets/figures/study_design.png" width="75%" alt="Study design">
2. **Model.** EfficientNet-B0 with ImageNet weights, then global average
   pooling, dropout 0.3, a 256 unit swish layer with L2 1e-4, dropout 0.3 and a
   five way softmax. The standard
   model has only pooling, dropout 0.2 and the softmax.
3. **Stage 1.** Backbone frozen, head trained for 4 epochs (Adam 1e-3).
4. **Stage 2.** Whole network fine-tuned for 26 epochs with BatchNorm frozen:
   AdamW, weight decay 1e-4, warmup to 1e-4 then cosine decay, label smoothing
   0.1, random flip, rotation, zoom, translation, contrast and brightness, and
   MixUp (alpha 0.2) or CutMix (alpha 1.0) on half the batches. The epoch with
   the best validation accuracy is kept.
5. **Inference.** Each face is classified together with its mirror image and
   the two predictions are averaged.

## Reproduce the training

```bash
pip install -e ".[train]"
# download the data (see docs/dataset.md)
python training/prepare_data.py --data-root data/facial-emotion-recognition2 --out data/split.csv
python training/train.py    --split data/split.csv --out models          # proposed method
python training/train.py    --split data/split.csv --out models/standard --recipe standard
python training/evaluate.py --model models/efficientnetb0_emotion_best.keras --split data/split.csv
```

A GPU is strongly recommended (about 52 minutes for the proposed model on one
T4). [notebooks/controlled_experiments.ipynb](notebooks/controlled_experiments.ipynb)
repeats all 69 runs and writes every table. To publish your own weights see
[docs/deployment.md](docs/deployment.md#2-publishing-your-own-copy-of-the-weights).

## Limitations and responsible use

* **Five classes.** Fear and disgust are not recognised and will be mapped to
  the closest of the five.
* **Expression is not emotion.** The model describes the visible expression;
  it cannot know what a person feels.
* **Data limits.** FER-2013 images are tiny and many expressions in both
  datasets are posed or exaggerated. Expect lower accuracy on subtle,
  spontaneous expressions, side views, poor lighting, masks and glasses. Strong image noise
  hurts this model more than the standard one.
* **Sadness and neutral are the weakest classes** (F1 about 0.69 and 0.70).
* **New sources.** Accuracy falls by 5 to 26 points on a dataset that was not
  used in training.
* **Fairness not audited.** The training data has not been checked for balance
  across age, gender or skin tone; accuracy may differ between groups.
* **Face detection** uses a classic Haar cascade: fast and dependency free, but
  it can miss small, tilted or partly hidden faces.
* **Do not use** EmotionNet to make decisions about people (hiring, education,
  policing, credit, health) or for surveillance. Ask for consent before
  analysing someone's face.

## Repository layout

```
emotionnet/
├── src/emotionnet/          package: model, preprocessing, face detection, drawing, API, CLI
├── app/gradio_app.py        web demo (Hugging Face Spaces ready)
├── training/                data preparation, model definition, training, evaluation
├── scripts/push_to_hub.py   upload trained weights to the Hugging Face Hub
├── notebooks/               controlled experiments, and the notebook of release 1.0.0
├── results/                 every run and table as JSON / CSV (v1/ holds release 1.0.0)
├── assets/figures/          figures of the study (v1/ holds release 1.0.0)
├── docs/                    model card, results, data, API, deployment
├── examples/                quick start and API client scripts
├── tests/                   pytest suite (runs without TensorFlow or the model)
├── Dockerfile, docker-compose.yml, Makefile
└── pyproject.toml
```

## Why the model is not in this repository

GitHub warns about files above 50 MB, refuses files above 100 MB, and every new version of a binary file
stays in the git history forever. The Hugging Face Hub is made for model files:
free, versioned and fast, with download support built into the package. The
code always points at the Hub copy, so the repository stays light and nobody
has to fetch the weights by hand.

## Citation

```bibtex
@software{ugwumba2026emotionnet,
  author = {Ugwumba, Nnaemeka Kingsley},
  title  = {EmotionNet: Facial Emotion Recognition with an Improved EfficientNet-B0},
  version = {2.0.0},
  year   = {2026},
  url    = {https://github.com/KingsleyTechie/emotionnet}
}
```

## Acknowledgements

FER-2013 (Goodfellow et al., 2013) and RAF-DB (Li, Deng and Du, 2017).
EfficientNet (Tan and Le, 2019). Face detection with OpenCV's frontal face Haar
cascade by Rainer Lienhart (see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).
Built with TensorFlow, Keras, OpenCV, FastAPI and Gradio.

## License

Code and model: [MIT](LICENSE) © Nnaemeka Kingsley Ugwumba.
The training images are not part of this repository and remain under their own
licences.
