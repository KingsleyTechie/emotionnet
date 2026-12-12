<div align="center">

# EmotionNet

**Facial emotion recognition with an improved EfficientNet-B0.**
Five expressions, one small model, ready for photos, webcams and web APIs.

[![CI](https://github.com/KingsleyTechie/emotionnet/actions/workflows/ci.yml/badge.svg)](https://github.com/KingsleyTechie/emotionnet/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)](pyproject.toml)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.16%2B-orange)](https://www.tensorflow.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Model on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20model-emotionnet--b0-yellow)](https://huggingface.co/Laskenta/emotionnet-b0)
![Test accuracy](https://img.shields.io/badge/test%20accuracy-78.7%25-brightgreen)
![Macro AUC](https://img.shields.io/badge/macro%20AUC-0.948-brightgreen)

</div>

EmotionNet finds the faces in an image and labels each one as **happiness,
sadness, anger, surprise** or **neutral**. It is an EfficientNet-B0 trained on
FER-2013 and RAF-DB with a careful data pipeline (duplicate removal, balanced
classes, a leakage check) and a stronger training recipe (two stage
fine-tuning, MixUp, CutMix, label smoothing, cosine schedule).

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

* **78.7% accuracy and 0.948 macro AUC** on a balanced, de-duplicated test set
  of 2,500 faces drawn from two datasets.
* **Small and fast**: 4.4 M parameters; 2.1 ms per image in batches and 8.5 ms
  for a single image on an NVIDIA T4 (over 100 frames per second for the network alone).
* **Works on real photos**: built-in face detection crops every face before
  classifying it, with a whole-image fallback for images that are already
  face crops.
* **Honest data pipeline**: 1,470 duplicate files removed (22 of them had
  contradictory labels), an MD5 check that no test image appears in training,
  and grayscale conversion so the model cannot tell the datasets apart by
  colour.
* **Measured improvement**: the improved recipe adds 1.9 points of accuracy and
  1.8 points of macro F1 over the baseline run on the same split.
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

From the saved outputs of
[the training notebook](notebooks/efficientnet_b0_facial_emotion_recognition.ipynb)
(Kaggle, two NVIDIA T4 GPUs). Details: [docs/results.md](docs/results.md).

### Test set (500 faces per class)

| Class | Precision | Recall | F1 | ROC AUC |
|---|---|---|---|---|
| happiness | 0.882 | 0.868 | 0.875 | 0.981 |
| sadness | 0.706 | 0.726 | 0.716 | 0.924 |
| anger | 0.811 | 0.736 | 0.772 | 0.933 |
| surprise | 0.894 | 0.862 | 0.878 | 0.978 |
| neutral | 0.665 | 0.742 | 0.701 | 0.923 |
| **Macro** | **0.792** | **0.787** | **0.788** | **0.948** |

Accuracy: **0.7868** with mirror test time augmentation, 0.7824 without.

<p align="center">
  <img src="assets/figures/confusion_matrix_counts.png" width="46%" alt="Confusion matrix">
  <img src="assets/figures/roc_curves.png" width="46%" alt="ROC curves">
</p>

Happiness and surprise are the easiest classes. Most errors happen between
sadness, neutral and anger, which differ by small changes around the brows and
mouth.

### Baseline run versus improved run (same split)

| Metric | Baseline | Improved |
|---|---|---|
| Validation accuracy | 0.7740 | **0.7904** |
| Test accuracy (TTA) | 0.7680 | **0.7868** |
| Macro F1 | 0.7700 | **0.7883** |
| Macro AUC | 0.9462 | **0.9478** |
| F1 sadness | 0.6870 | **0.7160** |
| F1 anger | 0.7401 | **0.7715** |

MixUp and CutMix let the network keep learning for longer (best epoch 39
instead of 23), and the hardest classes gain the most.

<p align="center"><img src="assets/figures/training_curves.png" width="85%" alt="Training curves"></p>

### By source dataset

| Source | Test images | Accuracy |
|---|---|---|
| FER-2013 (48 x 48 web images) | 1,667 | 0.757 |
| RAF-DB (aligned photographs) | 833 | 0.846 |

### Size and speed (NVIDIA T4)

| Parameters | Batch of 32 | Single image |
|---|---|---|
| 4,378,792 | 2.10 ms per image | 8.50 ms |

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

   <img src="assets/figures/dataset_distribution.png" width="70%" alt="Dataset distribution">
2. **Model.** EfficientNet-B0 with ImageNet weights, then global average
   pooling, dropout 0.3, a 256 unit swish layer with L2 1e-4, dropout 0.3 and a
   five way softmax. Random flip, rotation, zoom, translation, contrast and
   brightness layers are part of the model and switch off at inference.
3. **Stage 1.** Backbone frozen, head trained for 6 epochs (Adam 1e-3).
4. **Stage 2.** Whole network fine-tuned with BatchNorm frozen: AdamW, weight
   decay 1e-4, warmup to 1e-4 then cosine decay, label smoothing 0.1, MixUp
   (alpha 0.2) or CutMix (alpha 1.0) on half the batches, early stopping on
   validation accuracy.
5. **Inference.** Each face is classified together with its mirror image and
   the two predictions are averaged.

## Reproduce the training

```bash
pip install -e ".[train]"
# download the data (see docs/dataset.md)
python training/prepare_data.py --data-root data/facial-emotion-recognition2 --out data/split.csv
python training/train.py    --split data/split.csv --out models          # improved recipe
python training/train.py    --split data/split.csv --out models/baseline --baseline
python training/evaluate.py --model models/efficientnetb0_emotion_best.keras --split data/split.csv
```

A GPU is strongly recommended (the improved run took about two hours of
fine-tuning on two T4 GPUs). The complete original pipeline with every figure
is in [notebooks/](notebooks/). To publish your own weights see
[docs/deployment.md](docs/deployment.md#2-publishing-your-own-copy-of-the-weights).

## Limitations and responsible use

* **Five classes.** Fear and disgust are not recognised and will be mapped to
  the closest of the five.
* **Expression is not emotion.** The model describes the visible expression;
  it cannot know what a person feels.
* **Data limits.** FER-2013 images are tiny and many expressions in both
  datasets are posed or exaggerated. Expect lower accuracy on subtle,
  spontaneous expressions, side views, poor lighting, masks and glasses.
* **Sadness and neutral are the weakest classes** (F1 about 0.70).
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
├── notebooks/               original Kaggle notebook with all outputs
├── results/                 metrics and tables as JSON / CSV
├── assets/figures/          figures produced by the notebook
├── docs/                    model card, results, data, API, deployment
├── examples/                quick start and API client scripts
├── tests/                   pytest suite (runs without TensorFlow or the model)
├── Dockerfile, docker-compose.yml, Makefile
└── pyproject.toml
```

## Why the model is not in this repository

The trained model file is about 50 MB (more with optimizer state). GitHub warns
above 50 MB, refuses files above 100 MB, and every new version of a binary file
stays in the git history forever. The Hugging Face Hub is made for model files:
free, versioned and fast, with download support built into the package. The
code always points at the Hub copy, so the repository stays light and nobody
has to fetch the weights by hand.

## Citation

```bibtex
@software{ugwumba2026emotionnet,
  author = {Ugwumba, Nnaemeka Kingsley},
  title  = {EmotionNet: Facial Emotion Recognition with an Improved EfficientNet-B0},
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
