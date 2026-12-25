# EmotionNet B0: facial emotion recognition

Recognises five facial expressions: **happiness, sadness, anger, surprise,
neutral**.

Code, training scripts and notebook: <https://github.com/KingsleyTechie/emotionnet>

## Model details

| Item | Value |
|---|---|
| Architecture | EfficientNet-B0 (ImageNet weights) + GAP, Dropout 0.3, Dense 256 swish, Dropout 0.3, Dense 5 softmax |
| Parameters | 4,378,792 |
| Input | 224 x 224, grayscale copied to 3 channels, float values 0 to 255 (no extra normalisation) |
| Output order | happiness, sadness, anger, surprise, neutral |
| Framework | TensorFlow 2.20 / Keras 3 (`.keras` format) |
| Author | Nnaemeka Kingsley Ugwumba |
| Licence | MIT (model and code); see the dataset licences for the training images |

The file holds the proposed model trained with seed 42 (release 2.0.0). It
replaces the weights of release 1.0.0, which were trained on another split.

## How to use

```python
from emotionnet import EmotionNet

net = EmotionNet.from_pretrained("Laskenta/emotionnet-b0")
print(net.predict("photo.jpg"))          # finds the largest face, crops it, classifies it
```

Without the package:

```python
import numpy as np, keras
from huggingface_hub import hf_hub_download
from PIL import Image

model = keras.models.load_model(hf_hub_download("Laskenta/emotionnet-b0", "efficientnetb0_emotion_best.keras"),
                                compile=False)
face = Image.open("face_crop.jpg").convert("L").resize((224, 224), Image.BILINEAR)
x = np.repeat(np.asarray(face, np.float32)[None, :, :, None], 3, axis=3)
probs = model.predict(x)[0]
```

## Training data

FER-2013 and RAF-DB, restricted to the five classes (fear and disgust were left
out). Exact duplicate files were removed by MD5 (1,470 files, 61 of them
copies of 22 images with contradictory labels) and 19 unreadable files were dropped, leaving 42,836
unique images. Each class was split into 4,000 training, 500 validation and 500
test images; surprise, the smallest class, needed 122 repeated training
images. All images were converted to grayscale so that colour (RAF-DB) versus
grayscale (FER-2013) could not be used as a shortcut.

## Training procedure

* Stage 1: backbone frozen, head trained for 4 epochs with Adam 1e-3.
* Stage 2: whole network trained for 26 epochs with BatchNorm layers frozen,
  AdamW (weight decay 1e-4), 2 epoch warmup to 1e-4 then cosine decay. The epoch
  with the best validation accuracy was kept (epoch 25).
* Label smoothing 0.1. Half of the training batches used MixUp (alpha 0.2) or
  CutMix (alpha 1.0). Random flip, rotation, zoom, translation, contrast and
  brightness augmentation.
* Kaggle, NVIDIA T4 GPU, mixed precision, about 51 minutes.

## Evaluation (balanced test set, 2,500 images)

| | Accuracy | Macro F1 | Macro AUC |
|---|---|---|---|
| **This file (seed 42)** | **0.7808** | **0.7823** | **0.9440** |
| Proposed method, five seeds | 0.7810 ± 0.0012 | 0.7815 | 0.9446 |
| Standard EfficientNet-B0, five seeds | 0.7602 ± 0.0077 | 0.7602 | 0.9396 |

With mirror test time augmentation; this file reaches 0.7800 without it.
By source: FER2013 0.7445, RAF-DB 0.8623.

Class results, mean of five seeds of the proposed method (%):

| Class | Precision | Recall | F1 |
|---|---|---|---|
| happiness | 87.84 | 87.52 | 87.68 |
| sadness | 70.15 | 67.60 | 68.84 |
| anger | 79.54 | 71.32 | 75.20 |
| surprise | 88.89 | 88.60 | 88.73 |
| neutral | 65.86 | 75.44 | 70.32 |

On a dataset that was not used in training, the same method reached 68.61%
(FER2013 to RAF-DB) and 61.29% (RAF-DB to FER2013).

Time for one photograph with face detection: 42.7 ms on a T4 GPU, 103.9 ms on
four processor threads. The network alone needs 10.3 ms on the GPU.

## Limitations and risks

* **Five classes only.** Fear and disgust are not recognised; such faces will be
  assigned to one of the five classes.
* **Posed and web images.** FER-2013 faces are 48 x 48 pixel web images, many
  posed. Accuracy on spontaneous expressions, side views, poor light, masks or
  occlusion will be lower, and strong image noise lowers it sharply.
* **Sadness and neutral are the weakest classes** (F1 0.69 and 0.70) and are often
  confused with each other.
* **Expression is not emotion.** The model labels visible facial expressions; it
  cannot know what a person feels.
* **Demographic balance unknown.** The training sets were not audited for age,
  gender or skin tone balance, so performance may differ between groups.
* **Do not use** for decisions about people (hiring, policing, credit,
  education, health) or for surveillance.

## Citation

```bibtex
@software{ugwumba2026emotionnet,
  author = {Ugwumba, Nnaemeka Kingsley},
  title  = {EmotionNet: Facial Emotion Recognition with an Improved EfficientNet-B0},
  year   = {2026},
  url    = {https://github.com/KingsleyTechie/emotionnet}
}
```
