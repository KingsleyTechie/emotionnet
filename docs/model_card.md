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

The random augmentation layers are part of the saved model and are inactive at
inference time.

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
out). Exact duplicate files were removed by MD5 (1,470 images, of which 22 had
contradictory labels) and 19 unreadable files were dropped, leaving 42,836
unique images. Each class was split into 4,000 training, 500 validation and 500
test images; surprise, the smallest class, needed about 120 repeated training
images. All images were converted to grayscale so that colour (RAF-DB) versus
grayscale (FER-2013) could not be used as a shortcut.

## Training procedure

* Stage 1: backbone frozen, head trained for 6 epochs with Adam 1e-3.
* Stage 2: whole network trained with BatchNorm layers frozen, AdamW (weight
  decay 1e-4), 2 epoch warmup to 1e-4 then cosine decay, up to 50 epochs,
  early stopping on validation accuracy (patience 15). Best epoch: 39.
* Label smoothing 0.1. Half of the training batches used MixUp (alpha 0.2) or
  CutMix (alpha 1.0). Random flip, rotation, zoom, translation, contrast and
  brightness augmentation.
* Kaggle, two NVIDIA T4 GPUs, mixed precision, 124.6 minutes of fine-tuning.

## Evaluation (balanced test set, 2,500 images)

| Class | Precision | Recall | F1 | ROC AUC |
|---|---|---|---|---|
| happiness | 0.882 | 0.868 | 0.875 | 0.981 |
| sadness | 0.706 | 0.726 | 0.716 | 0.924 |
| anger | 0.811 | 0.736 | 0.772 | 0.933 |
| surprise | 0.894 | 0.862 | 0.878 | 0.978 |
| neutral | 0.665 | 0.742 | 0.701 | 0.923 |
| **Macro** | **0.792** | **0.787** | **0.788** | **0.948** |

Accuracy 0.7868 with mirror test time augmentation (0.7824 without).
By source: FER-2013 0.757, RAF-DB 0.846.

Speed on one T4: 2.10 ms per image at batch 32, 8.5 ms for a single image.

## Limitations and risks

* **Five classes only.** Fear and disgust are not recognised; such faces will be
  assigned to one of the five classes.
* **Posed and web images.** FER-2013 faces are 48 x 48 pixel web images, many
  posed. Accuracy on spontaneous expressions, side views, poor light, masks or
  occlusion will be lower.
* **Sadness and neutral are the weakest classes** (F1 around 0.70) and are often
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
