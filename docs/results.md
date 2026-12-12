# Results

Every number below comes from the saved outputs of
[`notebooks/efficientnet_b0_facial_emotion_recognition.ipynb`](../notebooks/efficientnet_b0_facial_emotion_recognition.ipynb).
Machine readable copies are in [`results/`](../results).

## 1. Data

| Class | FER-2013 | RAF-DB | Unique total | Train | Val | Test |
|---|---|---|---|---|---|---|
| happiness | 8,794 | 5,946 | 14,740 | 4,000 | 500 | 500 |
| sadness | 5,920 | 2,460 | 8,380 | 4,000 | 500 | 500 |
| anger | 4,726 | 866 | 5,592 | 4,000 | 500 | 500 |
| surprise | 3,259 | 1,619 | 4,878 | 4,000 | 500 | 500 |
| neutral | 6,050 | 3,196 | 9,246 | 4,000 | 500 | 500 |
| **Total** | 28,749 | 14,087 | 42,836 | 20,000 | 2,500 | 2,500 |

Counts after removing 1,470 duplicate or conflicting files and 19 unreadable
files. No image (by MD5) appears in more than one split. The validation and
test sets contain only unique images; repeats exist only in the training set
of the surprise class.

![Dataset distribution](../assets/figures/dataset_distribution.png)

## 2. Training

The dashed line marks the switch from training the head (6 epochs) to
fine-tuning the whole network. Training accuracy is measured on augmented and
mixed batches, which is why it stays below the clean training accuracy of
0.9736.

![Training curves](../assets/figures/training_curves.png)

Best epoch 39: validation accuracy 0.7904, validation loss 0.9157.

## 3. Test set

| | No TTA | Mirror TTA |
|---|---|---|
| Accuracy | 0.7824 | **0.7868** |

| Class | Precision | Recall | F1 | AUC |
|---|---|---|---|---|
| happiness | 0.8821 | 0.8680 | 0.8750 | 0.9807 |
| sadness | 0.7062 | 0.7260 | 0.7160 | 0.9241 |
| anger | 0.8106 | 0.7360 | 0.7715 | 0.9331 |
| surprise | 0.8942 | 0.8620 | 0.8778 | 0.9783 |
| neutral | 0.6649 | 0.7420 | 0.7013 | 0.9229 |
| **Macro** | **0.7916** | **0.7868** | **0.7883** | **0.9478** |

Happiness and surprise have distinctive mouth and eye shapes and are recognised
best. Sadness, neutral and anger share subtle cues (a closed mouth, lowered
brows) and account for most errors.

![Confusion matrix](../assets/figures/confusion_matrix.png)
![Confusion matrix (counts)](../assets/figures/confusion_matrix_counts.png)
![ROC curves](../assets/figures/roc_curves.png)

### By source dataset

| Source | Test accuracy |
|---|---|
| FER-2013 | 0.757 |
| RAF-DB | 0.846 |

RAF-DB images are aligned 100 x 100 photographs; FER-2013 images are 48 x 48
pixel crops upscaled to 224, with less detail to work with.

## 4. Effect of the improvements

The first run used the same split and model without MixUp/CutMix, with 40
fine-tuning epochs and patience 8.

| Metric | Baseline run | Improved run | Change |
|---|---|---|---|
| Best epoch | 23 | 39 | |
| Validation accuracy | 0.7740 | 0.7904 | +1.6 points |
| Test accuracy (TTA) | 0.7680 | 0.7868 | +1.9 points |
| Macro F1 | 0.7700 | 0.7883 | +1.8 points |
| Macro AUC | 0.9462 | 0.9478 | +0.2 points |
| F1 sadness | 0.6870 | 0.7160 | +2.9 points |
| F1 anger | 0.7401 | 0.7715 | +3.1 points |

Mixing images regularises the network, so it keeps improving for longer (best
epoch 39 instead of 23) and the gains are largest for the hardest classes.

| Baseline run | Improved run |
|---|---|
| ![](../assets/figures/training_curves_baseline_run.png) | ![](../assets/figures/training_curves.png) |
| ![](../assets/figures/confusion_matrix_baseline_run.png) | ![](../assets/figures/confusion_matrix.png) |
| ![](../assets/figures/roc_curves_baseline_run.png) | ![](../assets/figures/roc_curves.png) |

## 5. Size and speed

| | Value |
|---|---|
| Parameters | 4,378,792 |
| Batch of 32 (T4, `tf.function`) | 2.10 ms per image |
| Single image (T4) | 8.50 ms (about 118 frames per second) |

Fast enough for live webcam use on a GPU; on a CPU, classify every few frames
(`emotionnet webcam --every 3`).
