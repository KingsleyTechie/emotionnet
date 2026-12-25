# Results

All numbers come from 69 training runs made with one protocol by
[`notebooks/controlled_experiments.ipynb`](../notebooks/controlled_experiments.ipynb).
Machine readable copies are in [`results/`](../results). The results of release
1.0.0, which used one seed, another split and a longer schedule, are kept in
[`results/v1/`](../results/v1) and [`assets/figures/v1/`](../assets/figures/v1)
and must not be mixed with these.

Every run used 30 epochs, batch size 64, frozen batch normalisation statistics
and the epoch with the best validation accuracy. Predictions are the mean of an
image and its mirror copy. Values are the mean ± standard deviation over seeds.
Intervals and p values come from a paired bootstrap over the test images, and
the p values are adjusted with the Holm method.

## 1. Data

| Class | FER2013 | RAF-DB | Collected | Removed | Removed (%) | Usable |
|---|---|---|---|---|---|---|
| happiness | 8,989 | 5,957 | 14,946 | 206 | 1.38 | 14,740 |
| sadness | 6,077 | 2,460 | 8,537 | 157 | 1.84 | 8,380 |
| anger | 4,953 | 867 | 5,820 | 228 | 3.92 | 5,592 |
| surprise | 4,002 | 1,619 | 5,621 | 743 | 13.22 | 4,878 |
| neutral | 6,198 | 3,203 | 9,401 | 155 | 1.65 | 9,246 |
| **Total** | 30,219 | 14,106 | 44,325 | 1,489 | 3.36 | 42,836 |

Each class has 4,000 training, 500 validation and 500 test images. Surprise had
3,878 unique training images, so 122 were repeated, in training only. The test
set holds 1,730 FER2013 and 770 RAF-DB images.

![Study design](../assets/figures/study_design.png)

## 2. Learning curves

![Learning curves](../assets/figures/learning_curves.png)

## 3. Ablation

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

Differences use the seeds that both models share.

![Gain over the standard model](../assets/figures/ablation_gain.png)

* The proposed model gains 2.07 points over the standard EfficientNet-B0.
* The gain comes from the training method. With the standard head, the full
  method still gains 2.01 points.
* No single technique explains the gain, and removing any one part costs at most
  0.72 points, which is not significant. Removing both MixUp and CutMix costs
  0.84 points, which is.

## 4. Other networks, same data and method

| Network | Seeds | Accuracy (%) | Macro F1 (%) | AUC | Parameters | Difference from proposed, points (95% interval) | Adjusted p |
|---|---|---|---|---|---|---|---|
| **EfficientNet-B0 (proposed)** | 5 | 78.10 ± 0.12 | 78.15 | 0.945 | 4,378,792 | reference |  |
| MobileNet | 3 | 77.32 ± 1.06 | 77.40 | 0.948 | 3,492,549 | -0.79 (-1.87 to +0.27) | 0.291 |
| MobileNetV2 | 3 | 77.92 ± 0.04 | 77.97 | 0.949 | 2,587,205 | -0.19 (-1.27 to +0.89) | 0.742 |
| ResNet50 | 3 | 79.39 ± 0.36 | 79.42 | 0.949 | 24,113,541 | +1.28 (+0.24 to +2.32) | 0.066 |
| DenseNet121 | 3 | 78.99 ± 0.70 | 79.05 | 0.950 | 7,301,189 | +0.88 (-0.11 to +1.88) | 0.239 |

None of these differences is significant after adjustment. EfficientNet-B0 is
**not** the most accurate network here, and MobileNetV2 matches it with fewer
parameters.

## 5. Classes and errors

| Class | Standard precision | Standard recall | Standard F1 | Proposed precision | Proposed recall | Proposed F1 |
|---|---|---|---|---|---|---|
| happiness | 85.64 | 86.84 | 86.21 | 87.84 | 87.52 | 87.68 |
| sadness | 68.66 | 65.04 | 66.79 | 70.15 | 67.60 | 68.84 |
| anger | 73.89 | 70.88 | 72.31 | 79.54 | 71.32 | 75.20 |
| surprise | 87.33 | 87.16 | 87.23 | 88.89 | 88.60 | 88.73 |
| neutral | 65.09 | 70.20 | 67.54 | 65.86 | 75.44 | 70.32 |

![Confusion matrices](../assets/figures/confusion_matrices.png)

Confusion between sadness and neutral makes up 29.3% of all errors of the
proposed model. Accuracy is 86.18% on RAF-DB images and 74.50% on FER2013 images.

| Probability of the prediction | Share of images (%) | Accuracy (%) |
|---|---|---|
| 0.0 to 0.4 | 4.0 | 38.5 |
| 0.4 to 0.5 | 9.2 | 48.1 |
| 0.5 to 0.6 | 10.4 | 57.8 |
| 0.6 to 0.7 | 10.9 | 68.3 |
| 0.7 to 0.8 | 12.5 | 75.6 |
| 0.8 to 1.0 | 53.0 | 92.9 |

## 6. A dataset never used in training

| Trained on | Tested on | Images | Accuracy (%) | Macro F1 (%) | AUC |
|---|---|---|---|---|---|
| FER2013 | FER2013 (own test images) | 2,297 | 73.95 | 74.61 ± 0.31 | 0.932 |
| FER2013 | RAF-DB (unseen) | 14,087 | 68.61 | 62.20 ± 1.09 | 0.905 |
| RAF-DB | RAF-DB (own test images) | 1,312 | 87.27 | 86.37 ± 1.05 | 0.973 |
| RAF-DB | FER2013 (unseen) | 28,749 | 61.29 | 57.63 ± 0.38 | 0.857 |

## 7. Altered images (three seeds, accuracy in %)

| Group | Change | Level | Proposed | Standard | Full without mixing |
|---|---|---|---|---|---|
| none | Unchanged image | - | 78.11 | 75.84 | 77.33 |
| Lighting | Dark | 1 | 77.89 | 75.75 | 77.28 |
| Lighting | Dark | 2 | 77.31 | 74.12 | 76.25 |
| Lighting | Dark | 3 | 74.17 | 72.12 | 72.28 |
| Lighting | Overexposed | 1 | 77.79 | 74.64 | 76.88 |
| Lighting | Overexposed | 2 | 75.05 | 69.16 | 73.63 |
| Lighting | Overexposed | 3 | 66.13 | 58.05 | 65.03 |
| Lighting | Side shadow | 1 | 77.80 | 75.51 | 77.00 |
| Lighting | Side shadow | 2 | 77.40 | 74.80 | 76.61 |
| Lighting | Side shadow | 3 | 76.52 | 74.13 | 75.61 |
| Pose | In-plane rotation | 1 | 77.89 | 74.01 | 77.21 |
| Pose | In-plane rotation | 2 | 76.17 | 69.89 | 75.53 |
| Pose | In-plane rotation | 3 | 71.69 | 63.28 | 70.93 |
| Pose | Simulated yaw | 1 | 77.27 | 72.95 | 76.20 |
| Pose | Simulated yaw | 2 | 72.09 | 62.96 | 70.49 |
| Pose | Simulated yaw | 3 | 59.99 | 48.19 | 59.08 |
| Occlusion | Eyes covered | - | 59.25 | 53.57 | 57.29 |
| Occlusion | Mouth covered | - | 58.28 | 53.09 | 51.55 |
| Occlusion | Random patch | 1 | 76.40 | 73.13 | 74.61 |
| Occlusion | Random patch | 2 | 72.41 | 66.32 | 68.44 |
| Occlusion | Random patch | 3 | 65.19 | 57.37 | 59.76 |
| Image quality | Low resolution | 1 | 75.39 | 73.71 | 74.77 |
| Image quality | Low resolution | 2 | 69.61 | 68.01 | 68.77 |
| Image quality | Low resolution | 3 | 54.52 | 52.79 | 54.32 |
| Image quality | Gaussian blur | 1 | 76.51 | 73.73 | 75.85 |
| Image quality | Gaussian blur | 2 | 68.09 | 65.84 | 67.81 |
| Image quality | Gaussian blur | 3 | 57.21 | 54.27 | 57.20 |
| Image quality | Sensor noise | 1 | 71.35 | 70.23 | 70.79 |
| Image quality | Sensor noise | 2 | 62.67 | 63.47 | 61.41 |
| Image quality | Sensor noise | 3 | 50.11 | 54.64 | 49.39 |
| Image quality | JPEG compression | 1 | 76.48 | 74.88 | 75.63 |
| Image quality | JPEG compression | 2 | 74.67 | 73.20 | 74.07 |
| Image quality | JPEG compression | 3 | 68.16 | 68.12 | 67.48 |

![Robustness](../assets/figures/robustness.png)

The proposed model is ahead of the standard one in 30 of 32 conditions. It is
behind under medium and strong noise. The changes are synthetic: a warped
frontal face is not a real side view.

## 8. Highly similar images

| Test images kept | Images | Proposed (%) | Standard (%) |
|---|---|---|---|
| all test images | 2,500 | 78.10 | 76.02 |
| closest training or validation image below r = 0.99 | 2,489 | 78.07 | 75.99 |
| closest training or validation image below r = 0.98 | 2,472 | 78.06 | 75.88 |
| closest training or validation image below r = 0.95 | 2,422 | 77.71 | 75.46 |
| closest training or validation image below r = 0.90 | 2,321 | 77.13 | 74.69 |

The gain of the proposed model does not depend on test images that resemble
training images.

## 9. Size and time (median ms for one photograph)

| Device | Decoding | Face detection | Crop and resize | Network, one pass | Network, with mirror | Full pipeline |
|---|---|---|---|---|---|---|
| Tesla T4 GPU | 1.1 | 28.7 | 0.5 | 10.3 | 12.4 | 42.7 |
| Processor, four threads | 1.3 | 30.1 | 0.5 | 41.9 | 71.4 | 103.9 |
| Processor, one thread | 1.2 | 62.3 | 0.4 | 43.5 | 93.8 | 158.5 |

| TensorFlow Lite form | File (MB) | One thread (ms) | Four threads (ms) | Accuracy, one pass (%) |
|---|---|---|---|---|
| float32 | 17.4 | 20.2 | 10.2 | 77.96 |
| int8 weights | 4.9 | 33.3 | 22.4 | 77.36 |

The photographs were test faces placed on a plain 640 x 480 background, and the
detector found 49 of these 100 tight crops, so the table describes time and not
detection accuracy. Processor: Intel Xeon 2.0 GHz. Phones were not tested.

## 10. Released weights

The file on the Hugging Face Hub is the proposed model trained with seed 42.

| Test accuracy (mirror) | Without mirror | Macro F1 | Macro AUC | FER2013 | RAF-DB |
|---|---|---|---|---|---|
| 0.7808 | 0.7800 | 0.7823 | 0.9440 | 0.7445 | 0.8623 |

## 11. Every training run

| Run | Network | Trained on | Seed | Best epoch | Validation | Test | Macro F1 | AUC |
|---|---|---|---|---|---|---|---|---|
| full__s42 | EfficientNetB0 | FER2013 + RAF-DB | 42 | 25 | 0.7784 | 0.7808 | 0.7823 | 0.944 |
| full__s7 | EfficientNetB0 | FER2013 + RAF-DB | 7 | 23 | 0.7804 | 0.7824 | 0.7829 | 0.9452 |
| full__s123 | EfficientNetB0 | FER2013 + RAF-DB | 123 | 27 | 0.7884 | 0.78 | 0.7805 | 0.9445 |
| full__s2024 | EfficientNetB0 | FER2013 + RAF-DB | 2024 | 25 | 0.7864 | 0.7796 | 0.7794 | 0.9448 |
| full__s99 | EfficientNetB0 | FER2013 + RAF-DB | 99 | 25 | 0.7868 | 0.782 | 0.7824 | 0.9446 |
| standard__s42 | EfficientNetB0 | FER2013 + RAF-DB | 42 | 19 | 0.772 | 0.7652 | 0.7656 | 0.9408 |
| standard__s7 | EfficientNetB0 | FER2013 + RAF-DB | 7 | 27 | 0.7732 | 0.7612 | 0.7611 | 0.9395 |
| standard__s123 | EfficientNetB0 | FER2013 + RAF-DB | 123 | 21 | 0.768 | 0.7488 | 0.7488 | 0.9381 |
| standard__s2024 | EfficientNetB0 | FER2013 + RAF-DB | 2024 | 21 | 0.7744 | 0.7688 | 0.7685 | 0.9406 |
| standard__s99 | EfficientNetB0 | FER2013 + RAF-DB | 99 | 21 | 0.7648 | 0.7572 | 0.7568 | 0.9391 |
| no_mix__s42 | EfficientNetB0 | FER2013 + RAF-DB | 42 | 17 | 0.7776 | 0.7728 | 0.7732 | 0.9414 |
| no_mix__s7 | EfficientNetB0 | FER2013 + RAF-DB | 7 | 23 | 0.7828 | 0.7736 | 0.7736 | 0.9395 |
| no_mix__s123 | EfficientNetB0 | FER2013 + RAF-DB | 123 | 20 | 0.7808 | 0.7736 | 0.7754 | 0.9403 |
| no_mix__s2024 | EfficientNetB0 | FER2013 + RAF-DB | 2024 | 28 | 0.7828 | 0.7704 | 0.7712 | 0.9368 |
| no_mix__s99 | EfficientNetB0 | FER2013 + RAF-DB | 99 | 25 | 0.7808 | 0.7724 | 0.773 | 0.9382 |
| full_std_head__s42 | EfficientNetB0 | FER2013 + RAF-DB | 42 | 16 | 0.7772 | 0.7748 | 0.7748 | 0.9455 |
| full_std_head__s7 | EfficientNetB0 | FER2013 + RAF-DB | 7 | 27 | 0.784 | 0.7832 | 0.7839 | 0.9434 |
| full_std_head__s123 | EfficientNetB0 | FER2013 + RAF-DB | 123 | 28 | 0.7848 | 0.7776 | 0.7782 | 0.9438 |
| no_two_stage__s42 | EfficientNetB0 | FER2013 + RAF-DB | 42 | 17 | 0.7848 | 0.7744 | 0.7745 | 0.9474 |
| no_two_stage__s7 | EfficientNetB0 | FER2013 + RAF-DB | 7 | 24 | 0.7852 | 0.7776 | 0.7771 | 0.9457 |
| no_two_stage__s123 | EfficientNetB0 | FER2013 + RAF-DB | 123 | 21 | 0.7836 | 0.7836 | 0.784 | 0.9463 |
| no_ls__s42 | EfficientNetB0 | FER2013 + RAF-DB | 42 | 30 | 0.78 | 0.7788 | 0.7801 | 0.946 |
| no_ls__s7 | EfficientNetB0 | FER2013 + RAF-DB | 7 | 23 | 0.7788 | 0.7804 | 0.7807 | 0.9467 |
| no_ls__s123 | EfficientNetB0 | FER2013 + RAF-DB | 123 | 24 | 0.7872 | 0.7788 | 0.7784 | 0.9469 |
| no_aug__s42 | EfficientNetB0 | FER2013 + RAF-DB | 42 | 20 | 0.7728 | 0.7692 | 0.7704 | 0.9372 |
| no_aug__s7 | EfficientNetB0 | FER2013 + RAF-DB | 7 | 30 | 0.778 | 0.7756 | 0.776 | 0.938 |
| no_aug__s123 | EfficientNetB0 | FER2013 + RAF-DB | 123 | 17 | 0.7748 | 0.7768 | 0.7766 | 0.9413 |
| no_mixup__s42 | EfficientNetB0 | FER2013 + RAF-DB | 42 | 22 | 0.78 | 0.7796 | 0.7805 | 0.9453 |
| no_mixup__s7 | EfficientNetB0 | FER2013 + RAF-DB | 7 | 29 | 0.7824 | 0.7768 | 0.7775 | 0.9457 |
| no_mixup__s123 | EfficientNetB0 | FER2013 + RAF-DB | 123 | 29 | 0.7856 | 0.7844 | 0.7845 | 0.9453 |
| no_cutmix__s42 | EfficientNetB0 | FER2013 + RAF-DB | 42 | 21 | 0.7836 | 0.772 | 0.7724 | 0.9425 |
| no_cutmix__s7 | EfficientNetB0 | FER2013 + RAF-DB | 7 | 23 | 0.7876 | 0.778 | 0.7776 | 0.9422 |
| no_cutmix__s123 | EfficientNetB0 | FER2013 + RAF-DB | 123 | 26 | 0.7836 | 0.7796 | 0.7806 | 0.9416 |
| head_only__s42 | EfficientNetB0 | FER2013 + RAF-DB | 42 | 26 | 0.7644 | 0.7624 | 0.7627 | 0.9378 |
| head_only__s7 | EfficientNetB0 | FER2013 + RAF-DB | 7 | 22 | 0.7668 | 0.7612 | 0.7596 | 0.9355 |
| head_only__s123 | EfficientNetB0 | FER2013 + RAF-DB | 123 | 25 | 0.7704 | 0.7652 | 0.7644 | 0.9384 |
| plus_two_stage__s42 | EfficientNetB0 | FER2013 + RAF-DB | 42 | 29 | 0.7612 | 0.76 | 0.7607 | 0.9387 |
| plus_two_stage__s7 | EfficientNetB0 | FER2013 + RAF-DB | 7 | 30 | 0.7604 | 0.7672 | 0.7674 | 0.94 |
| plus_two_stage__s123 | EfficientNetB0 | FER2013 + RAF-DB | 123 | 30 | 0.7576 | 0.7624 | 0.7623 | 0.9402 |
| plus_ls__s42 | EfficientNetB0 | FER2013 + RAF-DB | 42 | 29 | 0.7716 | 0.7644 | 0.7642 | 0.9295 |
| plus_ls__s7 | EfficientNetB0 | FER2013 + RAF-DB | 7 | 25 | 0.7684 | 0.7684 | 0.7689 | 0.9293 |
| plus_ls__s123 | EfficientNetB0 | FER2013 + RAF-DB | 123 | 11 | 0.7716 | 0.762 | 0.7626 | 0.9348 |
| plus_aug__s42 | EfficientNetB0 | FER2013 + RAF-DB | 42 | 21 | 0.7756 | 0.7648 | 0.7657 | 0.943 |
| plus_aug__s7 | EfficientNetB0 | FER2013 + RAF-DB | 7 | 11 | 0.7708 | 0.7716 | 0.7714 | 0.9449 |
| plus_aug__s123 | EfficientNetB0 | FER2013 + RAF-DB | 123 | 18 | 0.7776 | 0.7728 | 0.7726 | 0.9447 |
| plus_mixup__s42 | EfficientNetB0 | FER2013 + RAF-DB | 42 | 25 | 0.7708 | 0.7696 | 0.7698 | 0.9335 |
| plus_mixup__s7 | EfficientNetB0 | FER2013 + RAF-DB | 7 | 26 | 0.7796 | 0.7664 | 0.7667 | 0.9312 |
| plus_mixup__s123 | EfficientNetB0 | FER2013 + RAF-DB | 123 | 27 | 0.7796 | 0.7692 | 0.7694 | 0.9311 |
| plus_cutmix__s42 | EfficientNetB0 | FER2013 + RAF-DB | 42 | 22 | 0.7748 | 0.7708 | 0.7709 | 0.9412 |
| plus_cutmix__s7 | EfficientNetB0 | FER2013 + RAF-DB | 7 | 29 | 0.7776 | 0.77 | 0.7698 | 0.9404 |
| plus_cutmix__s123 | EfficientNetB0 | FER2013 + RAF-DB | 123 | 24 | 0.7784 | 0.7628 | 0.7621 | 0.9411 |
| MobileNet__s42 | MobileNet | FER2013 + RAF-DB | 42 | 25 | 0.7728 | 0.7616 | 0.7624 | 0.9465 |
| MobileNet__s7 | MobileNet | FER2013 + RAF-DB | 7 | 27 | 0.7696 | 0.7824 | 0.7831 | 0.9483 |
| MobileNet__s123 | MobileNet | FER2013 + RAF-DB | 123 | 29 | 0.776 | 0.7756 | 0.7765 | 0.9478 |
| MobileNetV2__s42 | MobileNetV2 | FER2013 + RAF-DB | 42 | 30 | 0.7688 | 0.7788 | 0.7798 | 0.9492 |
| MobileNetV2__s7 | MobileNetV2 | FER2013 + RAF-DB | 7 | 30 | 0.7704 | 0.7792 | 0.7797 | 0.9485 |
| MobileNetV2__s123 | MobileNetV2 | FER2013 + RAF-DB | 123 | 25 | 0.7756 | 0.7796 | 0.7796 | 0.9483 |
| ResNet50__s42 | ResNet50 | FER2013 + RAF-DB | 42 | 29 | 0.7944 | 0.7972 | 0.7974 | 0.9487 |
| ResNet50__s7 | ResNet50 | FER2013 + RAF-DB | 7 | 26 | 0.7876 | 0.79 | 0.7906 | 0.9495 |
| ResNet50__s123 | ResNet50 | FER2013 + RAF-DB | 123 | 28 | 0.7916 | 0.7944 | 0.7946 | 0.9492 |
| DenseNet121__s42 | DenseNet121 | FER2013 + RAF-DB | 42 | 29 | 0.7848 | 0.7908 | 0.792 | 0.9493 |
| DenseNet121__s7 | DenseNet121 | FER2013 + RAF-DB | 7 | 23 | 0.7908 | 0.7964 | 0.7964 | 0.9525 |
| DenseNet121__s123 | DenseNet121 | FER2013 + RAF-DB | 123 | 26 | 0.7832 | 0.7824 | 0.7832 | 0.9495 |
| fer_only__full__s42 | EfficientNetB0 | FER2013 | 42 | 25 | 0.7357 | 0.7388 | 0.7437 | 0.9328 |
| fer_only__full__s7 | EfficientNetB0 | FER2013 | 7 | 22 | 0.7405 | 0.7375 | 0.745 | 0.9311 |
| fer_only__full__s123 | EfficientNetB0 | FER2013 | 123 | 26 | 0.7331 | 0.7423 | 0.7496 | 0.9321 |
| raf_only__full__s42 | EfficientNetB0 | RAF-DB | 42 | 15 | 0.8765 | 0.8643 | 0.8534 | 0.9741 |
| raf_only__full__s7 | EfficientNetB0 | RAF-DB | 7 | 24 | 0.875 | 0.8811 | 0.8743 | 0.972 |
| raf_only__full__s123 | EfficientNetB0 | RAF-DB | 123 | 28 | 0.8773 | 0.8727 | 0.8634 | 0.9718 |
