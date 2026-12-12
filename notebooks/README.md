# Notebook

[`efficientnet_b0_facial_emotion_recognition.ipynb`](efficientnet_b0_facial_emotion_recognition.ipynb)
is the complete Kaggle notebook with its outputs: data inspection, MD5
de-duplication, balanced split, the baseline run, the improved run (MixUp,
CutMix, longer schedule), evaluation, per source accuracy and speed tests.
The final results are the ones saved as `results_B0.json` near the end
(test accuracy 0.7868, macro F1 0.7883).

The cells after that set up EfficientNet-B1 and B2 comparisons. The B1 run was
stopped early and is **not** a result of this project.

The sample training batch picture was removed from the published copy because
the dataset images are not redistributed here.

## Running on Kaggle

1. New notebook, File, Import notebook, choose the `.ipynb` file.
2. Add the dataset `petersundayjaja/facial-emotion-recognition2` (or your own
   copy of FER-2013 and RAF-DB with the same folder names).
3. Settings: Accelerator GPU T4 x2, Internet on.
4. Run all. The model is saved to `/kaggle/working/efficientnetb0_emotion_best.keras`.
5. Upload it to the Hugging Face Hub with `scripts/push_to_hub.py`.
