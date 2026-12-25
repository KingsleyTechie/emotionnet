# Notebooks

| File | What it is |
|---|---|
| [`controlled_experiments.ipynb`](controlled_experiments.ipynb) | Release 2.0.0. Data cleaning, split, similar image search, 69 training runs, robustness, timing, tables and figures. Its results are in [`results/`](../results). |
| [`v1_efficientnet_b0_facial_emotion_recognition.ipynb`](v1_efficientnet_b0_facial_emotion_recognition.ipynb) | Release 1.0.0, with its outputs: one baseline run and one improved run (test accuracy 0.7868). Its results are in [`results/v1/`](../results/v1). |

The cells at the end of the version 1 notebook set up EfficientNet-B1 and B2
comparisons. Those runs are **not** results of this project. Its sample training
batch picture was removed because the dataset images are not redistributed here.

## Running the controlled experiments on Kaggle

1. New notebook, File, Import notebook, choose `controlled_experiments.ipynb`.
2. Add a dataset with FER2013 and RAF-DB in the layout of [docs/dataset.md](../docs/dataset.md).
3. Accelerator GPU T4 x2, Internet on.
4. Save Version, Save & Run All. The run stops by itself before the time limit.
5. To continue, start a new copy with the previous notebook's output added as an
   input. Three sessions were needed for all 69 runs.
6. `emotionnet_results.zip` holds the tables and figures, and
   `emotionnet_runs/full__s42.keras` is the released model.
