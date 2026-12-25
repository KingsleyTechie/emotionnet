# Deployment

## 1. Where the weights live

The trained model is kept on the Hugging Face Hub at
<https://huggingface.co/Laskenta/emotionnet-b0>, not in git. GitHub warns about
files over 50 MB and refuses files over 100 MB, and binary model files bloat a
repository's history forever. `EmotionNet.from_pretrained()` downloads the
model once and caches it (`%USERPROFILE%\.cache\huggingface` on Windows,
`~/.cache/huggingface` elsewhere).

Use another copy with `EMOTIONNET_MODEL` or `--model` (a `.keras` file, a folder
or a Hub id):

```bat
set EMOTIONNET_MODEL=C:\models\efficientnetb0_emotion_best.keras
emotionnet predict photo.jpg
```

## 2. Publishing your own copy of the weights

1. Download `emotionnet_runs/full__s42.keras` from the output of the Kaggle
   notebook. The script gives it the right name and adds `class_names.json`.
2. Create a write token at <https://huggingface.co/settings/tokens>.
3. Run:

```bat
pip install huggingface_hub
huggingface-cli login
python scripts\push_to_hub.py --model C:\path\to\full__s42.keras --repo-id YOUR_NAME/emotionnet-b0
```

## 3. Docker

```bash
docker build -t emotionnet .
docker run -p 8000:8000 emotionnet
# or
docker compose up
```

Bake the model into the image so it runs without network access:

```bash
docker build --build-arg PRELOAD_MODEL=1 -t emotionnet:offline .
```

## 4. Hugging Face Spaces (free demo)

1. Create a Space with the **Gradio** SDK.
2. Upload `app/gradio_app.py` as `app.py` and a `requirements.txt`:

```
emotionnet @ git+https://github.com/KingsleyTechie/emotionnet
tensorflow-cpu>=2.16
gradio>=4.44
```

## 5. Webcam

`emotionnet webcam` needs a desktop OpenCV build with window support:

```bat
pip uninstall -y opencv-python-headless
pip install opencv-python
emotionnet webcam --camera 0 --every 3
```

## 6. CPU notes

The model was trained with mixed precision on GPUs; it loads and runs on a CPU
with the standard `tensorflow` (or `tensorflow-cpu`) package. For a webcam on a
CPU, classify every few frames (`--every 3` or higher) and turn off mirror TTA
(the webcam command already does).
