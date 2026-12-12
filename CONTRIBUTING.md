# Contributing

Thank you for helping improve EmotionNet.

## Development setup

```bash
git clone https://github.com/KingsleyTechie/emotionnet.git
cd emotionnet
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev,demo]"
pytest
ruff check .
```

The tests replace the network with a small stand-in function, so they run in
seconds and do not need the trained model.

## Good first contributions

- A better face detector option (for example OpenCV's DNN detector) behind a flag.
- ONNX or TensorFlow Lite export for mobile and browser use.
- More tests, especially for unusual image formats.
- Documentation and translations.

## Pull requests

1. Create a branch from `main`.
2. Keep each pull request to one topic.
3. Make sure `ruff check .` and `pytest` pass.
4. Never commit model weights, datasets or photos of people.

## Changing the model

If you retrain, use the split produced by `training/prepare_data.py` (seed 42),
report accuracy with and without TTA, macro F1 and per class F1, and include the
command, hardware and training time.
