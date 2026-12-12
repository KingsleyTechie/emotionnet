"""EmotionNet: facial emotion recognition with a fine-tuned EfficientNet-B0."""

from .face import FaceDetector
from .model import CLASSES, DEFAULT_MODEL_ID, EmotionNet, EmotionPrediction
from .preprocess import load_image, to_model_input

__version__ = "1.0.0"
__all__ = ["CLASSES", "DEFAULT_MODEL_ID", "EmotionNet", "EmotionPrediction", "FaceDetector",
           "load_image", "to_model_input", "__version__"]
