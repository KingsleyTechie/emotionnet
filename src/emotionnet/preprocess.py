"""Image preparation, identical to the training notebook.

Training images were converted to 8 bit grayscale, resized to 224 x 224 with
bilinear interpolation, copied into three channels and fed as float32 values in
the range 0 to 255 (EfficientNet normalises internally). Converting colour
photos to grayscale stops the model from using colour to tell the two source
datasets apart, so inference must do the same.
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

__all__ = ["IMG_SIZE", "ImageInput", "load_image", "to_model_input", "batch_inputs"]

IMG_SIZE = 224

ImageInput = str | Path | bytes | bytearray | Image.Image | np.ndarray


def load_image(source: ImageInput) -> Image.Image:
    """Open a path, raw bytes, a PIL image or a numpy array (RGB or grayscale) as an RGB PIL image."""
    if isinstance(source, Image.Image):
        img = source
    elif isinstance(source, (bytes, bytearray)):
        img = Image.open(io.BytesIO(source))
    elif isinstance(source, (str, Path)):
        img = Image.open(source)
    elif isinstance(source, np.ndarray):
        arr = source
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        if arr.ndim == 3 and arr.shape[2] == 1:
            arr = arr[:, :, 0]
        if arr.ndim == 3 and arr.shape[2] == 4:
            arr = arr[:, :, :3]
        img = Image.fromarray(arr)
    else:
        raise TypeError(f"unsupported image type: {type(source).__name__}")
    img = ImageOps.exif_transpose(img)  # respect phone camera orientation
    img.load()
    return img.convert("RGB")


def to_model_input(image: ImageInput, size: int = IMG_SIZE) -> np.ndarray:
    """Return a ``(size, size, 3)`` float32 array in [0, 255], grayscale replicated to 3 channels."""
    gray = load_image(image).convert("L").resize((size, size), Image.BILINEAR)
    arr = np.asarray(gray, dtype=np.float32)
    return np.repeat(arr[:, :, None], 3, axis=2)


def batch_inputs(images: list[ImageInput], size: int = IMG_SIZE) -> np.ndarray:
    """Stack several images into a ``(n, size, size, 3)`` batch."""
    return np.stack([to_model_input(im, size) for im in images]) if images else np.zeros((0, size, size, 3),
                                                                                         dtype=np.float32)
