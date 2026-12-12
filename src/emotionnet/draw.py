"""Draw predictions on an image."""

from __future__ import annotations

from PIL import Image, ImageDraw, ImageFont

from .model import EmotionPrediction
from .preprocess import ImageInput, load_image

__all__ = ["annotate"]


def annotate(image: ImageInput, predictions: list[EmotionPrediction]) -> Image.Image:
    """Return a copy of ``image`` with a box and label for every detected face."""
    img = load_image(image).copy()
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.load_default(size=max(14, img.width // 40))
    except TypeError:  # Pillow < 10.1
        font = ImageFont.load_default()
    for p in predictions:
        if p.box is None:
            text = f"{p.label} {p.confidence:.0%} (whole image)"
            draw.rectangle([0, 0, draw.textlength(text, font=font) + 10, font.size + 10]
                           if hasattr(font, "size") else [0, 0, 220, 24], fill="black")
            draw.text((5, 5), text, fill="white", font=font)
            continue
        x, y, w, h = p.box
        line = max(2, img.width // 300)
        draw.rectangle([x, y, x + w, y + h], outline="white", width=line + 2)
        draw.rectangle([x, y, x + w, y + h], outline="black", width=line)
        text = f"{p.label} {p.confidence:.0%}"
        th = getattr(font, "size", 12) + 8
        top = y - th if y - th >= 0 else y + h
        draw.rectangle([x, top, x + draw.textlength(text, font=font) + 8, top + th], fill="black")
        draw.text((x + 4, top + 3), text, fill="white", font=font)
    return img
