"""Classify every image in a folder: python examples/quickstart.py path/to/photos"""

import sys
from pathlib import Path

from emotionnet import EmotionNet
from emotionnet.draw import annotate

folder = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
out = folder / "annotated"
out.mkdir(exist_ok=True)

net = EmotionNet.from_pretrained()
for path in sorted(folder.glob("*")):
    if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
        continue
    faces = net.predict_faces(path)
    summary = ", ".join(f"{f.label} {f.confidence:.0%}" for f in faces)
    print(f"{path.name}: {summary}")
    annotate(path, faces).save(out / f"{path.stem}.png")
print(f"annotated images saved in {out}")
