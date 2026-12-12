"""Upload the trained Keras model to the Hugging Face Hub.

The code downloads the model from the Hub on first use, so the repository
stays small. Usage (after ``huggingface-cli login`` or with HF_TOKEN set):

    python scripts/push_to_hub.py --model path/to/efficientnetb0_emotion_best.keras --repo-id YOUR_NAME/emotionnet-b0

The script uploads the model under the file name the package expects
(efficientnetb0_emotion_best.keras), class_names.json (written if missing) and
a model card built from docs/model_card.md. Use --dry-run to only prepare the
upload folder.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_FILENAME = "efficientnetb0_emotion_best.keras"
CLASSES = ["happiness", "sadness", "anger", "surprise", "neutral"]

CARD_HEADER = """---
license: mit
library_name: keras
pipeline_tag: image-classification
tags:
  - facial-expression-recognition
  - emotion-recognition
  - efficientnet
  - fer2013
  - raf-db
  - tensorflow
metrics:
  - accuracy
  - f1
---

"""


def prepare(model: Path, out_dir: Path, class_names: Path | None = None) -> Path:
    if not model.is_file() or model.suffix != ".keras":
        raise FileNotFoundError(f"{model} is not a .keras file")
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(model, out_dir / MODEL_FILENAME)
    src_labels = class_names or model.with_name("class_names.json")
    labels = json.loads(src_labels.read_text(encoding="utf-8")) if src_labels.is_file() else CLASSES
    (out_dir / "class_names.json").write_text(json.dumps(labels), encoding="utf-8")
    card = ROOT / "docs" / "model_card.md"
    if card.is_file():
        (out_dir / "README.md").write_text(CARD_HEADER + card.read_text(encoding="utf-8"), encoding="utf-8")
    return out_dir


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--class-names", type=Path)
    ap.add_argument("--repo-id", default="Laskenta/emotionnet-b0")
    ap.add_argument("--work-dir", type=Path, default=Path("hub_upload"))
    ap.add_argument("--private", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    folder = prepare(args.model, args.work_dir, args.class_names)
    size_mb = (folder / MODEL_FILENAME).stat().st_size / 1024**2
    print(f"prepared {folder} ({size_mb:.1f} MB model)")
    if args.dry_run:
        return 0

    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(args.repo_id, repo_type="model", private=args.private, exist_ok=True)
    api.upload_folder(folder_path=str(folder), repo_id=args.repo_id, repo_type="model",
                      commit_message="Upload EmotionNet EfficientNet-B0 model")
    print(f"done: https://huggingface.co/{args.repo_id}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
