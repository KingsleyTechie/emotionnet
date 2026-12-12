"""Command line interface: ``emotionnet predict``, ``webcam``, ``serve``, ``info``."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def _load(args: argparse.Namespace):
    from .model import EmotionNet
    return EmotionNet.from_pretrained(args.model)


def _expand(paths: list[str]) -> list[Path]:
    files: list[Path] = []
    for p in map(Path, paths):
        if p.is_dir():
            files += sorted(f for f in p.rglob("*") if f.suffix.lower() in IMAGE_EXTS)
        else:
            files.append(p)
    return files


def cmd_predict(args: argparse.Namespace) -> int:
    files = _expand(args.images)
    missing = [str(f) for f in files if not f.is_file()]
    if missing or not files:
        print(f"error: not found: {', '.join(missing) or 'no images'}", file=sys.stderr)
        return 2
    net = _load(args)
    rows = []
    for f in files:
        preds = net.predict_faces(f, tta=not args.no_tta, detect_face=not args.no_face,
                                  max_faces=10 if args.all_faces else 1)
        for i, p in enumerate(preds):
            rows.append({"file": str(f), "face": i, **p.to_dict()})
        if args.annotate:
            from .draw import annotate

            out_dir = Path(args.annotate)
            out_dir.mkdir(parents=True, exist_ok=True)
            annotate(f, preds).save(out_dir / f"{f.stem}_annotated.png")
        if not args.json and not args.csv:
            for i, p in enumerate(preds):
                where = f"face {i + 1} at {p.box}" if p.face_detected else "whole image (no face found)"
                print(f"{f.name}: {p.label} ({p.confidence:.1%})  [{where}]")
                if args.verbose:
                    for lbl, v in sorted(p.probabilities.items(), key=lambda kv: -kv[1]):
                        print(f"    {lbl:<10} {v:.3f}  {'#' * int(v * 40)}")
    if args.json:
        print(json.dumps(rows, indent=2))
    if args.csv:
        labels = list(net.labels)
        with open(args.csv, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["file", "face", "label", "confidence", "face_detected", "box"]
                       + [f"p_{lbl}" for lbl in labels])
            for r in rows:
                w.writerow([r["file"], r["face"], r["label"], r["confidence"], r["face_detected"],
                            " ".join(map(str, r["box"])) if r["box"] else ""] +
                           [r["probabilities"][lbl] for lbl in labels])
        print(f"{len(rows)} predictions written to {args.csv}")
    return 0


def cmd_webcam(args: argparse.Namespace) -> int:
    import cv2

    net = _load(args)
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"error: cannot open camera {args.camera}", file=sys.stderr)
        return 2
    print("press q to quit")
    frame_no, preds = 0, []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            if frame_no % args.every == 0:  # classify every Nth frame, reuse in between
                preds = [p for p in net.predict_faces(rgb, tta=False) if p.face_detected]
            for p in preds:
                x, y, w, h = p.box
                cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 255, 255), 2)
                cv2.putText(frame, f"{p.label} {p.confidence:.0%}", (x, max(20, y - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.imshow("EmotionNet (q to quit)", frame)
            frame_no += 1
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn
    uvicorn.run("emotionnet.api:app", host=args.host, port=args.port)
    return 0


def cmd_info(args: argparse.Namespace) -> int:
    print(json.dumps(_load(args).info(), indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="emotionnet", description="Facial emotion recognition with EfficientNet-B0.")
    parser.add_argument("--model", help=".keras file, folder or Hub id (default: EMOTIONNET_MODEL or the Hub model)")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("predict", help="classify image files or folders")
    p.add_argument("images", nargs="+", help="image files and/or folders")
    p.add_argument("--all-faces", action="store_true", help="report every face, not only the largest")
    p.add_argument("--no-face", action="store_true", help="skip face detection (images are already face crops)")
    p.add_argument("--no-tta", action="store_true", help="disable mirror test time augmentation")
    p.add_argument("--annotate", metavar="DIR", help="save images with boxes and labels to DIR")
    p.add_argument("--json", action="store_true", help="print JSON")
    p.add_argument("--csv", metavar="FILE", help="write results to a CSV file")
    p.add_argument("-v", "--verbose", action="store_true", help="show all class probabilities")
    p.set_defaults(func=cmd_predict)

    w = sub.add_parser("webcam", help="live recognition from a webcam (needs opencv-python with GUI)")
    w.add_argument("--camera", type=int, default=0)
    w.add_argument("--every", type=int, default=3, help="classify every Nth frame (default 3)")
    w.set_defaults(func=cmd_webcam)

    s = sub.add_parser("serve", help="start the REST API")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.set_defaults(func=cmd_serve)

    i = sub.add_parser("info", help="show model details")
    i.set_defaults(func=cmd_info)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
