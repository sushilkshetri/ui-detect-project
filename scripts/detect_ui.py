"""
Run the detector on an image or a folder and save annotated copies.

    python3 scripts/detect_ui.py shot.png
    python3 scripts/detect_ui.py screenshots/ --out annotated/ --threshold 0.6
    python3 scripts/detect_ui.py shot.png --ocr
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from uidetect import UIDetector, annotate_text
from uidetect.draw import draw

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path", help="image file or folder of images")
    ap.add_argument("--checkpoint", default="checkpoints/best.pt")
    ap.add_argument("--out", default="detections")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--ocr", action="store_true", help="read text inside each box")
    args = ap.parse_args()

    src = Path(args.path)
    images = ([src] if src.is_file()
              else sorted(f for f in src.iterdir()
                          if f.suffix.lower() in IMAGE_SUFFIXES))
    if not images:
        raise SystemExit(f"no images found at {src}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    detector = UIDetector(args.checkpoint, score_threshold=args.threshold)
    print(f"loaded {args.checkpoint} on {detector.device}")

    summary = {}
    for image_path in images:
        elements = detector.detect(image_path)
        if args.ocr:
            annotate_text(image_path, elements)

        draw(image_path, elements, show_text=args.ocr).save(out / image_path.name)

        counts = {}
        for e in elements:
            counts[e.kind] = counts.get(e.kind, 0) + 1

        summary[image_path.name] = {
            "total": len(elements),
            "per_kind": counts,
            "elements": [{"kind": e.kind, "box": list(e.box),
                          "score": round(e.score, 3), "text": e.text}
                         for e in elements],
        }
        print(f"{image_path.name:<30} {len(elements):3d}  "
              + " ".join(f"{k}:{v}" for k, v in sorted(counts.items())))

    (out / "detections.json").write_text(json.dumps(summary, indent=2))
    print(f"\nannotated images and detections.json in {out}/")


if __name__ == "__main__":
    main()
