"""
Classical baseline: Canny edges, dilation, contours, then filter for
rectangle-ish shapes.

UI elements are mostly axis-aligned rectangles with visible borders, so this
is a fair attempt at the problem, not a straw man. What it cannot do is name
the thing it found - it produces boxes with no class. So it is scored on
localization recall only: of the real elements, how many did it find a box for.

That number is what makes the detector's mAP mean something.
"""

import json
from pathlib import Path

import cv2
import numpy as np


def detect(image_path, low=50, high=150, dilate_k=3,
           min_area=200, max_area_frac=0.4,
           min_side=8, max_aspect=25.0):
    """Return candidate boxes as [x1, y1, x2, y2]."""
    img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return []
    page_area = img.shape[0] * img.shape[1]

    edges = cv2.Canny(img, low, high)

    # Dilate so a dashed or anti-aliased border closes into one contour.
    kernel = np.ones((dilate_k, dilate_k), np.uint8)
    closed = cv2.dilate(edges, kernel, iterations=1)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)

    boxes = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        area = w * h

        if area < min_area:                      # specks
            continue
        if area > page_area * max_area_frac:     # the whole page
            continue
        if w < min_side or h < min_side:         # hairlines
            continue
        aspect = max(w / h, h / w)
        if aspect > max_aspect:                  # rules and separators
            continue

        boxes.append([x, y, x + w, y + h])

    return boxes


def iou(a, b):
    """Intersection over union for two [x1, y1, x2, y2] boxes."""
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
    x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if inter == 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter)


def evaluate(coco_path, images_dir, thresholds=(0.5, 0.3), **detect_kwargs):
    """Localization recall: what fraction of true boxes got a matching
    prediction. Also reports boxes proposed per image, since a method that
    proposes thousands will hit things by accident."""
    coco = json.loads(Path(coco_path).read_text())

    by_image = {}
    for ann in coco["annotations"]:
        by_image.setdefault(ann["image_id"], []).append(ann)

    cats = {c["id"]: c["name"] for c in coco["categories"]}

    hits = {t: 0 for t in thresholds}
    per_class_hits = {t: {n: 0 for n in cats.values()} for t in thresholds}
    per_class_total = {n: 0 for n in cats.values()}
    total_true = 0
    total_pred = 0

    for image in coco["images"]:
        preds = detect(Path(images_dir) / image["file_name"], **detect_kwargs)
        total_pred += len(preds)

        for ann in by_image.get(image["id"], []):
            x, y, w, h = ann["bbox"]
            truth = [x, y, x + w, y + h]
            name = cats[ann["category_id"]]

            total_true += 1
            per_class_total[name] += 1

            best = max((iou(truth, p) for p in preds), default=0.0)
            for t in thresholds:
                if best >= t:
                    hits[t] += 1
                    per_class_hits[t][name] += 1

    print(f"{len(coco['images'])} images, {total_true} true boxes, "
          f"{total_pred} proposed ({total_pred / max(len(coco['images']),1):.0f} per image)\n")

    results = {}
    for t in thresholds:
        recall = hits[t] / max(total_true, 1)
        results[f"recall@{t}"] = recall
        print(f"localization recall @ IoU {t}: {recall:.4f}  "
              f"({hits[t]}/{total_true})")
        for name in sorted(per_class_total):
            n = per_class_total[name]
            r = per_class_hits[t][name] / max(n, 1)
            print(f"    {name:<8} {r:.4f}  ({per_class_hits[t][name]}/{n})")
        print()

    results["boxes_per_image"] = total_pred / max(len(coco["images"]), 1)
    return results


def save_overlay(image_path, out_path, **detect_kwargs):
    """Draw the proposals so you can see what the baseline is picking up."""
    boxes = detect(image_path, **detect_kwargs)
    img = cv2.imread(str(image_path))
    for x1, y1, x2, y2 in boxes:
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 165, 255), 2)
    cv2.imwrite(str(out_path), img)
    return len(boxes)


if __name__ == "__main__":
    print("=== validation split ===")
    results = evaluate("data/coco/val.json", "data/raw/images")
    Path("data/baseline_val.json").write_text(json.dumps(results, indent=2))

    # A few overlays so the failure modes are visible.
    out = Path("data/baseline_overlays")
    out.mkdir(exist_ok=True)
    coco = json.loads(Path("data/coco/val.json").read_text())
    for image in coco["images"][:10]:
        n = save_overlay(Path("data/raw/images") / image["file_name"],
                         out / image["file_name"])
        print(f"{image['file_name']}  {n} proposals")
    print(f"\noverlays in {out}/")
