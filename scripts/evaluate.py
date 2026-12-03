"""
Score a saved checkpoint on a split.

    python3 evaluate.py                 # val split, checkpoints/last.pt
    python3 evaluate.py test            # test split

Reports mAP@0.5, mAP@[0.5:0.95], per-class AP, the small/medium/large
breakdown, and click accuracy. Saves the raw predictions so every number can
be recomputed later without touching the GPU.
"""

import json
import sys
import time
from pathlib import Path

import torch
import torchvision
from PIL import Image
from torchmetrics.detection import MeanAveragePrecision
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.transforms import functional as TF

CLASSES = ["button", "input", "link", "image"]
NUM_CLASSES = len(CLASSES) + 1
LABEL_TO_NAME = {i + 1: n for i, n in enumerate(CLASSES)}

SCORE_THRESH = 0.5      # for click accuracy and the qualitative overlays


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_model(checkpoint, device):
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn_v2(
        weights=None, box_score_thresh=0.05, box_detections_per_img=300)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, NUM_CLASSES)

    state = torch.load(checkpoint, map_location=device)
    model.load_state_dict(state["model"])
    print(f"loaded {checkpoint} (trained {state['epoch']} epochs)")
    return model.to(device).eval()


@torch.no_grad()
def predict(model, coco, images_dir, device):
    """Run the model over every image in the split."""
    by_image = {}
    for ann in coco["annotations"]:
        by_image.setdefault(ann["image_id"], []).append(ann)

    preds, targets, times = [], [], []

    for i, meta in enumerate(coco["images"], 1):
        img = Image.open(Path(images_dir) / meta["file_name"]).convert("RGB")
        tensor = TF.to_tensor(img).to(device)

        t0 = time.time()
        out = model([tensor])[0]
        times.append(time.time() - t0)

        preds.append({k: v.cpu() for k, v in out.items()})

        boxes, labels = [], []
        for ann in by_image.get(meta["id"], []):
            x, y, w, h = ann["bbox"]
            boxes.append([x, y, x + w, y + h])
            labels.append(ann["category_id"])

        targets.append({
            "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            "labels": torch.tensor(labels, dtype=torch.int64),
        })

        if i % 20 == 0:
            print(f"  {i}/{len(coco['images'])} images")

    return preds, targets, times


def click_accuracy(preds, targets, score_thresh=SCORE_THRESH):
    """Does the predicted box centre fall inside a true box of the same class?

    This is the metric that decides whether a click would actually land. A
    loose box can still be clickable, and a box with acceptable IoU can still
    have its centre on the wrong element.
    """
    hits = total = 0
    per_class_hits = {n: 0 for n in CLASSES}
    per_class_total = {n: 0 for n in CLASSES}

    for pred, target in zip(preds, targets):
        keep = pred["scores"] > score_thresh
        for box, label in zip(pred["boxes"][keep], pred["labels"][keep]):
            cx = (box[0] + box[2]) / 2
            cy = (box[1] + box[3]) / 2

            same_class = target["labels"] == label
            inside = (
                (target["boxes"][:, 0] <= cx) & (cx <= target["boxes"][:, 2]) &
                (target["boxes"][:, 1] <= cy) & (cy <= target["boxes"][:, 3]) &
                same_class
            )

            name = LABEL_TO_NAME[int(label)]
            hit = bool(inside.any())
            hits += hit
            total += 1
            per_class_hits[name] += hit
            per_class_total[name] += 1

    overall = hits / max(total, 1)
    per_class = {n: per_class_hits[n] / max(per_class_total[n], 1) for n in CLASSES}
    return overall, per_class, total


def main(split="val", checkpoint="checkpoints/last.pt",
         coco_dir="data/coco", images_dir="data/raw/images"):
    device = pick_device()
    print("device:", device)

    coco = json.loads(Path(coco_dir, f"{split}.json").read_text())
    print(f"{split}: {len(coco['images'])} images, "
          f"{len(coco['annotations'])} boxes\n")

    model = load_model(checkpoint, device)
    preds, targets, times = predict(model, coco, images_dir, device)

    out_dir = Path("results")
    out_dir.mkdir(exist_ok=True)
    torch.save({"preds": preds, "targets": targets},
               out_dir / f"{split}_predictions.pt")

    print("\ncomputing mAP...")
    metric = MeanAveragePrecision(
        iou_type="bbox",
        class_metrics=True,
        backend="faster_coco_eval",
        max_detection_thresholds=[1, 10, 300],   # pages hold far more than COCO's 100
    )
    metric.update(preds, targets)
    m = metric.compute()

    results = {
        "split": split,
        "images": len(coco["images"]),
        "mAP@0.5": float(m["map_50"]),
        "mAP@[0.5:0.95]": float(m["map"]),
        "mAP small": float(m["map_small"]),
        "mAP medium": float(m["map_medium"]),
        "mAP large": float(m["map_large"]),
        "seconds_per_image": sum(times) / len(times),
    }

    # torchmetrics returns per-class AP in the order of the class ids it saw.
    per_class = {}
    if "classes" in m:
        for cid, ap in zip(m["classes"].tolist(), m["map_per_class"].tolist()):
            per_class[LABEL_TO_NAME.get(int(cid), str(cid))] = float(ap)
    results["AP@[0.5:0.95] per class"] = per_class

    acc, acc_per_class, n_pred = click_accuracy(preds, targets)
    results["click_accuracy"] = acc
    results["click_accuracy per class"] = acc_per_class
    results["predictions above threshold"] = n_pred

    print(f"\n{'=' * 46}")
    print(f"{split.upper()}")
    print(f"{'=' * 46}")
    print(f"mAP@0.5            {results['mAP@0.5']:.4f}")
    print(f"mAP@[0.5:0.95]     {results['mAP@[0.5:0.95]']:.4f}")
    print(f"mAP small          {results['mAP small']:.4f}")
    print(f"mAP medium         {results['mAP medium']:.4f}")
    print(f"mAP large          {results['mAP large']:.4f}")
    print(f"seconds per image  {results['seconds_per_image']:.3f}")

    print(f"\nAP@[0.5:0.95] per class")
    for name, ap in per_class.items():
        print(f"  {name:<8} {ap:.4f}")

    print(f"\nclick accuracy (score > {SCORE_THRESH})")
    print(f"  overall  {acc:.4f}   ({n_pred} predictions)")
    for name, a in acc_per_class.items():
        print(f"  {name:<8} {a:.4f}")

    Path(out_dir, f"{split}_metrics.json").write_text(json.dumps(results, indent=2))
    print(f"\nwritten to results/{split}_metrics.json")
    return results


if __name__ == "__main__":
    split = sys.argv[1] if len(sys.argv) > 1 else "val"
    images = "data/handlabel/images" if split == "handlabel" else "data/raw/images"
    main(split, images_dir=images)