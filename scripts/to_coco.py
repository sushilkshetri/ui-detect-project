"""
Convert the raw annotations to COCO format and split by domain.

Three things worth knowing:

  COCO boxes are [x, y, width, height], not [x1, y1, x2, y2]. The conversion
  happens here, once, so nothing downstream has to remember it.

  The split is BY DOMAIN, not by image. Two pages from one site share a design
  system, so splitting by image would put near-identical pages in train and
  test and inflate the score.

  checkbox and dropdown are merged into input. The crawl found only 38
  checkboxes and 63 dropdowns across 196 domains, concentrated in too few
  domains to appear in all three splits. AP on four boxes means nothing.
"""

import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import urlparse

SEED = 5330
CLASSES = ["button", "input", "link", "image"]
CATEGORIES = [{"id": i + 1, "name": name} for i, name in enumerate(CLASSES)]
CLASS_TO_ID = {name: i + 1 for i, name in enumerate(CLASSES)}

# Old six-class labels folded into the four we keep.
MERGE = {"checkbox": "input", "dropdown": "input"}


def group_by_domain(raw_dir="data/raw"):
    """Map each domain to the annotation files that came from it."""
    by_domain = defaultdict(list)
    for f in sorted(Path(raw_dir, "annotations").glob("*.json")):
        ann = json.loads(f.read_text())
        by_domain[urlparse(ann["url"]).netloc].append(f)
    return by_domain


def split_domains(by_domain, ratios=(0.70, 0.15, 0.15)):
    """Shuffle domains with a fixed seed, then cut them into three groups."""
    domains = sorted(by_domain)
    random.Random(SEED).shuffle(domains)

    n = len(domains)
    a = int(n * ratios[0])
    b = int(n * (ratios[0] + ratios[1]))
    return {"train": domains[:a], "val": domains[a:b], "test": domains[b:]}


def to_coco(files, out_path):
    """Write one COCO json for the given annotation files."""
    images, annotations = [], []
    ann_id = 0
    counts = Counter()
    dropped = 0

    for image_id, f in enumerate(files):
        ann = json.loads(f.read_text())
        images.append({
            "id": image_id,
            "file_name": ann["image"],
            "width": ann["width"],
            "height": ann["height"],
        })

        for el in ann["elements"]:
            cls = MERGE.get(el["class"], el["class"])
            if cls not in CLASS_TO_ID:
                dropped += 1
                continue

            x1, y1, x2, y2 = el["box"]
            w, h = x2 - x1, y2 - y1

            # torchvision rejects degenerate boxes, so drop them here.
            if w < 2 or h < 2:
                dropped += 1
                continue

            annotations.append({
                "id": ann_id,
                "image_id": image_id,
                "category_id": CLASS_TO_ID[cls],
                "bbox": [x1, y1, w, h],      # COCO wants x, y, width, height
                "area": w * h,
                "iscrowd": 0,
            })
            counts[cls] += 1
            ann_id += 1

    Path(out_path).write_text(json.dumps({
        "images": images,
        "annotations": annotations,
        "categories": CATEGORIES,
    }))

    return len(images), len(annotations), counts, dropped


def main(raw_dir="data/raw", out_dir="data/coco"):
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    by_domain = group_by_domain(raw_dir)
    print(f"{len(by_domain)} domains, "
          f"{sum(len(v) for v in by_domain.values())} images\n")

    splits = split_domains(by_domain)
    summary = {}

    for split, domains in splits.items():
        files = [f for d in domains for f in by_domain[d]]
        n_img, n_ann, counts, dropped = to_coco(files, Path(out_dir, f"{split}.json"))

        summary[split] = {"domains": len(domains), "images": n_img,
                          "boxes": n_ann, "per_class": dict(counts)}

        print(f"{split:<6} {len(domains):4d} domains  {n_img:4d} images  "
              f"{n_ann:6d} boxes  ({dropped} dropped)")
        for cls in CLASSES:
            print(f"         {cls:<10} {counts.get(cls, 0):6d}")
        print()

    Path(out_dir, "summary.json").write_text(json.dumps(summary, indent=2))

    # Warn about classes too thin to measure AP on.
    thin = False
    for split in ("train", "val", "test"):
        for cls in CLASSES:
            n = summary[split]["per_class"].get(cls, 0)
            if n < 20:
                print(f"WARNING: only {n} {cls} boxes in {split}")
                thin = True
    if not thin:
        print("every class has at least 20 boxes in every split")

    print(f"\nwritten to {out_dir}/")


if __name__ == "__main__":
    main()