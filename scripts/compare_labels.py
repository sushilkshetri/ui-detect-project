"""
Compare the crawler's DOM labels against the hand-drawn labels on the SAME
pages. No model involved, so whatever disagreement shows up here is purely
about the labels.

    python3 compare_labels.py

This matters because the hand-labelled evaluation mixes two effects: the model
being wrong, and the two label sets simply not agreeing on what counts as an
element. Measuring the second one separately tells you how much of the drop
belongs to which.
"""

import json
from collections import Counter
from pathlib import Path

HAND = "data/coco/handlabel.json"
DOM_DIR = "data/handlabel/dom_annotations"
MERGE = {"checkbox": "input", "dropdown": "input"}
IOU_MATCH = 0.5


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if inter == 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter)


def load_hand():
    coco = json.loads(Path(HAND).read_text())
    names = {c["id"]: c["name"] for c in coco["categories"]}
    by_file = {im["id"]: im["file_name"] for im in coco["images"]}
    out = {}
    for ann in coco["annotations"]:
        x, y, w, h = ann["bbox"]
        out.setdefault(by_file[ann["image_id"]], []).append(
            ([x, y, x + w, y + h], names[ann["category_id"]]))
    return out


def load_dom():
    out = {}
    for f in sorted(Path(DOM_DIR).glob("*.json")):
        ann = json.loads(f.read_text())
        out[ann["image"]] = [
            (el["box"], MERGE.get(el["class"], el["class"]))
            for el in ann["elements"]
            if MERGE.get(el["class"], el["class"]) in
               ("button", "input", "link", "image")
        ]
    return out


def main():
    hand, dom = load_hand(), load_dom()
    shared = sorted(set(hand) & set(dom))
    if not shared:
        raise SystemExit("no overlapping files; check the paths")

    print(f"{len(shared)} pages labelled both ways\n")

    agreed = Counter()        # same box, same class
    wrong_class = Counter()   # same box, different class
    dom_only = Counter()      # crawler saw it, you did not
    hand_only = Counter()     # you saw it, crawler did not

    for name in shared:
        h, d = hand[name], dom[name]
        d_taken = set()

        for h_box, h_cls in h:
            best, best_iou = None, 0.0
            for i, (d_box, d_cls) in enumerate(d):
                if i in d_taken:
                    continue
                score = iou(h_box, d_box)
                if score > best_iou:
                    best, best_iou = i, score

            if best is not None and best_iou >= IOU_MATCH:
                d_taken.add(best)
                if d[best][1] == h_cls:
                    agreed[h_cls] += 1
                else:
                    wrong_class[f"{d[best][1]} -> {h_cls}"] += 1
            else:
                hand_only[h_cls] += 1

        for i, (_, d_cls) in enumerate(d):
            if i not in d_taken:
                dom_only[d_cls] += 1

    n_hand = sum(len(hand[n]) for n in shared)
    n_dom = sum(len(dom[n]) for n in shared)

    print(f"hand-drawn boxes : {n_hand:5d}  ({n_hand/len(shared):.1f} per page)")
    print(f"crawler boxes    : {n_dom:5d}  ({n_dom/len(shared):.1f} per page)")
    print()
    print(f"agreed on box and class : {sum(agreed.values()):5d} "
          f"({sum(agreed.values())/max(n_hand,1):.0%} of hand boxes)")
    print(f"same box, class differs : {sum(wrong_class.values()):5d}")
    print(f"crawler only            : {sum(dom_only.values()):5d} "
          f"({sum(dom_only.values())/max(n_dom,1):.0%} of crawler boxes)")
    print(f"hand only               : {sum(hand_only.values()):5d} "
          f"({sum(hand_only.values())/max(n_hand,1):.0%} of hand boxes)")

    def show(title, counter):
        if counter:
            print(f"\n{title}")
            for k, v in counter.most_common():
                print(f"  {k:<22} {v}")

    show("agreed, by class", agreed)
    show("class disagreements (crawler -> hand)", wrong_class)
    show("crawler found, you did not", dom_only)
    show("you found, crawler did not", hand_only)

    print("\nwhat this means")
    print("  'crawler only' is mostly elements you chose not to label.")
    print("  'hand only' is the interesting one: elements a person sees as")
    print("  interactive that the DOM does not tag that way, which is the")
    print("  styled-<div> problem the proposal predicted.")


if __name__ == "__main__":
    main()