"""
Draw boxes on screenshots by hand. Writes COCO directly, so there is no XML
conversion step.

    python3 label_tool.py                      start from nothing
    python3 label_tool.py --preload            start from the crawler's boxes

--preload loads what the DOM recorded for each page so you correct rather than
draw from scratch. That is far quicker, and it keeps your labels on the same
rules the model was trained on, which is what makes the evaluation comparable.
Delete what is wrong, add what is missing, fix the classes.

Keys
    1 2 3 4      pick the class: button, input, link, image
    drag         draw a box
    right-click  delete the box under the cursor
    u            undo the last box added
    r            reload this page from the crawler's boxes (discards your edits)
    c            clear this page
    n / space    next page        p  previous page
    s            save now (it also saves after every change)
    h            hide/show boxes
    q            quit

Progress is saved after every change, so closing the window loses nothing.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

CLASSES = ["button", "input", "link", "image"]
COLOURS = [(163, 179, 23), (24, 168, 240), (161, 151, 139), (91, 157, 74)]
MERGE = {"checkbox": "input", "dropdown": "input"}

MAX_W, MAX_H = 1500, 880


class Labeller:
    def __init__(self, image_dir, out_path, dom_dir=None):
        self.paths = sorted(p for p in Path(image_dir).iterdir()
                            if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
        if not self.paths:
            raise SystemExit(f"no images in {image_dir}")

        self.out = Path(out_path)
        self.out.parent.mkdir(parents=True, exist_ok=True)
        self.dom_dir = Path(dom_dir) if dom_dir else None

        self.boxes = self._load_existing() if self.out.exists() else {}
        if self.boxes:
            print(f"resumed: {sum(len(v) for v in self.boxes.values())} boxes "
                  f"across {len(self.boxes)} pages")

        if self.dom_dir:
            added = 0
            for path in self.paths:
                if path.name not in self.boxes:      # never overwrite your work
                    preset = self._dom_boxes(path.name)
                    if preset:
                        self.boxes[path.name] = preset
                        added += len(preset)
            print(f"preloaded {added} crawler boxes for pages not yet touched")

        self.index = 0
        self.cls = 0
        self.show = True
        self.drag_from = self.drag_to = None
        self.image = None
        self.scale = 1.0

    # ---------------------------------------------------------------- state

    def _dom_boxes(self, filename):
        """The crawler's boxes for one page, in this tool's format."""
        if not self.dom_dir:
            return []
        f = self.dom_dir / f"{Path(filename).stem}.json"
        if not f.exists():
            return []
        out = []
        for el in json.loads(f.read_text())["elements"]:
            name = MERGE.get(el["class"], el["class"])
            if name not in CLASSES:
                continue
            x1, y1, x2, y2 = (int(v) for v in el["box"])
            if x2 - x1 >= 3 and y2 - y1 >= 3:
                out.append([x1, y1, x2, y2, CLASSES.index(name)])
        return out

    def _load_existing(self):
        coco = json.loads(self.out.read_text())
        by_id = {im["id"]: im["file_name"] for im in coco["images"]}
        out = {name: [] for name in by_id.values()}
        for ann in coco["annotations"]:
            x, y, w, h = ann["bbox"]
            out[by_id[ann["image_id"]]].append(
                [int(x), int(y), int(x + w), int(y + h), ann["category_id"] - 1])
        return out

    def save(self):
        images, annotations, ann_id = [], [], 0
        for image_id, path in enumerate(self.paths):
            img = cv2.imread(str(path))
            images.append({"id": image_id, "file_name": path.name,
                           "width": img.shape[1], "height": img.shape[0]})
            for x1, y1, x2, y2, c in self.boxes.get(path.name, []):
                w, h = x2 - x1, y2 - y1
                if w < 2 or h < 2:
                    continue
                annotations.append({"id": ann_id, "image_id": image_id,
                                    "category_id": c + 1,
                                    "bbox": [x1, y1, w, h],
                                    "area": w * h, "iscrowd": 0})
                ann_id += 1

        self.out.write_text(json.dumps({
            "images": images,
            "annotations": annotations,
            "categories": [{"id": i + 1, "name": n} for i, n in enumerate(CLASSES)],
        }))

    # ---------------------------------------------------------------- drawing

    def current(self):
        return self.paths[self.index]

    def load(self):
        self.image = cv2.imread(str(self.current()))
        h, w = self.image.shape[:2]
        self.scale = min(MAX_W / w, MAX_H / h, 1.0)

    def to_image(self, x, y):
        return int(x / self.scale), int(y / self.scale)

    def box_at(self, point):
        """Index of the smallest box containing this point, or None. Smallest
        wins so a button sitting inside a large image is still reachable."""
        x, y = point
        hits = [(i, (b[2] - b[0]) * (b[3] - b[1]))
                for i, b in enumerate(self.boxes.get(self.current().name, []))
                if b[0] <= x <= b[2] and b[1] <= y <= b[3]]
        return min(hits, key=lambda t: t[1])[0] if hits else None

    def render(self):
        view = self.image.copy()

        if self.show:
            for x1, y1, x2, y2, c in self.boxes.get(self.current().name, []):
                cv2.rectangle(view, (x1, y1), (x2, y2), COLOURS[c], 2)
                cv2.putText(view, CLASSES[c], (x1 + 2, max(12, y1 - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLOURS[c], 1)

        if self.drag_from and self.drag_to:
            cv2.rectangle(view, self.drag_from, self.drag_to, COLOURS[self.cls], 2)

        if self.scale < 1.0:
            view = cv2.resize(view, None, fx=self.scale, fy=self.scale)

        n = len(self.boxes.get(self.current().name, []))
        done = sum(1 for p in self.paths if self.boxes.get(p.name))
        bar = np.full((34, view.shape[1], 3), 30, np.uint8)
        cv2.putText(bar, f"[{self.index + 1}/{len(self.paths)}] {self.current().name}"
                         f"   {n} boxes   {done} pages touched"
                         f"   drawing: {CLASSES[self.cls].upper()}",
                    (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOURS[self.cls], 1)
        return np.vstack([bar, view])

    # ---------------------------------------------------------------- events

    def on_mouse(self, event, x, y, flags, param):
        y -= 34                              # the info bar sits above the image
        if y < 0:
            return

        if event == cv2.EVENT_LBUTTONDOWN:
            self.drag_from = self.drag_to = self.to_image(x, y)

        elif event == cv2.EVENT_MOUSEMOVE and self.drag_from:
            self.drag_to = self.to_image(x, y)

        elif event == cv2.EVENT_LBUTTONUP and self.drag_from:
            x1, y1 = self.drag_from
            x2, y2 = self.to_image(x, y)
            self.drag_from = self.drag_to = None
            x1, x2 = sorted((x1, x2))
            y1, y2 = sorted((y1, y2))
            if x2 - x1 >= 3 and y2 - y1 >= 3:        # ignore stray clicks
                h, w = self.image.shape[:2]
                self.boxes.setdefault(self.current().name, []).append(
                    [max(0, x1), max(0, y1), min(w, x2), min(h, y2), self.cls])
                self.save()

        elif event == cv2.EVENT_RBUTTONDOWN:
            hit = self.box_at(self.to_image(x, y))
            if hit is not None:
                self.boxes[self.current().name].pop(hit)
                self.save()

    def run(self):
        window = "label"
        cv2.namedWindow(window)
        cv2.setMouseCallback(window, self.on_mouse)
        self.load()
        print(__doc__)

        while True:
            cv2.imshow(window, self.render())
            key = cv2.waitKey(20) & 0xFF
            if key == 255:
                continue

            if key == ord("q"):
                break
            elif key in (ord("n"), ord(" ")):
                self.index = (self.index + 1) % len(self.paths)
                self.load()
            elif key == ord("p"):
                self.index = (self.index - 1) % len(self.paths)
                self.load()
            elif key in (ord("1"), ord("2"), ord("3"), ord("4")):
                self.cls = key - ord("1")
            elif key == ord("u"):
                here = self.boxes.get(self.current().name)
                if here:
                    here.pop()
                    self.save()
            elif key == ord("c"):
                self.boxes[self.current().name] = []
                self.save()
            elif key == ord("r"):
                self.boxes[self.current().name] = self._dom_boxes(self.current().name)
                self.save()
            elif key == ord("h"):
                self.show = not self.show
            elif key == ord("s"):
                self.save()
                print("saved")

        self.save()
        cv2.destroyAllWindows()

        total = sum(len(v) for v in self.boxes.values())
        done = sum(1 for p in self.paths if self.boxes.get(p.name))
        print(f"\n{total} boxes across {done}/{len(self.paths)} pages "
              f"({total / max(done, 1):.1f} per page)")
        print(f"written to {self.out}")

        counts = {n: 0 for n in CLASSES}
        for boxes in self.boxes.values():
            for *_, c in boxes:
                counts[CLASSES[c]] += 1
        for name, n in counts.items():
            print(f"  {name:<8} {n}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="?", default="../data/handlabel/images")
    ap.add_argument("output", nargs="?", default="../data/coco/handlabel.json")
    ap.add_argument("--preload", action="store_true",
                    help="start each page from the crawler's boxes")
    ap.add_argument("--dom-dir", default="../data/handlabel/dom_annotations")
    args = ap.parse_args()

    Labeller(args.images, args.output,
             dom_dir=args.dom_dir if args.preload else None).run()