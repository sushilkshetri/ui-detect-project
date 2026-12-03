"""
Draw the recorded boxes on the screenshots so you can check the labels by eye.

This is the step that catches bad data before you waste hours training on it.
Look for:
  - boxes sitting on the right elements
  - boxes floating over blank space (something hidden is still being recorded)
  - obvious buttons with NO box (a styled div the crawler missed)
"""

import json
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw

COLOURS = {
    "button":   "#17B3A3",
    "input":    "#F0A818",
    "link":     "#8B97A1",
    "checkbox": "#D64545",
    "dropdown": "#7F77DD",
    "image":    "#4A9D5B",
}


def draw_overlays(raw_dir="data/raw", out_dir="data/overlays", limit=None):
    raw = Path(raw_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    files = sorted((raw / "annotations").glob("*.json"))
    if limit:
        files = files[:limit]

    totals = Counter()

    for f in files:
        ann = json.loads(f.read_text())
        img = Image.open(raw / "images" / ann["image"]).convert("RGB")
        draw = ImageDraw.Draw(img)

        for el in ann["elements"]:
            x1, y1, x2, y2 = el["box"]
            colour = COLOURS[el["class"]]
            draw.rectangle([x1, y1, x2, y2], outline=colour, width=2)
            draw.text((x1 + 2, max(0, y1 - 11)), el["class"], fill=colour)
            totals[el["class"]] += 1

        img.save(out / f"{f.stem}.png")
        print(f"{f.stem}  {len(ann['elements']):3d} elements")

    print(f"\n{len(files)} images, {sum(totals.values())} boxes total")
    for cls, n in totals.most_common():
        print(f"  {cls:<10} {n:5d}")
    print(f"\noverlays written to {out}/")


if __name__ == "__main__":
    draw_overlays()
