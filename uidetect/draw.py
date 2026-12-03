"""Draw detections onto an image. Used for the demo and for error analysis."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

from .detector import Element

COLOURS = {
    "button": (23, 179, 163),
    "input":  (240, 168, 24),
    "link":   (139, 151, 161),
    "image":  (74, 157, 91),
}


def draw(image: str | Path | Image.Image,
         elements: list[Element],
         show_score: bool = True,
         show_text: bool = False) -> Image.Image:
    if not isinstance(image, Image.Image):
        image = Image.open(image).convert("RGB")

    out = image.copy()
    pen = ImageDraw.Draw(out)

    for element in elements:
        x1, y1, x2, y2 = element.box
        colour = COLOURS.get(element.kind, (200, 200, 200))
        pen.rectangle([x1, y1, x2, y2], outline=colour, width=2)

        label = element.kind
        if show_score:
            label += f" {element.score:.2f}"
        if show_text and element.text:
            label += f" {element.text[:20]!r}"
        pen.text((x1 + 2, max(0, y1 - 11)), label, fill=colour)

    return out
