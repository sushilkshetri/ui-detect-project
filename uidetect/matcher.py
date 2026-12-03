"""
Pick which detected element a test actually means.

The detector finds every button on the page. A test needs one specific
button. This reads the text around each box with OCR and matches it against
what the caller asked for.

One thing that only became clear once this ran on a real page: OCR inside the
box works for buttons and links, which carry their own text, but fails for
text inputs, which are empty. Their label sits above or beside the field. So
for inputs we read a band above and to the left as well.

Needs Tesseract:
    brew install tesseract          (macOS)
    apt-get install tesseract-ocr   (Linux)
"""
from __future__ import annotations
from PIL import Image, ImageOps

import re
from difflib import SequenceMatcher
from pathlib import Path

from PIL import Image

from .detector import Element

try:
    import pytesseract
    OCR_AVAILABLE = True
except ImportError:
    OCR_AVAILABLE = False


def _normalise(text: str) -> str:
    """Lowercase, strip punctuation, collapse whitespace.

    OCR output is noisy: a button reading "Login" came back as "») Login"
    because of the arrow icon beside it. Comparing raw strings fails on that.
    """
    text = re.sub(r"[^\w\s]", " ", text.lower())
    return " ".join(text.split())


def _ocr(image: Image.Image, box) -> str:
    if not OCR_AVAILABLE:
        return ""
    x1, y1, x2, y2 = box
    if x2 - x1 < 5 or y2 - y1 < 5:
        return ""

    crop = image.crop((x1, y1, x2, y2)).convert("L")
    try:
        text = pytesseract.image_to_string(crop, config="--psm 7").strip()
        if not text:
            # Tesseract expects dark text on light. A button with white text
            # on a coloured fill comes back empty until the crop is inverted.
            if not text:
                text = pytesseract.image_to_string(crop, config="--psm 8").strip()
        return text
    except Exception:
        return ""


def read_text(image: Image.Image, element: Element, pad: int = 2) -> str:
    """OCR the inside of one box. Works for buttons and links."""
    x1, y1, x2, y2 = element.box
    w, h = image.size
    return _ocr(image, (max(0, x1 - pad), max(0, y1 - pad),
                        min(w, x2 + pad), min(h, y2 + pad)))


def read_label_above(image: Image.Image, element: Element,
                     band: int = 32, pad: int = 6) -> str:
    """OCR the strip directly above a box.

    This is where a form label normally sits. Needed because a text input is
    empty, so reading its interior returns nothing.
    """
    x1, y1, x2, y2 = element.box
    w, _ = image.size
    return _ocr(image, (max(0, x1 - pad), max(0, y1 - band),
                        min(w, x2 + pad), max(0, y1 - 2)))


def read_label_left(image: Image.Image, element: Element,
                    band: int = 160, pad: int = 4) -> str:
    """OCR the strip to the left of a box, for side-labelled forms."""
    x1, y1, x2, y2 = element.box
    return _ocr(image, (max(0, x1 - band), max(0, y1 - pad),
                        max(0, x1 - 4), y2 + pad))


def describe(image: Image.Image, element: Element) -> str:
    """Everything readable about one element: its own text first, then its
    label above, then its label to the left. Joined so a single similarity
    check covers all three."""
    parts = [read_text(image, element)]

    # A text input is usually empty, and anything OCR does find inside it is
    # often noise from the border, so always read the label around it too.
    if element.kind == "input":
        parts.append(read_label_above(image, element))
        parts.append(read_label_left(image, element))

    return " ".join(p for p in parts if p).strip()


def annotate_text(image: str | Path | Image.Image,
                  elements: list[Element]) -> list[Element]:
    """Fill in element.text for every element, in place."""
    if not isinstance(image, Image.Image):
        image = Image.open(image).convert("RGB")
    for element in elements:
        element.text = describe(image, element)
    return elements


def similarity(wanted: str, found: str) -> float:
    """0 to 1. Exact substring scores 1.0, close spellings score high.

    OCR mangles words, so an exact match is too strict to rely on.
    """
    wanted, found = _normalise(wanted), _normalise(found)
    if not wanted or not found:
        return 0.0
    if wanted in found or found in wanted:
        return 1.0
    return SequenceMatcher(None, wanted, found).ratio()


def find(image: str | Path | Image.Image,
         elements: list[Element],
         text: str | None = None,
         kind: str | None = None,
         min_similarity: float = 0.6,
         fallback_to_best: bool = False) -> Element | None:
    """Return the one element matching the description, or None.

    Returning None rather than a best guess is deliberate. A test that clicks
    a plausible-looking wrong element turns a real bug into a passing test,
    which is worse than a failure.

    fallback_to_best relaxes that: if no text matches but exactly one element
    of the right kind exists, return it. Safe on a single-field page, not in
    general, so it is off by default.
    """
    candidates = elements
    if kind:
        candidates = [e for e in candidates if e.kind == kind]
    if not candidates:
        return None

    if text is None:
        return max(candidates, key=lambda e: e.score)

    if not isinstance(image, Image.Image):
        image = Image.open(image).convert("RGB")

    scored = []
    for element in candidates:
        if not element.text:
            element.text = describe(image, element)
        sim = similarity(text, element.text)
        if sim >= min_similarity:
            scored.append((sim, element.score, element))

    if scored:
        # Best text match wins; detector confidence breaks ties.
        scored.sort(key=lambda t: (t[0], t[1]), reverse=True)
        return scored[0][2]

    if fallback_to_best and len(candidates) == 1:
        return candidates[0]

    return None