"""
Load a trained checkpoint and find UI elements in a screenshot.

This is the part a test suite imports. It has no Playwright dependency and
knows nothing about browsers - it takes an image and returns boxes.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
import torchvision
from PIL import Image
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.transforms import functional as TF

CLASSES = ["button", "input", "link", "image"]
NUM_CLASSES = len(CLASSES) + 1              # +1 for background at label 0
LABEL_TO_NAME = {i + 1: name for i, name in enumerate(CLASSES)}


@dataclass
class Element:
    """One detected element."""
    kind: str                   # button, input, link, image
    box: tuple[int, int, int, int]   # x1, y1, x2, y2
    score: float
    text: str = ""              # filled in by OCR, empty otherwise

    @property
    def centre(self) -> tuple[int, int]:
        x1, y1, x2, y2 = self.box
        return (x1 + x2) // 2, (y1 + y2) // 2

    @property
    def width(self) -> int:
        return self.box[2] - self.box[0]

    @property
    def height(self) -> int:
        return self.box[3] - self.box[1]

    def __repr__(self) -> str:
        label = f" {self.text!r}" if self.text else ""
        return f"<{self.kind}{label} at {self.centre} score={self.score:.2f}>"


def pick_device(preferred: str | None = None) -> torch.device:
    if preferred:
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class UIDetector:
    """Finds UI elements in a screenshot.

    Loading takes a couple of seconds, so build this once per test session
    rather than once per test.
    """

    def __init__(self, checkpoint: str | Path,
                 device: str | None = None,
                 score_threshold: float = 0.5,
                 max_detections: int = 300):
        self.device = pick_device(device)
        self.score_threshold = score_threshold

        model = torchvision.models.detection.fasterrcnn_resnet50_fpn_v2(
            weights=None,
            box_score_thresh=0.05,          # keep low scores for the caller to filter
            box_detections_per_img=max_detections,
        )
        in_features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(in_features, NUM_CLASSES)

        state = torch.load(checkpoint, map_location=self.device)
        model.load_state_dict(state["model"] if "model" in state else state)

        self.model = model.to(self.device).eval()
        self.trained_epochs = state.get("epoch")

    @torch.no_grad()
    def detect(self, image: str | Path | Image.Image,
               score_threshold: float | None = None) -> list[Element]:
        """Return every element above the score threshold, best first."""
        if not isinstance(image, Image.Image):
            image = Image.open(image).convert("RGB")

        tensor = TF.to_tensor(image).to(self.device)
        out = self.model([tensor])[0]

        threshold = self.score_threshold if score_threshold is None else score_threshold

        elements = [
            Element(
                kind=LABEL_TO_NAME[int(label)],
                box=tuple(int(v) for v in box),
                score=float(score),
            )
            for box, label, score in zip(out["boxes"], out["labels"], out["scores"])
            if float(score) >= threshold
        ]
        elements.sort(key=lambda e: e.score, reverse=True)
        return elements

    @torch.no_grad()
    def detect_kind(self, image, kind: str, **kwargs) -> list[Element]:
        """Only elements of one kind, e.g. detect_kind(img, 'button')."""
        if kind not in CLASSES:
            raise ValueError(f"kind must be one of {CLASSES}, got {kind!r}")
        return [e for e in self.detect(image, **kwargs) if e.kind == kind]
