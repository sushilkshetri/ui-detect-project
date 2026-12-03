"""Find UI elements in screenshots, so tests do not depend on markup structure."""

from .detector import CLASSES, Element, UIDetector
from .matcher import annotate_text, find, read_text, similarity

__version__ = "0.1.0"

__all__ = [
    "UIDetector", "Element", "CLASSES",
    "find", "read_text", "annotate_text", "similarity"
]
