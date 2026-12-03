# save as debug_ocr.py in the project root
from playwright.sync_api import sync_playwright
from uidetect import UIDetector
from uidetect.matcher import read_text, read_label_above, read_label_left
from PIL import Image

detector = UIDetector("checkpoints/best.pt")

with sync_playwright() as p:
    page = p.chromium.launch().new_page(viewport={"width": 1280, "height": 800})
    page.goto("https://the-internet.herokuapp.com/login")
    page.wait_for_timeout(1500)
    page.screenshot(path="debug.png")

img = Image.open("debug.png").convert("RGB")
for e in detector.detect("debug.png"):
    if e.kind != "input":
        continue
    print(f"\ninput at {e.box}  score {e.score:.2f}")
    print(f"  inside: {read_text(img, e)!r}")
    print(f"  above:  {read_label_above(img, e)!r}")
    print(f"  left:   {read_label_left(img, e)!r}")