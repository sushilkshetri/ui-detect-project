from PIL import Image, ImageOps
import pytesseract

from uidetect import UIDetector

PATH = "demo_output/171137_page.png"

d = UIDetector("checkpoints/best.pt")
img = Image.open(PATH).convert("RGB")

for e in d.detect(PATH):
    crop = img.crop(e.box).convert("L")
    raw = pytesseract.image_to_string(crop, config="--psm 7").strip()
    inv = pytesseract.image_to_string(ImageOps.invert(crop), config="--psm 7").strip()
    print(f"{e.kind:<7} {str(e.box):<26} {e.score:.2f}  raw {raw!r}  inv {inv!r}")