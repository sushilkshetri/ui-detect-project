# Finding UI Elements in Screenshots Without the DOM

A detector that finds buttons, inputs, links and images in a screenshot, and
an automation suite that uses it as a fallback when a selector breaks.

CS 5330 Computer Vision · Sushil Khati Chhetri

---

## Structure

```
uidetect/            the model, as an importable library
  detector.py        UIDetector: checkpoint in, Element list out
  matcher.py         OCR + fuzzy text matching: which button says "Login"
  fallback.py        click_with_fallback, fill_with_fallback
  draw.py            annotate an image with detections

automation/          the test suite that uses it
  conftest.py        session-scoped detector, browser, fallback logging
  pages/             page objects with selectors and fallback text
  tests/             the actual tests

scripts/             the research pipeline, run once each
  collect.py         screenshot a page, pull element boxes from the DOM
  urls.py            build the crawl list
  pilot.py           20 domains, measure the success rate
  crawl.py           full crawl, resumable
  check.py           draw DOM boxes on screenshots to check labels by eye
  to_coco.py         convert to COCO, split by domain
  baseline.py        Canny + contours, localization recall
  train.py           fine-tune Faster R-CNN
  evaluate.py        mAP, per-class AP, size breakdown, click accuracy
  detect_ui.py       run the detector on any image or folder
  demo_click.py      Playwright clicks a named element with no selector

data/                screenshots, annotations, COCO files
checkpoints/         trained weights
results/             saved predictions, metrics, fallback log
report/              the IEEE report and figures
```

The split is deliberate. `uidetect/` is a library with no Playwright import —
it takes an image and returns boxes, so it works from a notebook, a CLI or
any test framework. `scripts/` is one-off research work. `automation/` is the
consumer.

---

## Install

```bash
python3 -m venv .venv
source .venv/bin/activate

pip install torch torchvision pillow numpy
pip install playwright pytesseract pytest
pip install opencv-python matplotlib torchmetrics faster-coco-eval
playwright install chromium

brew install tesseract          # macOS, for OCR
pip install -e .                # makes `uidetect` importable from anywhere
```

---

## Running the automation suite

```bash
pytest automation/ -s
```

`-s` shows how each interaction resolved. The suite writes
`results/fallback_log.json` recording every interaction and whether it went
through the selector or the detector.

A run where most interactions say `visual` means the selectors have drifted
and should be fixed. The fallback is a safety net, not a replacement.

### What the tests cover

| Test | What it proves |
|---|---|
| `test_selectors_work_normally` | the detector never runs when selectors are fine |
| `test_broken_submit_selector_falls_back` | a broken button selector is recovered visually |
| `test_broken_input_selector_falls_back` | same for a text field |
| `test_absent_element_raises_rather_than_guessing` | the fallback refuses when the element is genuinely missing |
| `test_wrong_credentials_still_fail` | the fallback has not made the suite permissive |

The fourth one matters most. A visual fallback that clicks a plausible
substitute turns a real bug into a passing test, which is worse than a
failure — a failing test gets investigated.

### Adopting it in an existing suite

Selectors stay exactly where they are:

```python
# before
page.fill("#username", "tomsmith")
page.click("button[type=submit]")

# after
fill_with_fallback(page, "#username", "tomsmith", detector, near_text="Username")
click_with_fallback(page, "button[type=submit]", "Login", detector, kind="button")
```

The detector only runs when the selector throws.

---

## Using the model directly

```python
from uidetect import UIDetector, find

detector = UIDetector("checkpoints/best.pt")

elements = detector.detect("screenshot.png")
# [<button 'Login' at (365, 467) score=0.94>, <input at (420, 380) ...>]

match = find("screenshot.png", elements, text="Login", kind="button")
x, y = match.centre
```

Or from the command line:

```bash
python3 scripts/detect_ui.py screenshot.png --ocr
python3 scripts/demo_click.py https://the-internet.herokuapp.com/login Login
```

---

## The research pipeline

Run once, in order. Done through `evaluate.py`.

```bash
python3 scripts/pilot.py       # 20 domains, check the success rate
python3 scripts/check.py       # look at overlays before trusting labels
python3 scripts/crawl.py       # full crawl, resumable
python3 scripts/to_coco.py     # COCO format, split by domain
python3 scripts/baseline.py    # Canny recall, for comparison
python3 scripts/train.py       # fine-tune Faster R-CNN
python3 scripts/evaluate.py    # mAP on validation
```

### Dataset

493 image–annotation pairs from 337 domains, 11,612 boxes. Labels come from
`getBoundingClientRect()` rather than manual annotation. Split by domain, not
by image: two pages from one site share a design system, so splitting by
image would leak the test set.

| Split | Domains | Images | Boxes |
|---|---|---|---|
| train | 235 | 327 | 7,449 |
| val | 51 | 74 | 1,682 |
| test | 51 | 92 | 2,481 |

### Four classes

`button`, `input`, `link`, `image`. Label 0 is background, so the model is
built for five.

The original scheme had six. A crawl of 337 domains found only 38 checkboxes
and 63 dropdowns, concentrated in too few domains to appear in all three
splits — val received 2 checkboxes. Both were merged into `input`, which they
are a variant of.

### Results on validation

| | overall | button | input | link | image |
|---|---|---|---|---|---|
| Detector AP@[0.5:0.95] | 0.287 | 0.338 | 0.454 | 0.234 | 0.121 |
| Detector click accuracy | 0.695 | 0.611 | 0.627 | 0.747 | 0.461 |
| Baseline recall @ IoU 0.5 | 0.350 | 0.171 | 0.678 | 0.359 | 0.599 |

mAP@0.5 is 0.430. Inference is 0.259 s per image on Apple MPS.

The baseline proposes 84 boxes per image against the detector's 25, and
produces no class labels, so its recall is bought with a much larger haystack
and cannot be acted on. It beats the detector on `input` and `image`, which
are bordered rectangles, and loses badly on `button`, which modern flat
design leaves borderless.

Click accuracy is the number that matters for the fallback: it asks whether
the centre of a predicted box lands inside the real element, which is what
decides whether `page.mouse.click()` works.
