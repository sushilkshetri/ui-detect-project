import subprocess
import sys
import time
from pathlib import Path

from uidetect import UIDetector, find
from uidetect.draw import draw

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "checkpoints" / "best.pt"
SHOTS = ROOT / "demo_output"
OPEN_IMAGES = True       # pop the annotated screenshot open when the model runs
MIN_SCORE = 0.8

class HandleLocator:
    def __init__(self):
        self.log = []
        self.detector = UIDetector(CHECKPOINT)

    # Open an image in the system viewer, so the demo does not need a file browser.
    def show(self, path):
        if not OPEN_IMAGES:
            return
        opener = {"darwin": "open", "win32": "start"}.get(sys.platform, "xdg-open")
        try:
            subprocess.run([opener, str(path)], check=False)
        except Exception:
            pass


    #if exception to find the xpath
    def handle(self, page,xpath, text, kind, fill,label):

        """It handles if there is no any trained model"""
        if not Path(CHECKPOINT).exists():
            raise SystemExit(f"no checkpoint at {CHECKPOINT}")

        action = "fill" if fill is not None else "click"
        name = label or (text or xpath)

        SHOTS.mkdir(exist_ok=True)
        stamp = time.strftime("%H%M%S")
        shot = SHOTS / f"{stamp}_page.png"
        page.screenshot(path=str(shot))
        print(f"   screenshot     {shot.name}")

        t0 = time.time()
        elements = self.detector.detect(shot)
        took = time.time() - t0

        counts = {}
        for e in elements:
            counts[e.kind] = counts.get(e.kind, 0) + 1
        print(f"   detected       {len(elements)} elements in {took:.2f}s  "
              + " ".join(f"{k}:{v}" for k, v in sorted(counts.items())))

        annotated = SHOTS / f"{stamp}_detected.png"
        draw(shot, elements, show_score=True).save(annotated)
        print(f"   annotated      {annotated.name}")
        self.show(annotated)

        match = find(shot, elements, text=text,
                     kind=kind or ("input" if fill is not None else None),
                     fallback_to_best=(fill is not None))

        if match is None:
            print(f"   NO MATCH for {text!r}")
            print(f"   {'!' * 68}\n")
            raise AssertionError(f"{xpath} failed and nothing matched {text!r}")

        print(f"   matched        {match.kind} at {match.centre}  "
              f"score {match.score:.2f}  ocr {match.text!r}")

        if match.score < MIN_SCORE:
            # not confident enough to click, so fail rather than hide a real bug
            print(f"   score below {MIN_SCORE}, refusing to click")
            print(f"   {'!' * 68}\n")
            raise AssertionError(f"{xpath} failed; best match scored {match.score:.2f}")

        chosen = SHOTS / f"{stamp}_chosen.png"
        draw(shot, [match], show_score=True, show_text=True).save(chosen)
        print(f"   clicking       {match.centre}   ->  {chosen.name}")
        self.show(chosen)

        page.mouse.click(*match.centre)

        if fill is not None:
            page.wait_for_timeout(150)
            page.keyboard.type(fill)
        else:
            # mouse.click does not wait for navigation the way page.click does
            page.wait_for_timeout(1200)
            try:
                page.wait_for_load_state("networkidle", timeout=5000)
            except Exception:
                pass

        print(f"   RECOVERED      {action} done without a selector")
        print(f"   {'!' * 68}\n")
        self.log.append((name, xpath, "model", match))

        return self.log

