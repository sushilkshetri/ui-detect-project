"""
End-to-end demo: Playwright clicks a named element with no selector.

    python3 scripts/demo_click.py https://the-internet.herokuapp.com/login Login
    python3 scripts/demo_click.py https://example.com "More information" --kind link
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from playwright.sync_api import sync_playwright

from uidetect import UIDetector, find
from uidetect.draw import draw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("text", help="text on the element to click")
    ap.add_argument("--kind", default="button",
                    help="button, input, link or image")
    ap.add_argument("--checkpoint", default="checkpoints/best.pt")
    ap.add_argument("--headless", action="store_true")
    args = ap.parse_args()

    detector = UIDetector(args.checkpoint)
    print(f"loaded {args.checkpoint} on {detector.device}")

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=args.headless)
        page = browser.new_page(viewport={"width": 1280, "height": 800})

        page.goto(args.url, wait_until="domcontentloaded")
        page.wait_for_timeout(2500)
        page.screenshot(path="demo_before.png")

        elements = detector.detect("demo_before.png")
        print(f"{len(elements)} elements detected")

        draw("demo_before.png", elements, show_score=True).save("demo_detected.png")

        match = find("demo_before.png", elements, text=args.text, kind=args.kind)
        if match is None:
            print(f"no {args.kind} matching {args.text!r} was found")
            browser.close()
            raise SystemExit(1)

        print(f"matched {match}")
        print(f"clicking {match.centre} — no selector used")

        page.mouse.click(*match.centre)
        page.wait_for_timeout(2000)
        page.screenshot(path="demo_after.png")

        print(f"url is now {page.url}")
        print("wrote demo_before.png, demo_detected.png, demo_after.png")
        browser.close()


if __name__ == "__main__":
    main()
