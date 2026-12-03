"""
Collect screenshots and element boxes from web pages.

The browser gives us the labels for free: Playwright takes the screenshot,
then the DOM tells us exactly where every interactive element is.
"""

import json
from pathlib import Path

from playwright.sync_api import sync_playwright

VIEWPORT = {"width": 1280, "height": 800}

CLASSES = ["button", "input", "link", "checkbox", "dropdown", "image"]

# This runs inside the page. It returns one record per VISIBLE interactive
# element, already filtered and clipped to the viewport.
EXTRACT = """() => {
  const out = [];
  const vw = window.innerWidth, vh = window.innerHeight;

  const classify = (el) => {
    const tag  = el.tagName.toLowerCase();
    const role = (el.getAttribute('role') || '').toLowerCase();
    const type = (el.getAttribute('type') || '').toLowerCase();

    if (tag === 'img') return 'image';
    if (tag === 'select' || role === 'combobox' || role === 'listbox') return 'dropdown';
    if (tag === 'textarea') return 'input';
    if (tag === 'input') {
      if (['checkbox', 'radio'].includes(type)) return 'checkbox';
      if (['submit', 'button', 'reset', 'image'].includes(type)) return 'button';
      if (type === 'hidden') return null;
      return 'input';
    }
    if (tag === 'button' || role === 'button') return 'button';
    if (tag === 'a' && el.hasAttribute('href')) return 'link';
    if (role === 'link') return 'link';
    if (role === 'checkbox' || role === 'radio') return 'checkbox';
    return null;
  };

  const selector = 'button, input, textarea, select, a, img, ' +
                   '[role=button], [role=link], [role=checkbox], ' +
                   '[role=radio], [role=combobox], [role=listbox]';

  for (const el of document.querySelectorAll(selector)) {
    const cls = classify(el);
    if (!cls) continue;

    // Drop anything the user cannot see.
    const style = window.getComputedStyle(el);
    if (style.visibility === 'hidden' || style.display === 'none') continue;
    if (parseFloat(style.opacity) < 0.1) continue;

    const r = el.getBoundingClientRect();
    if (r.width < 4 || r.height < 4) continue;

    // Clip to the viewport, then drop anything that ends up tiny or outside.
    const x1 = Math.max(0, r.left),  y1 = Math.max(0, r.top);
    const x2 = Math.min(vw, r.right), y2 = Math.min(vh, r.bottom);
    if (x2 - x1 < 4 || y2 - y1 < 4) continue;

    // Is this element actually on top at its own centre? Catches elements
    // hidden behind a modal, a sticky header, or a cookie banner.
    const cx = (x1 + x2) / 2, cy = (y1 + y2) / 2;
    const top = document.elementFromPoint(cx, cy);
    if (!top || (top !== el && !el.contains(top) && !top.contains(el))) continue;

    out.push({
      class: cls,
      box: [x1, y1, x2, y2],
      text: (el.innerText || el.getAttribute('aria-label') || '').trim().slice(0, 60)
    });
  }
  return out;
}"""


def collect(urls, out_dir="data/raw", min_elements=3, start_index=0):
    """Visit each URL, screenshot it, and record every visible element.

    Returns (usable_count, failures) where failures is a list of
    (url, reason) pairs.
    """
    out = Path(out_dir)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "annotations").mkdir(parents=True, exist_ok=True)

    ok, failed = 0, []

    with sync_playwright() as p:
        browser = p.chromium.launch()
        for i, url in enumerate(urls):
            name = f"{start_index + i:04d}"
            page = None
            try:
                page = browser.new_page(viewport=VIEWPORT)
                page.goto(url, timeout=20000, wait_until="domcontentloaded")
                page.wait_for_timeout(4000)   # let late-loading JS settle

                page.screenshot(path=str(out / "images" / f"{name}.png"))
                elements = page.evaluate(EXTRACT)

                if len(elements) < min_elements:
                    failed.append((url, f"only {len(elements)} elements"))
                    (out / "images" / f"{name}.png").unlink(missing_ok=True)
                    continue

                (out / "annotations" / f"{name}.json").write_text(json.dumps({
                    "url": url,
                    "image": f"{name}.png",
                    "width": VIEWPORT["width"],
                    "height": VIEWPORT["height"],
                    "elements": elements,
                }, indent=2))

                ok += 1
                counts = {}
                for el in elements:
                    counts[el["class"]] = counts.get(el["class"], 0) + 1
                summary = " ".join(f"{k}:{v}" for k, v in sorted(counts.items()))
                print(f"{name}  {len(elements):3d}  {summary:<55} {url}")

            except Exception as e:
                failed.append((url, str(e).split("\n")[0][:70]))
                print(f"{name}  FAILED  {url}")
            finally:
                if page:
                    page.close()

        browser.close()

    print(f"\n{ok}/{len(urls)} pages usable  ({ok / max(len(urls),1):.0%})")
    if failed:
        print("\nfailures:")
        for url, why in failed:
            print(f"  {url}  —  {why}")
    return ok, failed
