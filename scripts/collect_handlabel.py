"""
Grab 40 screenshots to hand-label.

    python3 collect_handlabel.py

These have to come from sites that are NOT in the crawl, or the comparison is
meaningless. The script checks that for you and skips any domain it finds in
data/raw/annotations.

It also keeps the crawler's own labels in data/handlabel/dom_annotations, so
later you can compare what the DOM said against what you drew on the same page.
"""

import json
import shutil
import sys
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent
if ROOT.name == "scripts":
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))
from scripts.collect import collect

CANDIDATES = [
    # form-heavy
    "https://practice.expandtesting.com/login",
    "https://practice.expandtesting.com/register",
    "https://www.saucedemo.com/",
    "https://parabank.parasoft.com/parabank/index.htm",
    "https://parabank.parasoft.com/parabank/register.htm",
    "https://opensource-demo.orangehrmlive.com/",
    "https://demo.applitools.com/",
    "https://rahulshettyacademy.com/loginpagePractise/",
    "https://rahulshettyacademy.com/angularpractice/",
    "https://testpages.eviltester.com/styled/basic-html-form-test.html",

    # content-heavy
    "https://www.sciencenews.org",
    "https://www.quantamagazine.org",
    "https://phys.org",
    "https://www.smithsonianmag.com",
    "https://www.atlasobscura.com",
    "https://lwn.net",
    "https://www.theverge.com",
    "https://arstechnica.com",
    "https://www.economist.com",
    "https://www.scientificamerican.com",

    # product and docs
    "https://www.gnu.org/software/bash/",
    "https://httpd.apache.org",
    "https://www.postman.com",
    "https://www.figma.com",
    "https://obsidian.md",
    "https://zed.dev",
    "https://astro.build",
    "https://svelte.dev",
    "https://bun.sh",
    "https://deno.com",

    # mixed
    "https://www.goodreads.com",
    "https://www.allrecipes.com",
    "https://www.seriouseats.com",
    "https://www.rottentomatoes.com",
    "https://www.discogs.com",
    "https://www.chess.com",
    "https://www.khanacademy.org",
    "https://www.duolingo.com",
    "https://archive.org",
    "https://www.gutenberg.org",

    # spares, in case some fail
    "https://www.nps.gov",
    "https://www.usgs.gov",
    "https://www.canada.ca",
    "https://www.ietf.org",
    "https://www.w3.org",
]


def crawled_domains(raw_dir="data/raw"):
    seen = set()
    for f in Path(raw_dir, "annotations").glob("*.json"):
        try:
            seen.add(urlparse(json.loads(f.read_text())["url"]).netloc)
        except Exception:
            pass
    return seen


def main(target=40):
    already = crawled_domains()
    print(f"{len(already)} domains already in the crawl")

    fresh, skipped = [], []
    for url in CANDIDATES:
        host = urlparse(url).netloc
        (skipped if host in already else fresh).append(url)

    if skipped:
        print(f"skipping {len(skipped)} already crawled: "
              + ", ".join(urlparse(u).netloc for u in skipped[:6])
              + (" ..." if len(skipped) > 6 else ""))
    print(f"{len(fresh)} candidates left\n")

    out = Path("../data/handlabel")
    if out.exists():
        shutil.rmtree(out)
    collect(fresh, out_dir=str(out))

    # Move the crawler's labels aside so they cannot be mistaken for yours.
    dom = out / "dom_annotations"
    if (out / "annotations").exists():
        (out / "annotations").rename(dom)
        print(f"\ncrawler labels kept in {dom} for a later comparison")

    images = sorted((out / "images").glob("*.png"))
    print(f"{len(images)} screenshots in {out / 'images'}")

    if len(images) > target:
        for extra in images[target:]:
            extra.unlink()
        print(f"trimmed to {target}")
    elif len(images) < target:
        print(f"only {len(images)} worked; add more URLs to CANDIDATES "
              f"and run again")


if __name__ == "__main__":
    main()
