"""
Run the full crawl.

Takes about an hour for 700 URLs. Safe to stop and restart: pages already
collected are skipped, so a crash or a closed laptop costs only the current
page.
"""

import json
from pathlib import Path

from collect import collect
from urls import build


def already_done(out_dir="data/raw"):
    """URLs we already have an annotation for."""
    done = set()
    for f in Path(out_dir, "annotations").glob("*.json"):
        try:
            done.add(json.loads(f.read_text())["url"])
        except Exception:
            pass
    return done


def next_index(out_dir="data/raw"):
    """Highest existing file number plus one, so names never collide."""
    names = [int(f.stem) for f in Path(out_dir, "annotations").glob("*.json")
             if f.stem.isdigit()]
    return max(names) + 1 if names else 0


def main(batch_size=50):
    urls = build()

    Path("data/raw/annotations").mkdir(parents=True, exist_ok=True)
    done = already_done()
    todo = [u for u in urls if u not in done]

    if done:
        print(f"{len(done)} pages already collected, {len(todo)} to go")

    start = next_index()
    total_ok, all_failed = 0, []

    # Work in batches so a browser crash loses at most one batch, and so
    # progress is visible.
    for i in range(0, len(todo), batch_size):
        chunk = todo[i:i + batch_size]
        print(f"\n--- batch {i // batch_size + 1}: "
              f"URLs {i + 1}-{i + len(chunk)} of {len(todo)} ---")
        ok, failed = collect(chunk, start_index=start + total_ok)
        total_ok += ok
        all_failed += failed

    print(f"\n{'=' * 60}")
    print(f"collected {total_ok} new pages")
    print(f"{len(all_failed)} failed")
    print(f"total on disk: {len(list(Path('data/raw/annotations').glob('*.json')))}")

    Path("data/failed.json").write_text(json.dumps(all_failed, indent=2))


if __name__ == "__main__":
    main()
