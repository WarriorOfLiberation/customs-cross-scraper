"""One-time helper: fetch USITC HTSUS chapter JSON for headings not already in
data/bundles/. Stores raw JSON under parallel-track-HPN/.cache/hts_chapters/.

Usage: uv run python parallel-track-HPN/fetch_chapters.py [--max N]

Idempotent: skips files that already exist on disk. Polite: 100ms jitter
between requests; sequential, no concurrency.
"""
from __future__ import annotations

import json
import random
import sys
import time
import urllib.request
import urllib.error
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent / "parallel-track"))
from data import load_split  # noqa: E402

import sqlite3  # noqa: E402

ROOT = _HERE.parent
DB_PATH = ROOT / "data" / "index.sqlite"
BUNDLES_DIR = ROOT / "data" / "bundles"
CACHE_DIR = _HERE / ".cache" / "hts_chapters"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

_HTS_KEEP = {"htsno", "indent", "description", "superior", "units"}


def needed_headings() -> set[str]:
    """All distinct 4-digit headings appearing in any in-corpus ruling's tariffs[0]."""
    split = load_split()
    corpus_set = set(split.corpus_ids)
    needed: set[str] = set()
    con = sqlite3.connect(DB_PATH)
    for rn, tj in con.execute(
        "SELECT ruling_number, tariffs_json FROM rulings "
        "WHERE http_status=200 AND tariffs_json IS NOT NULL AND tariffs_json != ''"
    ):
        if rn not in corpus_set or not tj:
            continue
        try:
            tariffs = json.loads(tj)
        except (json.JSONDecodeError, TypeError):
            continue
        if not tariffs:
            continue
        digits = "".join(c for c in str(tariffs[0]) if c.isdigit())
        if len(digits) >= 4:
            needed.add(digits[:4])
    con.close()
    return needed


def cached_headings() -> set[str]:
    """Headings already on disk (bundles or .cache/hts_chapters)."""
    have: set[str] = set()
    for p in BUNDLES_DIR.glob("*/references/hts_*.md"):
        name = p.name.replace("hts_", "").replace(".md", "")
        if len(name) == 4 and name.isdigit():
            have.add(name)
    for p in CACHE_DIR.glob("*.json"):
        name = p.stem
        if len(name) == 4 and name.isdigit():
            have.add(name)
    return have


def fetch_one(heading: str) -> bool:
    n = int(heading)
    url = (
        f"https://hts.usitc.gov/reststop/exportList?"
        f"from={n:04d}&to={n + 1:04d}&format=JSON&styles=true"
    )
    out = CACHE_DIR / f"{heading}.json"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "hpn-research/0.1"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw = resp.read()
        items = json.loads(raw)
    except (urllib.error.URLError, json.JSONDecodeError, TimeoutError) as e:
        out.write_text(json.dumps({"_error": f"{type(e).__name__}: {e}", "_url": url}))
        return False
    cleaned = [{k: v for k, v in item.items() if k in _HTS_KEEP} for item in items]
    out.write_text(json.dumps(cleaned, indent=2))
    return True


def main() -> None:
    max_arg = None
    if "--max" in sys.argv:
        i = sys.argv.index("--max")
        max_arg = int(sys.argv[i + 1])

    needed = needed_headings()
    have = cached_headings()
    missing = sorted(needed - have)
    if max_arg is not None:
        missing = missing[:max_arg]
    print(f"needed:  {len(needed):,}")
    print(f"cached:  {len(have):,}")
    print(f"missing: {len(missing):,}")
    if not missing:
        print("Nothing to fetch.")
        return

    ok = fail = 0
    for i, h in enumerate(missing, 1):
        out = CACHE_DIR / f"{h}.json"
        if out.exists():
            ok += 1
            continue
        success = fetch_one(h)
        if success:
            ok += 1
            print(f"  [{i}/{len(missing)}] fetched {h}")
        else:
            fail += 1
            print(f"  [{i}/{len(missing)}] FAILED {h}")
        time.sleep(0.05 + random.uniform(0, 0.1))
    print(f"\nDone. ok={ok} fail={fail}")


if __name__ == "__main__":
    main()
