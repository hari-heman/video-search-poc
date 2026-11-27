"""CLI search.

    python -m search.cli "rain relief"                       # by meaning
    python -m search.cli --when "12 o'clock"                 # by time
    python -m search.cli "court verdict" --when "this afternoon"   # both
"""
from __future__ import annotations

import argparse
import sys

from common import fmt_ts
from search.search import SEARCH_LAYERS, merge_intervals, search


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("query", nargs="?", default="")
    ap.add_argument("--when", default="")
    ap.add_argument("--channel")
    ap.add_argument("--layer", default="hybrid", choices=SEARCH_LAYERS)
    ap.add_argument("-k", type=int, default=10)
    ap.add_argument("--no-rerank", action="store_true")
    a = ap.parse_args()

    hits, window = search(a.query, a.when, a.channel, a.layer, a.k, rerank=False if a.no_rerank else None)
    if window:
        print(f"window: {fmt_ts(window[0])} -> {fmt_ts(window[1])}")
    if not hits:
        print("no results")
        return
    for ev in merge_intervals(hits):
        print(f"{ev.score:.4f}  {fmt_ts(ev.start_ts)} +{ev.end_ts - ev.start_ts:.0f}s  {ev.channel}  "
              f"({len(ev.hits)} chunk{'s' if len(ev.hits) > 1 else ''}: {ev.hits[0].chunk_path})")


if __name__ == "__main__":
    main()
