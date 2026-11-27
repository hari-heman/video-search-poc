"""Recall@1/5/10 and median latency per vector layer (Tue 1 Dec).

eval/queries.jsonl, one JSON object per line:
    {"q": "...", "lang": "ta|en", "kind": "speech|visual|both",
     "gt": [[start_ts, end_ts], ...]}
A hit counts if its [start_ts, end_ts] overlaps any ground-truth range.
"""
from __future__ import annotations

import json
import statistics
import time
from pathlib import Path

from pipeline.embed import embed_query_text
from search.search import SEARCH_LAYERS as LAYERS
from search.search import semantic_search

QUERIES = Path(__file__).with_name("queries.jsonl")
KS = (1, 5, 10)


def overlaps(h, gt) -> bool:
    return any(h.start_ts < e and h.end_ts > s for s, e in gt)


def main() -> None:
    rows = [json.loads(l) for l in QUERIES.read_text(encoding="utf-8").splitlines() if l.strip()]
    if not rows:
        raise SystemExit(f"no queries in {QUERIES}")
    for layer in LAYERS:
        hits_at = {k: 0 for k in KS}
        lat = []
        for r in rows:
            t0 = time.perf_counter()
            hits = semantic_search(r["q"], layer=layer, k=max(KS), vector=embed_query_text(r["q"]))
            lat.append(time.perf_counter() - t0)
            for k in KS:
                hits_at[k] += any(overlaps(h, r["gt"]) for h in hits[:k])
        rec = "  ".join(f"R@{k}={hits_at[k] / len(rows):.2f}" for k in KS)
        print(f"{layer:<6} {rec}  median_latency={statistics.median(lat):.2f}s  n={len(rows)}")


if __name__ == "__main__":
    main()
