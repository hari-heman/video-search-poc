"""Spike: is Tamil speech retrievable through the audio part of GE2?

    python -m spike.run_spike --record 300   # record ~10 x 30 s chunks first
    python -m spike.run_spike                # ingest existing chunks + run queries

Queries come from spike/queries.txt, one per line:
    <query text> | <expected chunk stem, e.g. 20261127_143000>   (expected is optional)
For each query and each layer (fused / visual / audio) it prints the top 3 and
the rank of the expected chunk. A speech-only query that the `audio` and
`fused` layers rank at 1 (and `visual` doesn't) is the evidence we need.
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

from common import fmt_ts
from pipeline import index
from pipeline.embed import embed_query_text
from pipeline.worker import run as ingest_all
from search.search import semantic_search

QUERIES = Path(__file__).with_name("queries.txt")


def load_queries() -> list[tuple[str, str | None]]:
    out = []
    for line in QUERIES.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        q, _, exp = line.partition("|")
        out.append((q.strip(), exp.strip() or None))
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--record", type=float, metavar="SEC", help="record this many seconds first")
    ap.add_argument("--k", type=int, default=3)
    args = ap.parse_args()

    if args.record:
        from capture.recorder import record
        record(args.record)

    ingest_all(once=True)
    total = index.qdrant().count(index.collection()).count
    print(f"\n{total} chunks indexed\n")

    summary = []
    for q, expected in load_queries():
        vec = embed_query_text(q)  # one embedding reused across layers
        print(f"Q: {q}" + (f"   [expected {expected}]" if expected else ""))
        ranks = {}
        for layer in index.LAYERS:
            hits = semantic_search(q, layer=layer, k=total, vector=vec)
            stems = [Path(h.chunk_path).stem for h in hits]
            rank = stems.index(expected) + 1 if expected in stems else None
            ranks[layer] = rank
            top = "  ".join(f"{Path(h.chunk_path).stem}({h.score:.3f})" for h in hits[:args.k])
            print(f"  {layer:<6} rank={rank or '-':<3} {top}")
        print(f"  (top fused hit at {fmt_ts(semantic_search(q, k=1, vector=vec)[0].start_ts)})\n")
        summary.append((q, ranks))

    labelled = [r for _, r in summary if any(v for v in r.values())]
    if labelled:
        print("Recall@1 over labelled queries:")
        for layer in index.LAYERS:
            r1 = sum(1 for r in labelled if r[layer] == 1) / len(labelled)
            print(f"  {layer:<6} {r1:.2f}  ({len(labelled)} queries)")


if __name__ == "__main__":
    main()
