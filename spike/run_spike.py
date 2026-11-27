"""Spike: is Tamil speech retrievable through the audio part of GE2? (+ fusion ablation)

    python -m spike.run_spike --record 300   # record ~10 x 30 s chunks first
    python -m spike.run_spike                # ingest spike chunks + run queries

Queries come from spike/queries.txt, one per line:
    <query text> | <expected chunk stem, e.g. 20261127_143000>
Only chunks named in queries.txt (plus their neighbours in the same recording)
are scored, so the spike stays comparable while more recordings pile up.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from pipeline import index
from pipeline.embed import embed_query_text
from pipeline.worker import run as ingest_all
from search.search import rerank_hits, semantic_search

QUERIES = Path(__file__).with_name("queries.txt")

# (label, layer, fusion kwargs)
VARIANTS = [
    ("audio", "audio", {}),
    ("visual", "visual", {}),
    ("fused", "fused", {}),
    ("late rrf a.7/v.3", "late", {"method": "rrf", "weights": {"audio": 0.7, "visual": 0.3}}),
    ("late rrf a.5/v.5", "late", {"method": "rrf", "weights": {"audio": 0.5, "visual": 0.5}}),
    ("late score a.7/v.3", "late", {"method": "score", "weights": {"audio": 0.7, "visual": 0.3}}),
    ("late score a.5/v.5", "late", {"method": "score", "weights": {"audio": 0.5, "visual": 0.5}}),
    ("text", "text", {}),
    ("kw", "kw", {}),
    ("late a.5/t.5", "late", {"method": "score", "weights": {"audio": 0.5, "text": 0.5}}),
    ("hybrid", "hybrid", {}),
]
RERANKED = ["hybrid", "audio"]  # also report these after the Gemini rerank of their top-N


def load_queries() -> list[tuple[str, str | None]]:
    out = []
    for line in QUERIES.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        q, _, exp = line.partition("|")
        out.append((q.strip(), exp.strip() or None))
    return out


def candidates() -> set[str]:
    """The spike's chunk set = the chunks described in descriptions.md, so later
    recordings in the same index don't change the spike numbers."""
    text = QUERIES.with_name("descriptions.md").read_text(encoding="utf-8-sig")  # PowerShell adds a BOM
    return {line[3:].strip() for line in text.splitlines() if line.startswith("## ")}


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.WARNING)
    ap = argparse.ArgumentParser()
    ap.add_argument("--record", type=float, metavar="SEC", help="record this many seconds first")
    ap.add_argument("--no-ingest", action="store_true")
    ap.add_argument("--no-rerank", action="store_true")
    ap.add_argument("--k", type=int, default=3)
    args = ap.parse_args()

    if args.record:
        from capture.recorder import record
        record(args.record)
    if not args.no_ingest:
        ingest_all(once=True)

    queries = load_queries()
    expected_stems = [e for _, e in queries if e]
    pool = candidates()

    labels = [label for label, _, _ in VARIANTS] + [f"{b}+rerank" for b in RERANKED]
    ranks: dict[str, list[int | None]] = {label: [] for label in labels}
    usages = []

    def report(label, hits, expected):
        stems = [Path(h.chunk_path).stem for h in hits]
        rank = stems.index(expected) + 1 if expected in stems else None
        ranks[label].append(rank)
        top = "  ".join(f"{Path(h.chunk_path).stem[-6:]}({h.parts.get('rerank', h.score):.3f})"
                        for h in hits[:args.k])
        print(f"  {label:<19} rank={rank or '-':<3} {top}")

    for q, expected in queries:
        vec = embed_query_text(q)  # one embedding reused across layers
        print(f"Q: {q}" + (f"   [expected {expected}]" if expected else ""))
        by_label = {}
        for label, layer, kw in VARIANTS:
            hits = semantic_search(q, layer=layer, k=1000, vector=vec, **kw)
            hits = [h for h in hits if Path(h.chunk_path).stem in pool]
            by_label[label] = hits
            report(label, hits, expected)
        if not args.no_rerank:
            for base in RERANKED:
                hits, usage = rerank_hits(q, by_label[base])
                usages.append(usage)
                report(f"{base}+rerank", hits, expected)
        print()

    n = len(expected_stems)
    if n:
        print(f"Recall over {n} labelled queries ({len(pool)} candidate chunks):")
        print(f"  {'variant':<19} R@1   R@3   MRR")
        for label in labels:
            rs = ranks[label]
            if not rs:
                continue
            r1 = sum(r == 1 for r in rs) / n
            r3 = sum(bool(r) and r <= 3 for r in rs) / n
            mrr = sum(1 / r for r in rs if r) / n
            print(f"  {label:<19} {r1:.2f}  {r3:.2f}  {mrr:.2f}")
    usages = [u for u in usages if u]
    if usages:
        lat = sorted(u["latency_s"] for u in usages)
        print(f"\nrerank: {len(usages)} calls, median latency {lat[len(lat) // 2]:.1f}s, "
              f"avg tokens in/out {sum(u['input_tokens'] for u in usages) // len(usages)}/"
              f"{sum(u['output_tokens'] for u in usages) // len(usages)}")


if __name__ == "__main__":
    main()
