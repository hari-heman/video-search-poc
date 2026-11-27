"""Semantic / time / hybrid search over `scenes`, plus interval merging (evidence)."""
from __future__ import annotations

from dataclasses import dataclass

from qdrant_client import models

from pipeline import index
from pipeline.embed import embed_query_text


@dataclass
class Hit:
    score: float
    channel: str
    start_ts: float
    end_ts: float
    chunk_path: str
    thumb_path: str


def _filter(window: tuple[float, float] | None, channel: str | None) -> models.Filter | None:
    must = []
    if window:
        must.append(models.FieldCondition(key="start_ts", range=models.Range(gte=window[0], lt=window[1])))
    if channel:
        must.append(models.FieldCondition(key="channel", match=models.MatchValue(value=channel)))
    return models.Filter(must=must) if must else None


def _hit(p, score: float = 0.0) -> Hit:
    pl = p.payload
    return Hit(score, pl["channel"], pl["start_ts"], pl["end_ts"], pl["chunk_path"], pl["thumb_path"])


def semantic_search(query: str, layer: str = "fused", k: int = 10,
                    window: tuple[float, float] | None = None, channel: str | None = None,
                    vector: list[float] | None = None) -> list[Hit]:
    vec = vector if vector is not None else embed_query_text(query)
    res = index.qdrant().query_points(
        index.collection(), query=vec, using=layer, limit=k,
        query_filter=_filter(window, channel), with_payload=True,
    )
    return [_hit(p, p.score) for p in res.points]


def time_query(window: tuple[float, float], channel: str | None = None, limit: int = 500) -> list[Hit]:
    pts, _ = index.qdrant().scroll(index.collection(), scroll_filter=_filter(window, channel),
                                   limit=limit, with_payload=True)
    return sorted((_hit(p) for p in pts), key=lambda h: h.start_ts)


def merge_intervals(hits: list[Hit], gap_sec: float = 1.0) -> list[tuple[float, float, float, list[Hit]]]:
    """Merge adjacent/overlapping hits into (start, end, best_score, hits) evidence intervals."""
    out: list[tuple[float, float, float, list[Hit]]] = []
    for h in sorted(hits, key=lambda h: (h.channel, h.start_ts)):
        if out and out[-1][3][0].channel == h.channel and h.start_ts <= out[-1][1] + gap_sec:
            s, e, best, hs = out[-1]
            out[-1] = (s, max(e, h.end_ts), max(best, h.score), hs + [h])
        else:
            out.append((h.start_ts, h.end_ts, h.score, [h]))
    return sorted(out, key=lambda x: -x[2])
