"""Semantic / time / hybrid search over `scenes`, late fusion, evidence intervals.

Layers: `audio`, `visual`, `fused` (one early-fused vector), and `late`, which
searches audio and visual separately and combines them (see spike/RESULTS.md:
early fusion let frames drown out speech).
"""
from __future__ import annotations

from dataclasses import dataclass, field

from qdrant_client import models

from common import cfg
from pipeline import index
from pipeline.embed import embed_query_text
from search.timeparse import parse_window

SEARCH_LAYERS = ("late", "audio", "visual", "fused")


@dataclass
class Hit:
    score: float
    channel: str
    start_ts: float
    end_ts: float
    chunk_path: str
    thumb_path: str
    parts: dict[str, float] = field(default_factory=dict)  # per-layer score/rank detail

    @property
    def key(self) -> str:
        return self.chunk_path


@dataclass
class Evidence:
    """A merged, playable interval of adjacent hits."""
    channel: str
    start_ts: float
    end_ts: float
    score: float
    hits: list[Hit]


def _filter(window: tuple[float, float] | None, channel: str | None) -> models.Filter | None:
    must = []
    if window:
        # overlap test: chunk starts before window end and ends after window start
        must.append(models.FieldCondition(key="start_ts", range=models.Range(lt=window[1])))
        must.append(models.FieldCondition(key="end_ts", range=models.Range(gt=window[0])))
    if channel:
        must.append(models.FieldCondition(key="channel", match=models.MatchValue(value=channel)))
    return models.Filter(must=must) if must else None


def _hit(p, score: float = 0.0) -> Hit:
    pl = p.payload
    return Hit(score, pl["channel"], pl["start_ts"], pl["end_ts"], pl["chunk_path"], pl["thumb_path"])


def _layer_search(vec, layer: str, limit: int, flt) -> list[Hit]:
    with index.db() as q:
        res = q.query_points(index.collection(), query=vec, using=layer, limit=limit,
                             query_filter=flt, with_payload=True)
    return [_hit(p, p.score) for p in res.points]


def late_fusion(vec, k: int, flt, method: str | None = None,
                weights: dict[str, float] | None = None) -> list[Hit]:
    f = cfg()["search"]["fusion"]
    method = method or f["method"]
    weights = weights or f["weights"]
    depth = max(k, f["depth"])
    per_layer = {layer: _layer_search(vec, layer, depth, flt) for layer in weights}

    merged: dict[str, Hit] = {}
    for layer, hits in per_layer.items():
        w = weights[layer]
        if method == "rrf":
            contrib = {h.key: w / (f["rrf_k"] + rank) for rank, h in enumerate(hits, 1)}
        elif method == "score":
            contrib = {h.key: w * h.score for h in hits}
        else:
            raise ValueError(f"unknown fusion method {method!r}")
        for h in hits:
            m = merged.setdefault(h.key, Hit(0.0, h.channel, h.start_ts, h.end_ts, h.chunk_path, h.thumb_path))
            m.score += contrib[h.key]
            m.parts[layer] = h.score
    return sorted(merged.values(), key=lambda h: -h.score)[:k]


def semantic_search(query: str, layer: str = "late", k: int = 10,
                    window: tuple[float, float] | None = None, channel: str | None = None,
                    vector: list[float] | None = None, **fusion_kw) -> list[Hit]:
    vec = vector if vector is not None else embed_query_text(query)
    flt = _filter(window, channel)
    if layer == "late":
        return late_fusion(vec, k, flt, **fusion_kw)
    return _layer_search(vec, layer, k, flt)


def time_query(window: tuple[float, float], channel: str | None = None, limit: int = 1000) -> list[Hit]:
    with index.db() as q:
        pts, _ = q.scroll(index.collection(), scroll_filter=_filter(window, channel),
                          limit=limit, with_payload=True)
    return sorted((_hit(p) for p in pts), key=lambda h: h.start_ts)


def merge_intervals(hits: list[Hit], gap_sec: float = 5.0) -> list[Evidence]:
    """Merge hits that touch or overlap in source time into evidence intervals,
    ranked by their best hit."""
    out: list[Evidence] = []
    for h in sorted(hits, key=lambda h: (h.channel, h.start_ts)):
        last = out[-1] if out else None
        if last and last.channel == h.channel and h.start_ts <= last.end_ts + gap_sec:
            last.end_ts = max(last.end_ts, h.end_ts)
            last.score = max(last.score, h.score)
            last.hits.append(h)
        else:
            out.append(Evidence(h.channel, h.start_ts, h.end_ts, h.score, [h]))
    return sorted(out, key=lambda e: -e.score)


def search(query: str = "", when: str = "", channel: str | None = None,
           layer: str = "late", k: int = 10) -> tuple[list[Hit], tuple[float, float] | None]:
    """One entry point for the three query kinds:
    meaning only, time only ("12 o'clock"), or both ("rain coverage yesterday evening")."""
    window = parse_window(when) if when.strip() else None
    if query.strip():
        return semantic_search(query, layer=layer, k=k, window=window, channel=channel), window
    if window:
        return time_query(window, channel), window
    return [], None
