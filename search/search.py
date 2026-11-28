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

SEARCH_LAYERS = ("hybrid", "late", "audio", "visual", "fused", "text", "kw")
TEXT_LAYERS = ("text", "kw")  # live in the `scene_text` collection (same point IDs)


@dataclass
class Hit:
    score: float
    channel: str
    start_ts: float
    end_ts: float
    chunk_path: str
    thumb_path: str
    parts: dict[str, float] = field(default_factory=dict)  # per-layer score/rank detail
    id: str = ""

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


HIT_FIELDS = ["channel", "start_ts", "end_ts", "chunk_path", "thumb_path"]  # not transcripts


def _hit(p, score: float = 0.0) -> Hit:
    pl = p.payload
    return Hit(score, pl["channel"], pl["start_ts"], pl["end_ts"], pl["chunk_path"], pl["thumb_path"], id=str(p.id))


_EXISTING: set[str] = set()


def _exists(q, coll: str) -> bool:
    """collection_exists, remembered once true (a round trip each time on a remote server)."""
    if coll not in _EXISTING and q.collection_exists(coll):
        _EXISTING.add(coll)
    return coll in _EXISTING


def _layer_search(vec, layer: str, limit: int, flt, text: str = "") -> list[Hit]:
    coll = index.collection()
    if layer in TEXT_LAYERS:
        from pipeline import textlayer
        coll = textlayer.collection()
        if layer == "kw":
            vec = textlayer.sparse_vector(text)
    with index.db() as q:
        if not _exists(q, coll):
            return []
        res = q.query_points(coll, query=vec, using=layer, limit=limit,
                             query_filter=flt, with_payload=HIT_FIELDS)
    return [_hit(p, p.score) for p in res.points]


def hybrid(vec, text: str, k: int, flt) -> list[Hit]:
    """Weighted cosine over audio/visual/text plus a small normalised keyword boost
    (keyword scores are BM25-like, not comparable to cosine, so they only nudge)."""
    h = cfg()["search"]["hybrid"]
    hits = late_fusion(vec, max(k, cfg()["search"]["fusion"]["depth"]), flt,
                       method="score", weights=h["weights"], query_text=text)
    kw = _layer_search(None, "kw", cfg()["search"]["fusion"]["depth"], flt, text=text)
    if kw and kw[0].score > 0:
        top = kw[0].score
        by_key = {x.key: x.score for x in kw}
        for x in hits:
            if x.key in by_key:
                x.parts["kw"] = by_key[x.key]
                x.score += h["kw_boost"] * by_key[x.key] / top
    return sorted(hits, key=lambda x: -x.score)[:k]


def late_fusion(vec, k: int, flt, method: str | None = None,
                weights: dict[str, float] | None = None, query_text: str = "") -> list[Hit]:
    f = cfg()["search"]["fusion"]
    method = method or f["method"]
    weights = weights or f["weights"]
    depth = max(k, f["depth"])
    per_layer = {layer: _layer_search(vec, layer, depth, flt, text=query_text) for layer in weights}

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
            m = merged.setdefault(h.key, Hit(0.0, h.channel, h.start_ts, h.end_ts, h.chunk_path, h.thumb_path, id=h.id))
            m.score += contrib[h.key]
            m.parts[layer] = h.score
    return sorted(merged.values(), key=lambda h: -h.score)[:k]


def semantic_search(query: str, layer: str = "late", k: int = 10,
                    window: tuple[float, float] | None = None, channel: str | None = None,
                    vector: list[float] | None = None, **fusion_kw) -> list[Hit]:
    flt = _filter(window, channel)
    if layer == "kw":
        return _layer_search(None, "kw", k, flt, text=query)
    vec = vector if vector is not None else embed_query_text(query)
    if layer == "late":
        return late_fusion(vec, k, flt, query_text=query, **fusion_kw)
    if layer == "hybrid":
        return hybrid(vec, query, k, flt)
    return _layer_search(vec, layer, k, flt, text=query)


def time_query(window: tuple[float, float], channel: str | None = None, limit: int = 1000) -> list[Hit]:
    with index.db() as q:
        pts, _ = q.scroll(index.collection(), scroll_filter=_filter(window, channel),
                          limit=limit, with_payload=True)
    return sorted((_hit(p) for p in pts), key=lambda h: h.start_ts)


def text_payloads(ids: list[str]) -> dict[str, dict]:
    """Text-layer payload (summary, on-screen text, transcript) for the given point IDs."""
    from pipeline import textlayer
    with index.db() as q:
        if not ids or not _exists(q, textlayer.collection()):
            return {}
        return {str(p.id): p.payload for p in q.retrieve(textlayer.collection(), ids, with_payload=True)}


def merge_intervals(hits: list[Hit], gap_sec: float = 5.0) -> list[Evidence]:
    """Merge hits that touch or overlap in source time into evidence intervals,
    ranked by the position of their best hit in `hits` (which keeps rerank order)."""
    pos = {h.key: i for i, h in enumerate(hits)}
    min_rr = cfg()["search"]["rerank"].get("merge_min_score", 7)

    def strong(h: Hit) -> bool:  # reranked hits only merge when both sides are clearly relevant
        return "rerank" not in h.parts or h.parts["rerank"] >= min_rr

    out: list[Evidence] = []
    for h in sorted(hits, key=lambda h: (h.channel, h.start_ts)):
        last = out[-1] if out else None
        if (last and last.channel == h.channel and h.start_ts <= last.end_ts + gap_sec
                and strong(h) and strong(last.hits[-1])):
            last.end_ts = max(last.end_ts, h.end_ts)
            last.score = max(last.score, h.score)
            last.hits.append(h)
        else:
            out.append(Evidence(h.channel, h.start_ts, h.end_ts, h.score, [h]))
    return sorted(out, key=lambda e: min(pos[h.key] for h in e.hits))


def rerank_hits(query: str, hits: list[Hit]) -> tuple[list[Hit], dict]:
    from search.rerank import rerank
    n = cfg()["search"]["rerank"]["top_n"]
    return rerank(query, hits, text_payloads([h.id for h in hits[:n]]))


def search(query: str = "", when: str = "", channel: str | None = None,
           layer: str = "hybrid", k: int = 10,
           rerank: bool | None = None) -> tuple[list[Hit], tuple[float, float] | None]:
    """One entry point for the three query kinds:
    meaning only, time only ("12 o'clock"), or both ("rain coverage yesterday evening").
    With rerank, the top `search.rerank.top_n` fused hits are re-scored before cutting to k."""
    window = parse_window(when) if when.strip() else None
    if query.strip():
        rerank = cfg()["search"]["rerank"]["enabled"] if rerank is None else rerank
        n = max(k, cfg()["search"]["rerank"]["top_n"]) if rerank else k
        hits = semantic_search(query, layer=layer, k=n, window=window, channel=channel)
        if rerank:
            hits, _ = rerank_hits(query, hits)
        return hits[:k], window
    if window:
        return time_query(window, channel), window
    return [], None
