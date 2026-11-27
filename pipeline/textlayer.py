"""Text-artifact layer (PLAN §9a, docs/RESEARCH.md priority 1).

Per chunk, one Gemini Flash call on the clip (video + its audio track) returns:
  transcript_ta  Tamil transcript, verbatim
  onscreen_text  headline / ticker / caption text visible on screen
  summary_en     1-2 sentence English summary
  entities       names of people, places, organisations, cases (as spoken/shown)
cached at data/derived/<channel>/<chunk>/artifact.json.

It is indexed in a separate collection `scene_text` that shares point IDs and
payload with `scenes` (layered indexes joined on source time, as in the VideoDB
paper), with:
  text   dense GE2 embedding of the artifact (document prefix)
  kw     sparse keyword vector (words + Tamil char 4-grams), IDF-weighted by Qdrant,
         for exact names that dense vectors blur

    python -m pipeline.textlayer            # backfill every indexed chunk missing a text point
"""
from __future__ import annotations

import json
import logging
import re
import time
import zlib
from collections import Counter
from pathlib import Path

from google.genai import errors, types
from pydantic import BaseModel
from qdrant_client import models

from common import ROOT, cfg, path
from pipeline import index
from pipeline.embed import _embed, client

log = logging.getLogger("textlayer")

PROMPT = """This is a 30-second clip from a live Tamil TV news channel.
Return JSON with:
- transcript_ta: everything spoken, verbatim, in Tamil script (keep English words as spoken). Empty string if no speech.
- onscreen_text: all readable on-screen text (headlines, tickers, name captions), verbatim, separated by " | ".
- summary_en: 1-2 sentences in English: what is being reported, by whom, about whom/where.
- entities: names of people, places, organisations, cases, laws mentioned or shown, in the script they appear."""


class Artifact(BaseModel):
    transcript_ta: str
    onscreen_text: str
    summary_en: str
    entities: list[str]


# ---------- extraction ----------

def _artifact_path(chunk: Path) -> Path:
    return path("derived") / chunk.parent.name / chunk.stem / "artifact.json"


def extract(chunk: Path, force: bool = False) -> tuple[Artifact, dict]:
    """Returns (artifact, usage) and caches the result next to the other derived files."""
    out = _artifact_path(chunk)
    if out.exists() and not force:
        d = json.loads(out.read_text(encoding="utf-8"))
        return Artifact(**d["artifact"]), d.get("usage", {})

    tl = cfg()["text_layer"]
    for attempt in range(cfg()["embedding"]["max_retries"] + 1):
        try:
            res = client().models.generate_content(
                model=tl["model"],
                contents=[types.Content(parts=[
                    types.Part.from_bytes(data=chunk.read_bytes(), mime_type="video/mp4"),
                    types.Part.from_text(text=PROMPT),
                ])],
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=Artifact,
                    media_resolution=types.MediaResolution[tl["media_resolution"]],
                    thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel[tl["thinking_level"]]),
                    temperature=0,
                ),
            )
            break
        except errors.APIError as err:
            if err.code not in (429, 500, 502, 503, 504) or attempt == cfg()["embedding"]["max_retries"]:
                raise
            time.sleep(min(60, 2 ** attempt))

    art = res.parsed if isinstance(res.parsed, Artifact) else Artifact.model_validate_json(res.text)
    um = res.usage_metadata
    usage = {"model": tl["model"], "input_tokens": um.prompt_token_count,
             "output_tokens": um.candidates_token_count, "thinking_tokens": um.thoughts_token_count}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"artifact": art.model_dump(), "usage": usage}, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    return art, usage


def artifact_text(a: Artifact) -> str:
    return (f"{a.summary_en}\nOn screen: {a.onscreen_text}\nEntities: {', '.join(a.entities)}\n"
            f"Speech: {a.transcript_ta}")


# ---------- sparse keyword vector ----------

_WORD = re.compile(r"[஀-௿]+|[a-z0-9]+")


def keyword_tokens(text: str) -> list[str]:
    """Latin words lowercased; Tamil words plus their code-point 4-grams, because
    Tamil is agglutinative ("மதுரையில்" should still match "மதுரை")."""
    toks: list[str] = []
    for w in _WORD.findall(text.lower()):
        toks.append(w)
        if "஀" <= w[0] <= "௿" and len(w) > 4:
            toks += [w[i:i + 4] for i in range(len(w) - 3)]
    return toks


def sparse_vector(text: str) -> models.SparseVector:
    counts = Counter(zlib.crc32(t.encode()) & 0x7FFFFFFF for t in keyword_tokens(text))
    idx = sorted(counts)
    return models.SparseVector(indices=idx, values=[float(counts[i]) for i in idx])


# ---------- indexing ----------

def collection() -> str:
    return cfg()["text_layer"]["collection"]


def ensure_collection() -> None:
    with index.db() as q:
        if q.collection_exists(collection()):
            return
        q.create_collection(
            collection(),
            vectors_config={"text": models.VectorParams(size=cfg()["embedding"]["dims"],
                                                        distance=models.Distance.COSINE)},
            sparse_vectors_config={"kw": models.SparseVectorParams(modifier=models.Modifier.IDF)},
        )


def index_point(point) -> dict:
    """Extract + embed + upsert the text layer for one `scenes` point."""
    chunk = ROOT / point.payload["chunk_path"]
    art, usage = extract(chunk)
    doc = artifact_text(art)
    dense = _embed([types.Part.from_text(text=f"title: none | text: {doc}")])
    with index.db() as q:
        q.upsert(collection(), points=[models.PointStruct(
            id=point.id,
            vector={"text": dense, "kw": sparse_vector(doc)},
            payload={**point.payload, "summary_en": art.summary_en, "onscreen_text": art.onscreen_text,
                     "entities": art.entities, "transcript_ta": art.transcript_ta,
                     "text_model": usage.get("model")},
        )])
    return usage


def index_chunk(chunk: Path) -> dict:
    """Text layer for a chunk already in `scenes` (used by the live worker)."""
    ensure_collection()
    with index.db() as q:
        pts = q.retrieve(index.collection(), [index.point_id(chunk.parent.name, chunk.stem)], with_payload=True)
    if not pts:
        raise LookupError(f"{chunk} is not in {index.collection()}")
    return index_point(pts[0])


def missing_points() -> list:
    with index.db() as q:
        pts, _ = q.scroll(index.collection(), limit=100000, with_payload=True)
        have: set[str] = set()
        if q.collection_exists(collection()):
            tp, _ = q.scroll(collection(), limit=100000, with_payload=False)
            have = {str(p.id) for p in tp}
    return sorted((p for p in pts if str(p.id) not in have), key=lambda p: p.payload["start_ts"])


def backfill() -> None:
    ensure_collection()
    todo = missing_points()
    log.info("%d chunks need a text layer", len(todo))
    tot_in = tot_out = 0
    for i, p in enumerate(todo, 1):
        try:
            u = index_point(p)
            tot_in += u.get("input_tokens") or 0
            tot_out += (u.get("output_tokens") or 0) + (u.get("thinking_tokens") or 0)
            log.info("[%d/%d] %s  in=%s out=%s", i, len(todo), Path(p.payload["chunk_path"]).name,
                     u.get("input_tokens"), u.get("output_tokens"))
        except Exception:  # noqa: BLE001
            log.exception("text layer failed for %s", p.payload["chunk_path"])
    if todo:
        log.info("tokens this run: input=%d output+thinking=%d (avg in/chunk=%d)",
                 tot_in, tot_out, tot_in // max(1, len(todo)))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    for noisy in ("httpx", "httpx2", "google_genai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    backfill()


if __name__ == "__main__":
    main()
