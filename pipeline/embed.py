"""Gemini Embedding 2 calls: fused / visual / audio per chunk, plus query embedding.

The API ignores the audio track inside a video file, so frames (JPEG) and audio
(MP3) are sent as separate parts. Parts inside ONE Content aggregate into ONE
vector; that is what makes `fused`.
"""
from __future__ import annotations

import logging
import random
import time
from pathlib import Path

from google import genai
from google.genai import errors, types

from common import api_key, cfg
from pipeline.preprocess import Prepared

log = logging.getLogger("embed")
_client: genai.Client | None = None
_last_call = 0.0


def client() -> genai.Client:
    global _client
    if _client is None:
        _client = genai.Client(api_key=api_key())
    return _client


def _embed(parts: list[types.Part]) -> list[float]:
    """One embed_content call -> one vector, with throttle + exponential backoff."""
    global _last_call
    e = cfg()["embedding"]
    for attempt in range(e["max_retries"] + 1):
        wait = e["min_interval_sec"] - (time.time() - _last_call)
        if wait > 0:
            time.sleep(wait)
        _last_call = time.time()
        try:
            res = client().models.embed_content(
                model=e["model"],
                contents=[types.Content(parts=parts)],
                config=types.EmbedContentConfig(output_dimensionality=e["dims"]),
            )
            if len(res.embeddings) != 1:
                raise RuntimeError(f"expected 1 embedding, got {len(res.embeddings)}")
            return list(res.embeddings[0].values)
        except errors.APIError as err:
            retryable = err.code in (429, 500, 502, 503, 504)
            if not retryable or attempt == e["max_retries"]:
                raise
            sleep = min(60, 2 ** attempt) + random.random()
            log.warning("embed %s (attempt %d); backing off %.1f s", err.code, attempt + 1, sleep)
            time.sleep(sleep)
    raise AssertionError("unreachable")


def _file_part(p: Path, mime: str) -> types.Part:
    return types.Part.from_bytes(data=p.read_bytes(), mime_type=mime)


def embed_chunk(prep: Prepared) -> dict[str, list[float]]:
    frames = [_file_part(f, "image/jpeg") for f in prep.frames]
    out = {"visual": _embed(frames)}
    if prep.audio is not None:
        audio = _file_part(prep.audio, "audio/mp3")
        out["audio"] = _embed([audio])
        out["fused"] = _embed([*frames, audio])
    else:
        out["fused"] = out["visual"]
    return out


def embed_query_text(text: str) -> list[float]:
    return _embed([types.Part.from_text(text=cfg()["embedding"]["query_prefix"] + text)])


def embed_query_files(paths: list[Path], mime: str) -> list[float]:
    """Image/audio query (search by other media). Several files aggregate into one
    vector, the same way a chunk's 6 frames make its `visual` vector."""
    return _embed([_file_part(p, mime) for p in paths])
