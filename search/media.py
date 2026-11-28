"""Search by other media: an image, an audio clip or a short video clip.

The query file is normalised the same way chunks are, so query and documents
look alike to GE2:
- image -> one 640-px JPEG              -> `visual` layer
- audio -> first 30 s, mono 16 kHz MP3  -> `audio` layer
- video -> first 30 s through `preprocess()` (6 frames + MP3), searched on
  `visual` and `audio` separately and combined with the late-fusion weights
  ("where did this clip air?")
No rerank: the reranker needs a text query.
"""
from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path

from common import cfg, path
from pipeline.embed import embed_query_files
from pipeline.preprocess import _ff, preprocess
from search.search import Hit, _filter, _layer_search

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"}
AUDIO_EXT = {".mp3", ".wav", ".m4a", ".aac", ".ogg", ".opus", ".flac"}
VIDEO_EXT = {".mp4", ".mkv", ".mov", ".webm", ".ts", ".avi"}
MEDIA_EXT = sorted(e.lstrip(".") for e in IMAGE_EXT | AUDIO_EXT | VIDEO_EXT)
MAX_SEC = 30


def modality(src: Path) -> str:
    ext = src.suffix.lower()
    for kind, exts in (("image", IMAGE_EXT), ("audio", AUDIO_EXT), ("video", VIDEO_EXT)):
        if ext in exts:
            return kind
    raise ValueError(f"unsupported query file type {ext!r}; use one of {', '.join(MEDIA_EXT)}")


def save_upload(name: str, data: bytes) -> Path:
    """Store an uploaded query under <scratch>/queries/, named by content hash."""
    d = path("scratch") / "queries"
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{hashlib.sha1(data).hexdigest()[:16]}{Path(name).suffix.lower()}"
    if not p.exists():
        p.write_bytes(data)
    return p


@lru_cache(maxsize=64)  # UI reruns; query files are content-hash named
def query_vectors(src: Path) -> dict[str, list[float]]:
    """Per-layer query vectors for a media file: {'visual': ...} and/or {'audio': ...}."""
    kind = modality(src)
    pp = cfg()["preprocess"]
    work = path("scratch") / "queries" / f"{src.stem}_{hashlib.sha1(src.read_bytes()).hexdigest()[:8]}"
    work.mkdir(parents=True, exist_ok=True)

    if kind == "image":
        jpg = work / "image.jpg"
        if not jpg.exists():
            _ff(["-i", str(src), "-frames:v", "1", "-vf", f"scale={pp['frame_width']}:-2", "-q:v", "3", str(jpg)])
        return {"visual": embed_query_files([jpg], "image/jpeg")}

    if kind == "audio":
        mp3 = work / "audio.mp3"
        if not mp3.exists():
            _ff(["-i", str(src), "-t", str(MAX_SEC), "-vn", "-ac", "1", "-ar", str(pp["audio_rate"]),
                 "-b:a", pp["audio_bitrate"], str(mp3)])
        return {"audio": embed_query_files([mp3], "audio/mp3")}

    clip = work / f"clip{src.suffix.lower()}"
    if not clip.exists():
        _ff(["-i", str(src), "-t", str(MAX_SEC), "-c", "copy", str(clip)])
    prep = preprocess(clip, out=work)
    vecs = {"visual": embed_query_files(prep.frames, "image/jpeg")}
    if prep.audio is not None:
        vecs["audio"] = embed_query_files([prep.audio], "audio/mp3")
    return vecs


def media_search(src: Path, k: int = 10, window: tuple[float, float] | None = None,
                 channel: str | None = None, layer: str | None = None) -> tuple[list[Hit], list[str]]:
    """Returns (hits, layers used). `layer` ('visual' or 'audio') restricts a video
    query to one side; images and audio clips each have only one."""
    vecs = query_vectors(src)
    if layer:
        if layer not in vecs:
            raise ValueError(f"a {modality(src)} query has no {layer!r} vector (has {', '.join(vecs)})")
        vecs = {layer: vecs[layer]}
    flt = _filter(window, channel)
    if len(vecs) == 1:
        (name, vec), = vecs.items()
        return _layer_search(vec, name, k, flt), [name]

    f = cfg()["search"]["fusion"]
    depth = max(k, f["depth"])
    merged: dict[str, Hit] = {}
    for name, vec in vecs.items():
        w = f["weights"].get(name, 0.0)
        for h in _layer_search(vec, name, depth, flt):
            m = merged.setdefault(h.key, Hit(0.0, h.channel, h.start_ts, h.end_ts, h.chunk_path, h.thumb_path, id=h.id))
            m.score += w * h.score
            m.parts[name] = h.score
    return sorted(merged.values(), key=lambda h: -h.score)[:k], list(vecs)
