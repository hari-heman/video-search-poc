"""Qdrant local-mode collection `scenes` with named vectors fused/visual/audio.

Local mode takes an exclusive lock on the storage folder, so the worker and the
UI can't both hold a client. Every operation goes through `db()`, which opens
the client, does the work and closes it, retrying while the other process holds
the lock. Fine at POC scale (thousands of points); the same code works against
a Qdrant server by setting qdrant.url in config.yaml.
"""
from __future__ import annotations

import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from qdrant_client import QdrantClient, models

from common import ROOT, cfg

LAYERS = ("fused", "visual", "audio")


def _storage() -> str:
    p = Path(cfg()["qdrant"]["path"])
    return str(p if p.is_absolute() else ROOT / p)


@contextmanager
def db(timeout_sec: float = 60.0) -> Iterator[QdrantClient]:
    url = cfg()["qdrant"].get("url")
    if url:
        c = QdrantClient(url=url)
    else:
        deadline = time.time() + timeout_sec
        while True:
            try:
                c = QdrantClient(path=_storage())
                break
            except RuntimeError as e:
                if "already accessed" not in str(e) or time.time() > deadline:
                    raise
                time.sleep(0.3)
    try:
        yield c
    finally:
        c.close()


def collection() -> str:
    return cfg()["qdrant"]["collection"]


def ensure_collection(layers: tuple[str, ...] = LAYERS) -> None:
    name, dims = collection(), cfg()["embedding"]["dims"]
    with db() as q:
        if q.collection_exists(name):
            return
        q.create_collection(name, vectors_config={
            layer: models.VectorParams(size=dims, distance=models.Distance.COSINE) for layer in layers
        })
        if cfg()["qdrant"].get("url"):  # payload indexes are a no-op in local mode
            q.create_payload_index(name, "start_ts", models.PayloadSchemaType.FLOAT)
            q.create_payload_index(name, "channel", models.PayloadSchemaType.KEYWORD)


def point_id(channel: str, chunk_name: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{channel}:{chunk_name}"))


def upsert(channel: str, chunk_name: str, start_ts: float, end_ts: float,
           vectors: dict[str, list[float]], chunk_path: str, thumb_path: str) -> None:
    e, p = cfg()["embedding"], cfg()["preprocess"]
    with db() as q:
        q.upsert(collection(), points=[models.PointStruct(
            id=point_id(channel, chunk_name),
            vector=vectors,
            payload={
                "channel": channel,
                "start_ts": start_ts,
                "end_ts": end_ts,
                "chunk_path": chunk_path,
                "thumb_path": thumb_path,
                "model": e["model"],
                "dims": e["dims"],
                "sampling": f"{p['frames_per_chunk']} keyframes + mono mp3 {p['audio_bitrate']}",
            },
        )])


def indexed_ids() -> set[str]:
    out: set[str] = set()
    with db() as q:
        if not q.collection_exists(collection()):
            return out
        offset = None
        while True:
            pts, offset = q.scroll(collection(), limit=1000, offset=offset,
                                   with_payload=False, with_vectors=False)
            out.update(str(p.id) for p in pts)
            if offset is None:
                return out


def count() -> int:
    with db() as q:
        return q.count(collection()).count
