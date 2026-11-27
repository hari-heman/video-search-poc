"""Qdrant local-mode collection `scenes` with named vectors fused/visual/audio."""
from __future__ import annotations

import uuid
from functools import lru_cache
from pathlib import Path

from qdrant_client import QdrantClient, models

from common import ROOT, cfg

LAYERS = ("fused", "visual", "audio")


@lru_cache(maxsize=1)
def qdrant() -> QdrantClient:
    p = Path(cfg()["qdrant"]["path"])
    return QdrantClient(path=str(p if p.is_absolute() else ROOT / p))


def collection() -> str:
    return cfg()["qdrant"]["collection"]


def ensure_collection(layers: tuple[str, ...] = LAYERS) -> None:
    q, name, dims = qdrant(), collection(), cfg()["embedding"]["dims"]
    if not q.collection_exists(name):
        q.create_collection(
            name,
            vectors_config={
                layer: models.VectorParams(size=dims, distance=models.Distance.COSINE)
                for layer in layers
            },
        )
        # Local mode ignores payload indexes (filters still work); kept for server parity.
        q.create_payload_index(name, "start_ts", models.PayloadSchemaType.FLOAT)
        q.create_payload_index(name, "channel", models.PayloadSchemaType.KEYWORD)


def point_id(channel: str, start_ts: float) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{channel}:{int(start_ts)}"))


def upsert(channel: str, start_ts: float, end_ts: float, vectors: dict[str, list[float]],
           chunk_path: str, thumb_path: str) -> None:
    e, p = cfg()["embedding"], cfg()["preprocess"]
    qdrant().upsert(collection(), points=[models.PointStruct(
        id=point_id(channel, start_ts),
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


def exists(channel: str, start_ts: float) -> bool:
    return bool(qdrant().retrieve(collection(), [point_id(channel, start_ts)]))
