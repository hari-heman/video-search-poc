"""Push the local index and media to the cloud demo (run on the capture PC).

1. Media: `gcloud storage rsync` of data/ to the demo bucket: chunk videos and
   thumbnails only (frames, audio, query uploads and generated clips stay local).
2. Qdrant: copies every point of `scenes` and `scene_text` that the cloud cluster
   doesn't have yet from local mode to Qdrant Cloud (QDRANT_CLOUD_URL and
   QDRANT_CLOUD_API_KEY in .env), creating the collections with the same vector
   config and payload indexes on first run.

    python -m scripts.sync_cloud [--all] [--no-media] [--loop 300]

Media goes first, and only points whose files existed when the rsync started are
pushed, so the app never lists a chunk whose video isn't in the bucket.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

from qdrant_client import QdrantClient, models

from common import ROOT, cfg
from pipeline import index
from scripts.gcloud import gcloud_cmd

COLLECTIONS = (cfg()["qdrant"]["collection"], cfg()["text_layer"]["collection"])
INDEXED = {"start_ts": models.PayloadSchemaType.FLOAT, "end_ts": models.PayloadSchemaType.FLOAT,
           "channel": models.PayloadSchemaType.KEYWORD}
# Matched against the relative path, which uses backslashes on Windows; passed as
# rsync's comma-separated regex list.
MEDIA_EXCLUDE = (r".*[/\\]frames[/\\].*", r".*audio\.mp3$", r"derived[/\\]queries[/\\].*",
                 r"derived[/\\]clips[/\\].*", r".*\.txt$")


def cloud() -> QdrantClient:
    url, key = os.environ.get("QDRANT_CLOUD_URL"), os.environ.get("QDRANT_CLOUD_API_KEY")
    if not url or not key:
        raise SystemExit("Set QDRANT_CLOUD_URL and QDRANT_CLOUD_API_KEY in .env")
    return QdrantClient(url=url, api_key=key, timeout=60)


def local_points(name: str, have: set[str], everything: bool) -> tuple[models.CollectionInfo | None, list]:
    os.environ.pop("QDRANT_URL", None)  # always read the local store here
    with index.db() as q:
        if not q.collection_exists(name):
            return None, []
        info, pts, offset = q.get_collection(name), [], None
        while True:
            batch, offset = q.scroll(name, limit=256, offset=offset, with_payload=True, with_vectors=True)
            pts += [p for p in batch if everything or str(p.id) not in have]
            if offset is None:
                return info, pts


def cloud_ids(c: QdrantClient, name: str) -> set[str]:
    if not c.collection_exists(name):
        return set()
    out, offset = set(), None
    while True:
        batch, offset = c.scroll(name, limit=1000, offset=offset, with_payload=False, with_vectors=False)
        out.update(str(p.id) for p in batch)
        if offset is None:
            return out


def media_uploaded(payload: dict, since: float | None) -> bool:
    """True when the point's video and thumbnail existed when the media rsync started,
    so the rsync uploaded them. Points indexed during the rsync wait for the next run."""
    if since is None:
        return True
    for key in ("chunk_path", "thumb_path"):
        rel = (payload or {}).get(key)
        if rel and not ((f := ROOT / rel).exists() and f.stat().st_mtime < since):
            return False
    return True


def sync_qdrant(everything: bool, media_since: float | None = None) -> None:
    c = cloud()
    for name in COLLECTIONS:
        info, pts = local_points(name, cloud_ids(c, name), everything)
        if info is None:
            continue
        held = [p for p in pts if not media_uploaded(p.payload, media_since)]
        if held:
            print(f"{name}: holding {len(held)} points until their media is uploaded")
            pts = [p for p in pts if media_uploaded(p.payload, media_since)]
        if not c.collection_exists(name):
            c.create_collection(name, vectors_config=info.config.params.vectors,
                                sparse_vectors_config=info.config.params.sparse_vectors)
            for field, kind in INDEXED.items():
                c.create_payload_index(name, field, kind)
            print(f"created {name} on the cloud cluster")
        for i in range(0, len(pts), 64):
            c.upsert(name, points=[models.PointStruct(id=p.id, vector=p.vector, payload=p.payload)
                                   for p in pts[i:i + 64]])
        print(f"{name}: +{len(pts)} points, {c.count(name).count} in the cloud")
    c.close()


def sync_media() -> None:
    d = cfg()["deploy"]
    subprocess.run([*gcloud_cmd(), "storage", "rsync", "-r", str(ROOT / "data"), f"gs://{d['bucket']}",
                    f"--exclude={','.join(MEDIA_EXCLUDE)}", f"--project={d['project']}"], check=True)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="re-upload every point, not only missing ones")
    ap.add_argument("--no-media", action="store_true")
    ap.add_argument("--loop", type=int, metavar="SEC", help="repeat every SEC seconds")
    a = ap.parse_args()
    while True:
        since = None
        if not a.no_media:
            since = time.time()
            sync_media()
        sync_qdrant(a.all, since)
        if not a.loop:
            return
        time.sleep(a.loop)


if __name__ == "__main__":
    main()
