"""Chunks folder -> preprocess -> embed -> upsert.

    python -m pipeline.worker --once   # ingest every finished chunk, then exit
    python -m pipeline.worker          # keep watching for new chunks (live)

The newest .mp4 in a channel folder is still being written by ffmpeg, so in
watch mode a chunk is only ingested once a newer one appears.
"""
from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

from common import chunk_start_ts, fmt_ts, path, ROOT
from pipeline import index
from pipeline.embed import embed_chunk
from pipeline.preprocess import preprocess

log = logging.getLogger("worker")


def _rel(p: Path) -> str:
    try:
        return str(p.relative_to(ROOT))
    except ValueError:
        return str(p)


def ingest_chunk(chunk: Path) -> bool:
    channel = chunk.parent.name
    start = chunk_start_ts(chunk)
    if index.exists(channel, start):
        return False
    prep = preprocess(chunk)
    vectors = embed_chunk(prep)
    index.upsert(channel, start, start + prep.duration, vectors, _rel(chunk), _rel(prep.thumb))
    log.info("indexed %s/%s (%s, %.1f s, layers=%s)", channel, chunk.name, fmt_ts(start),
             prep.duration, ",".join(vectors))
    return True


def finished_chunks(include_newest: bool) -> list[Path]:
    out: list[Path] = []
    root = path("chunks")
    for ch_dir in sorted(p for p in root.glob("*") if p.is_dir()):
        files = sorted(ch_dir.glob("*.mp4"))
        out += files if include_newest else files[:-1]
    return out


def run(once: bool, poll_sec: float = 5.0) -> None:
    index.ensure_collection()
    while True:
        for chunk in finished_chunks(include_newest=once):
            try:
                ingest_chunk(chunk)
            except Exception:  # noqa: BLE001  keep the live loop alive
                log.exception("failed on %s", chunk)
        if once:
            return
        time.sleep(poll_sec)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true", help="ingest all chunks (incl. newest) and exit")
    run(ap.parse_args().once)


if __name__ == "__main__":
    main()
