"""Chunks folder -> preprocess -> embed -> upsert.

    python -m pipeline.worker --once   # ingest every chunk on disk, then exit
    python -m pipeline.worker          # keep watching for new chunks (live)

The newest .mp4 in a channel folder is still being written by ffmpeg, so in
watch mode a chunk is only ingested once a newer one appears.

Source time: ffmpeg names chunks when it *opens* them, and at startup it pulls
the HLS buffer faster than real time, so names run ahead of the broadcast.
After catch-up, a chunk's last write (mtime) tracks the live edge, so we use
end_ts = mtime and start_ts = mtime - duration.
"""
from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

from common import ROOT, cfg, fmt_ts, path
from pipeline import index
from pipeline.embed import embed_chunk
from pipeline.preprocess import preprocess

log = logging.getLogger("worker")


def _rel(p: Path) -> str:
    try:
        return p.relative_to(ROOT).as_posix()
    except ValueError:
        return str(p)


def source_times(chunk: Path, duration: float) -> tuple[float, float]:
    end = chunk.stat().st_mtime
    return end - duration, end


def ingest_chunk(chunk: Path) -> None:
    channel = chunk.parent.name
    prep = preprocess(chunk)
    start, end = source_times(chunk, prep.duration)
    vectors = embed_chunk(prep)
    index.upsert(channel, chunk.stem, start, end, vectors, _rel(chunk), _rel(prep.thumb))
    log.info("indexed %s/%s (%s, %.1f s)", channel, chunk.name, fmt_ts(start), prep.duration)
    if cfg().get("text_layer", {}).get("enabled"):
        from pipeline import textlayer
        try:
            textlayer.index_chunk(chunk)
        except Exception:  # noqa: BLE001  scenes point is in; `python -m pipeline.textlayer` backfills
            log.exception("text layer failed for %s", chunk.name)


def finished_chunks(include_newest: bool = False, idle_sec: float = 60.0) -> list[Path]:
    """All chunks except one ffmpeg may still be writing: the newest file in a
    channel folder counts as finished only if include_newest, or if it hasn't
    been written to for idle_sec (recording stopped)."""
    out: list[Path] = []
    for ch_dir in sorted(p for p in path("chunks").glob("*") if p.is_dir()):
        files = sorted(ch_dir.glob("*.mp4"))
        if files and not include_newest and time.time() - files[-1].stat().st_mtime < idle_sec:
            files = files[:-1]
        out += files
    return out


def run(once: bool, poll_sec: float = 5.0) -> None:
    index.ensure_collection()
    done = index.indexed_ids()
    while True:
        for chunk in finished_chunks():
            pid = index.point_id(chunk.parent.name, chunk.stem)
            if pid in done:
                continue
            try:
                ingest_chunk(chunk)
                done.add(pid)
            except Exception:  # noqa: BLE001  keep the live loop alive
                log.exception("failed on %s", chunk)
        if once:
            return
        time.sleep(poll_sec)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpx2").setLevel(logging.WARNING)
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true", help="ingest all finished chunks and exit")
    run(ap.parse_args().once)


if __name__ == "__main__":
    main()
