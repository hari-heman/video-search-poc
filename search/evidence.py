"""Turn an evidence interval (one or more adjacent chunks) into one playable file."""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

from common import ROOT, path
from search.search import Evidence

FFMPEG = os.environ.get("FFMPEG_BIN", "ffmpeg")


def clip_for(ev: Evidence) -> Path:
    chunks = [ROOT / h.chunk_path for h in sorted(ev.hits, key=lambda h: h.start_ts)]
    if len(chunks) == 1:
        return chunks[0]
    out = path("scratch") / "clips" / f"{ev.channel}_{chunks[0].stem}_{chunks[-1].stem}.mp4"
    if out.exists():
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    listing = out.with_suffix(".txt")
    listing.write_text("".join(f"file '{c.as_posix()}'\n" for c in chunks), encoding="utf-8")
    subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0",
                    "-i", str(listing), "-c", "copy", "-movflags", "+faststart", str(out)], check=True)
    listing.unlink(missing_ok=True)
    return out
