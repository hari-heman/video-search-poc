"""Per-chunk preprocessing: N keyframes (JPEG), mono MP3 audio, thumbnail."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from common import cfg, path

FFMPEG = os.environ.get("FFMPEG_BIN", "ffmpeg")
FFPROBE = os.environ.get("FFPROBE_BIN", "ffprobe")


@dataclass
class Prepared:
    chunk: Path
    duration: float
    frames: list[Path]
    audio: Path | None
    thumb: Path


def probe(chunk: Path) -> tuple[float, bool]:
    out = subprocess.run(
        [FFPROBE, "-v", "error", "-show_entries", "format=duration:stream=codec_type",
         "-of", "json", str(chunk)],
        capture_output=True, text=True, check=True,
    ).stdout
    info = json.loads(out)
    has_audio = any(s.get("codec_type") == "audio" for s in info.get("streams", []))
    return float(info["format"]["duration"]), has_audio


def _ff(args: list[str]) -> None:
    subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-y", *args], check=True)


def preprocess(chunk: Path, force: bool = False, out: Path | None = None) -> Prepared:
    """Frames, audio and thumb go to `out` (default derived/<channel>/<stem>/)."""
    p = cfg()["preprocess"]
    n = p["frames_per_chunk"]
    out = out or path("derived") / chunk.parent.name / chunk.stem
    frames_dir = out / "frames"
    audio = out / "audio.mp3"
    thumb = out / "thumb.jpg"

    duration, has_audio = probe(chunk)
    frames = [frames_dir / f"f{i:02d}.jpg" for i in range(n)]

    if force or not all(f.exists() for f in frames):
        frames_dir.mkdir(parents=True, exist_ok=True)
        for i, f in enumerate(frames):
            t = (i + 0.5) * duration / n  # evenly spaced, centred in each slice
            _ff(["-ss", f"{t:.2f}", "-i", str(chunk), "-frames:v", "1",
                 "-vf", f"scale={p['frame_width']}:-2", "-q:v", "3", str(f)])

    if has_audio and (force or not audio.exists()):
        _ff(["-i", str(chunk), "-vn", "-ac", "1", "-ar", str(p["audio_rate"]),
             "-b:a", p["audio_bitrate"], str(audio)])

    if force or not thumb.exists():
        shutil.copyfile(frames[n // 2], thumb)

    return Prepared(chunk, duration, frames, audio if has_audio else None, thumb)
