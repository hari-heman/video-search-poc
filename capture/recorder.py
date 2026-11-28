"""Record a live stream into fixed-length .mp4 chunks named by wall-clock start.

    python -m capture.recorder                 # run forever
    python -m capture.recorder --duration 300  # ~10 x 30 s chunks, then stop

yt-dlp resolves the HLS URL; ffmpeg segments it with no re-encoding. The URL is
re-resolved on a timer (YouTube HLS URLs expire after ~6 h) and whenever ffmpeg
exits early (stream drop). Gaps are logged.
"""
from __future__ import annotations

import argparse
import logging
import os
import subprocess
import time

import yt_dlp

from common import cfg, path
from pipeline.preprocess import probe

log = logging.getLogger("recorder")
FFMPEG = os.environ.get("FFMPEG_BIN", "ffmpeg")


def resolve_hls(url: str, fmt: str) -> list[str]:
    """Return 1 muxed URL, or [video_url, audio_url] when YouTube only offers
    separate streams (the case without a JS runtime installed for yt-dlp)."""
    if ".m3u8" in url:
        return [url]
    with yt_dlp.YoutubeDL({"format": fmt, "quiet": True, "no_warnings": True}) as ydl:
        info = ydl.extract_info(url, download=False)
    if not info.get("is_live"):
        log.warning("source does not report is_live=True; recording anyway")
    if info.get("requested_formats"):
        return [f["url"] for f in info["requested_formats"]]
    return [info["url"]]


def ffmpeg_cmd(urls: list[str], out_dir, chunk_sec: int, seconds: float | None) -> list[str]:
    cmd = [FFMPEG, "-hide_banner", "-loglevel", "warning", "-nostdin", "-y"]
    for u in urls:
        cmd += ["-i", u]
    if seconds:
        cmd += ["-t", str(int(seconds))]
    audio_in = 1 if len(urls) > 1 else 0
    cmd += [
        "-map", "0:v:0?", "-map", f"{audio_in}:a:0?",
        "-c", "copy", "-bsf:a", "aac_adtstoasc",
        "-f", "segment", "-segment_time", str(chunk_sec),
        "-reset_timestamps", "1", "-segment_format", "mp4",
        "-strftime", "1", str(out_dir / "%Y%m%d_%H%M%S.mp4"),
    ]
    return cmd


def record(duration: float | None = None) -> None:
    c = cfg()
    ch = c["channel"]
    out_dir = path("chunks") / ch["name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    chunk_sec = c["capture"]["chunk_sec"]
    refresh = c["capture"]["url_refresh_sec"]
    deadline = time.time() + duration if duration else None

    while True:
        remaining = (deadline - time.time()) if deadline else None
        if remaining is not None and remaining < chunk_sec:
            break  # don't reconnect just to write a stub chunk
        try:
            hls = resolve_hls(ch["url"], ch["ytdlp_format"])
        except Exception as e:  # noqa: BLE001
            log.error("resolve failed: %s; retrying in 30 s", e)
            time.sleep(30)
            continue

        run_for = min(x for x in (remaining, refresh) if x is not None)
        log.info("recording %s -> %s for up to %.0f s", ch["name"], out_dir, run_for)
        started = time.time()
        proc = subprocess.Popen(ffmpeg_cmd(hls, out_dir, chunk_sec, run_for))
        lost = watch_audio(proc, out_dir, started)
        ran = time.time() - started
        if lost:
            log.warning("audio stream lost after %.0f s; reconnecting", ran)
        elif ran < run_for - 5:
            log.warning("ffmpeg exited early (code %s) after %.0f s; gap begins, reconnecting",
                        proc.returncode, ran)
            time.sleep(5)


def watch_audio(proc: subprocess.Popen, out_dir, started: float, misses: int = 2) -> bool:
    """Wait for ffmpeg. With separate video and audio inputs the audio map is
    optional, so if only the audio connection drops ffmpeg keeps writing silent,
    video-only chunks. Stop it (so the loop reconnects) once `misses` finished
    chunks in a row have no audio. Returns True if it did."""
    seen: set[str] = set()
    silent = 0
    while proc.poll() is None:
        time.sleep(10)
        done = sorted(p for p in out_dir.glob("*.mp4") if p.stat().st_mtime >= started)[:-1]  # last is open
        for p in done:
            if p.name in seen or p.stat().st_size == 0:
                continue
            seen.add(p.name)
            try:
                silent = 0 if probe(p)[1] else silent + 1
            except Exception:  # noqa: BLE001
                continue
            if silent >= misses:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                return True
    return False


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--duration", type=float, help="stop after this many seconds")
    record(ap.parse_args().duration)


if __name__ == "__main__":
    main()
