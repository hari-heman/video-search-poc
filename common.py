"""Shared config loading and small helpers."""
from __future__ import annotations

import os
import re
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from zoneinfo import ZoneInfo

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

CHUNK_NAME_RE = re.compile(r"(\d{8}_\d{6})")


@lru_cache(maxsize=1)
def cfg() -> dict:
    with open(ROOT / "config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def path(key: str) -> Path:
    """A configured data path. VSP_<KEY> in the environment overrides it (e.g. VSP_SCRATCH=/tmp/vsp
    on Cloud Run, where data/ is a GCS bucket mount)."""
    p = Path(os.environ.get(f"VSP_{key.upper()}") or cfg()["paths"][key])
    return p if p.is_absolute() else ROOT / p


def api_key() -> str:
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise SystemExit("GEMINI_API_KEY missing: put it in video-search-poc/.env")
    return key


def chunk_start_ts(chunk: Path) -> float:
    """Chunk files are named by ffmpeg -strftime in *local* time (YYYYMMDD_HHMMSS).

    We interpret that as the machine's local timezone and return a UTC epoch.
    """
    m = CHUNK_NAME_RE.search(chunk.stem)
    if not m:
        raise ValueError(f"unexpected chunk name: {chunk.name}")
    naive = datetime.strptime(m.group(1), "%Y%m%d_%H%M%S")
    return naive.astimezone().timestamp()  # naive -> local tz -> epoch


def fmt_ts(ts: float) -> str:
    tz = ZoneInfo(cfg().get("display_tz", "Asia/Kolkata"))
    return datetime.fromtimestamp(ts, tz).strftime("%Y-%m-%d %H:%M:%S %Z")


def utc_now() -> float:
    return datetime.now(timezone.utc).timestamp()
