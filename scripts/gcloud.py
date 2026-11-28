"""The gcloud command line to call from Python.

On Windows `gcloud` is a .cmd, and running it from subprocess goes through
cmd.exe, which mangles "|", "," and "=" in arguments (regexes, --set-secrets).
So call the SDK's own Python on lib/gcloud.py directly when that's available.
"""
from __future__ import annotations

import os
import shutil
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def gcloud_cmd() -> list[str]:
    exe = shutil.which("gcloud.cmd") if os.name == "nt" else None
    if exe:
        sdk = Path(exe).resolve().parent.parent
        py = Path(os.environ.get("CLOUDSDK_PYTHON") or sdk / "platform" / "bundledpython" / "python.exe")
        if (sdk / "lib" / "gcloud.py").exists() and py.exists():
            return [str(py), "-S", str(sdk / "lib" / "gcloud.py")]
    exe = shutil.which("gcloud")
    if not exe:
        raise SystemExit("gcloud not found: install the Google Cloud SDK")
    return [exe]
