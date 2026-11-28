"""Deploy the search UI to Cloud Run (idempotent; re-run to ship a new version).

Needs `gcloud auth login` first, and in .env: GEMINI_API_KEY, QDRANT_CLOUD_URL,
QDRANT_CLOUD_API_KEY. APP_PASSWORD (the demo's shared password) is generated
into .env on the first run if missing.

    python -m scripts.deploy [--update-secrets]

Steps: enable APIs -> media bucket -> Secret Manager secrets -> IAM for the
runtime service account -> `gcloud run deploy --source .` (Cloud Build builds the
Dockerfile; .gcloudignore keeps .env, data/ and qdrant_data/ out of the upload).
Push media and vectors with `python -m scripts.sync_cloud`.
"""
from __future__ import annotations

import argparse
import os
import secrets
import subprocess
import sys

from common import ROOT, cfg
from scripts.gcloud import gcloud_cmd

SECRETS = {"GEMINI_API_KEY": "vsp-gemini-api-key", "QDRANT_API_KEY": "vsp-qdrant-api-key",
           "APP_PASSWORD": "vsp-app-password"}
SOURCE_ENV = {"GEMINI_API_KEY": "GEMINI_API_KEY", "QDRANT_API_KEY": "QDRANT_CLOUD_API_KEY",
              "APP_PASSWORD": "APP_PASSWORD"}


def g(*args: str, data: str | None = None, check: bool = True, quiet: bool = False) -> subprocess.CompletedProcess:
    d = cfg()["deploy"]
    cmd = [*gcloud_cmd(), *args, f"--project={d['project']}"]
    if not quiet:
        print(">", " ".join(args[:4]), "...")
    return subprocess.run(cmd, input=data.encode() if data is not None else None, check=check,
                          capture_output=quiet)


def ensure_password() -> None:
    if os.environ.get("APP_PASSWORD"):
        return
    pw = secrets.token_urlsafe(12)
    with open(ROOT / ".env", "a", encoding="utf-8") as f:
        f.write(f"\nAPP_PASSWORD={pw}\n")
    os.environ["APP_PASSWORD"] = pw
    print("generated APP_PASSWORD into .env")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--update-secrets", action="store_true", help="add new versions from .env")
    a = ap.parse_args()
    d = cfg()["deploy"]
    ensure_password()
    missing = [v for v in SOURCE_ENV.values() if not os.environ.get(v)]
    if missing or not os.environ.get("QDRANT_CLOUD_URL"):
        raise SystemExit(f"missing in .env: {', '.join(missing + ['QDRANT_CLOUD_URL'] * (not os.environ.get('QDRANT_CLOUD_URL')))}")

    g("services", "enable", "run.googleapis.com", "cloudbuild.googleapis.com",
      "artifactregistry.googleapis.com", "secretmanager.googleapis.com", "storage.googleapis.com")

    if g("storage", "buckets", "describe", f"gs://{d['bucket']}", check=False, quiet=True).returncode:
        g("storage", "buckets", "create", f"gs://{d['bucket']}", f"--location={d['region']}",
          "--uniform-bucket-level-access", "--public-access-prevention")

    for env, name in SECRETS.items():
        value = os.environ[SOURCE_ENV[env]]
        if g("secrets", "describe", name, check=False, quiet=True).returncode:
            g("secrets", "create", name, "--replication-policy=automatic", "--data-file=-", data=value)
        elif a.update_secrets:
            g("secrets", "versions", "add", name, "--data-file=-", data=value)

    number = g("projects", "describe", d["project"], "--format=value(projectNumber)",
               quiet=True).stdout.decode().strip()
    sa = f"{number}-compute@developer.gserviceaccount.com"
    for name in SECRETS.values():
        g("secrets", "add-iam-policy-binding", name, f"--member=serviceAccount:{sa}",
          "--role=roles/secretmanager.secretAccessor", "--condition=None", quiet=True)
    g("storage", "buckets", "add-iam-policy-binding", f"gs://{d['bucket']}",
      f"--member=serviceAccount:{sa}", "--role=roles/storage.objectAdmin", quiet=True)

    os.chdir(ROOT)
    g("run", "deploy", d["service"], "--source=.", f"--region={d['region']}",
      "--execution-environment=gen2", "--allow-unauthenticated", "--session-affinity",
      f"--memory={d.get('memory', '2Gi')}", "--cpu=1", # One warm instance: no 10-20 s cold start when someone opens the demo.
      "--min-instances=1",
      # Streamlit keeps media (thumbnails, clips) in one process's memory, so a
      # second instance answers 404 for the first one's media: run exactly one.
      "--max-instances=1",
      "--timeout=3600", "--concurrency=20",
      f"--add-volume=name=data,type=cloud-storage,bucket={d['bucket']}",
      "--add-volume-mount=volume=data,mount-path=/app/data",
      f"--set-env-vars=QDRANT_URL={os.environ['QDRANT_CLOUD_URL']}",
      "--set-secrets=" + ",".join(f"{env}={name}:latest" for env, name in SECRETS.items()))
    print("\npassword for the demo: APP_PASSWORD in .env")


if __name__ == "__main__":
    main()
