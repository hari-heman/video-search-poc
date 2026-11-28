# video-search-poc

Semantic + time search over a recorded live Tamil news stream, using Gemini Embedding 2
(multimodal, no transcription) and Qdrant local mode. Full plan: [PLAN.md](PLAN.md).

## Setup (Windows, PowerShell)

```powershell
winget install Python.Python.3.12 Gyan.FFmpeg yt-dlp.yt-dlp
python -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env   # then set GEMINI_API_KEY
```

All commands run from the repo root.

## Spike (Fri 27 Nov): is Tamil speech retrievable via audio?

```powershell
python -m spike.run_spike --record 300          # record ~10 chunks, embed, query
python -m spike.describe_chunks > spike\descriptions.md   # ground truth per chunk
# edit spike\queries.txt: "<query> | <expected chunk stem>", then:
python -m spike.run_spike
```

## Pieces

| Command | What |
|---|---|
| `python -m capture.recorder [--duration S]` | yt-dlp + ffmpeg 30 s chunks → `data/chunks/<channel>/` |
| `python -m pipeline.worker [--once]` | live: preprocess → embed (fused/visual/audio) → Qdrant |
| `python -m search.cli "query" --when "12 o'clock" [--layer late]` | CLI search (meaning, time, or both) |
| `python -m search.cli --file clip.mp4` | search by an image, audio or video clip (`search/media.py`) |
| `python -m search.ask "question" [--when "3:00 pm"] [--video]` | grounded answer citing clips as [n] (`search/ask.py`; also the UI's Ask tab) |
| `streamlit run app/streamlit_app.py` | search UI: evidence clips start at the best hit; day timeline |
| `streamlit run eval/label_app.py --server.port 8502` | label eval queries: write a query, find candidate chunks (pooled audio/text/kw/visual hits, or browse by hour), watch, tick, save to `eval/queries.jsonl` |
| `python -m eval.run_eval` | Recall@1/5/10 per layer |

Run the recorder, the worker and the UI at the same time. Qdrant local mode locks
its folder, so every operation opens and closes the client and retries while
another process holds the lock (`pipeline/index.py`). Set `qdrant.url` in
`config.yaml` to use a Qdrant server instead.

Default search is **hybrid**: weighted cosine over `audio`, `visual` and `text`, plus a
small boost from keyword matches. The text layer (`python -m pipeline.textlayer` backfills
it) is one Gemini Flash call per chunk returning the Tamil transcript, on-screen text,
an English summary and entities. It is stored in the `scene_text` collection, which
shares point IDs with `scenes`. Other layers: `late` (audio + visual), `audio`,
`visual`, `fused`, `text`, `kw`. By default the top 20 are **reranked** by one Gemini
Flash call (about 4–5 s per search). Turn it off with the UI checkbox or `--no-rerank`. Results are in `spike/RESULTS.md`; the pipeline
review is in `docs/RESEARCH.md`.

## Cloud demo (Cloud Run + Qdrant Cloud)

Branches: `dev` for development, `main` is what's deployed.

Recording and indexing stay on the capture PC. The cloud runs only the search UI:
Cloud Run (`Dockerfile`, a shared-password gate from `APP_PASSWORD`), media from a
GCS bucket mounted at `/app/data`, vectors in Qdrant Cloud. Settings: `deploy:` in
`config.yaml`.

```powershell
gcloud auth login
# .env: QDRANT_CLOUD_URL, QDRANT_CLOUD_API_KEY (see .env.example)
python -m scripts.deploy          # APIs, bucket, secrets, IAM, build + deploy; re-run to ship
python -m scripts.sync_cloud      # push new chunk videos/thumbs, then new vectors (--loop 300 to keep it live)
```
