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
| `python -m pipeline.worker [--once]` | preprocess → embed (fused/visual/audio) → Qdrant |
| `streamlit run app/streamlit_app.py` | search UI |
| `python -m eval.run_eval` | Recall@1/5/10 per layer |

Note: Qdrant local mode allows one process per storage folder, so stop the worker
before opening the UI (MVP will move both behind one process or a Qdrant server).
