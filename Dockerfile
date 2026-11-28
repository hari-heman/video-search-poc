# Search UI for Cloud Run. Recordings come from a GCS bucket mounted at /app/data,
# vectors from Qdrant Cloud (QDRANT_URL / QDRANT_API_KEY). Recording and indexing
# stay on the capture PC; scripts/sync_cloud.py pushes new chunks up.
FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY common.py config.yaml ./
COPY app app
COPY pipeline pipeline
COPY search search

ENV PYTHONUNBUFFERED=1 VSP_SCRATCH=/tmp/vsp PORT=8080
CMD streamlit run app/streamlit_app.py --server.port=$PORT --server.address=0.0.0.0 \
    --server.headless=true --browser.gatherUsageStats=false --server.maxUploadSize=50
