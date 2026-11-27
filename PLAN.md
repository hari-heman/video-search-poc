# Semantic Search over Live TV Streams: POC Implementation Plan

**Owner:** Hari · **Reviewer:** Eswar · **Plan date:** Fri 27 Nov 2026
**POC target:** Sat 28 Nov (MVP), extendable to Wed 2 Dec (full pipeline + evaluation)
**Scope:** POC only. Runs on a laptop, nothing is deployed.

---

## 1. Goal

Continuously record a live Tamil news channel and let a user search what was shown or said:

- **By time:** "what was discussed at 12 o'clock?"
- **By meaning:** "when did they discuss the Chennai flood relief?"
- **Both together:** "rain coverage yesterday evening"
- **By other media (stretch):** search with an image or an audio clip instead of text.

The search returns timestamped, playable clips as evidence. A stretch goal is a short answer generated from those clips, with timestamp citations.

Following Eswar's direction, the core path uses **multimodal embeddings with no transcription step**. Video frames and audio are embedded directly into the same vector space as the text queries.

## 2. What we take from the VideoDB paper (arXiv 2608.08075)

*"Search over the Visual World: Persistent Visual Memory, Layered Indexes, and Source-Grounded Evidence"* (VideoDB, Aug 2026)

| Paper concept | What it means | How the POC implements it |
|---|---|---|
| **Scene** | A source-aligned time unit chosen for indexing. The paper's evaluated path uses 5 s scenes with 6 frames each. | Fixed **30 s chunks** (configurable). Each chunk's wall-clock start time is its identity. |
| **Analyzer → artifact** | A model plus a sampling config produces a persistent observation for each scene, with its provenance recorded. | The Gemini Embedding 2 call produces vectors per chunk. Model, dimensions and sampling are stored with every vector. |
| **Layered / capability-declared indexes** | Several indexes over the same scenes, each declaring what it supports (semantic, query, aggregate). | Qdrant **named vectors** per scene: `fused`, `visual`, `audio`. Payload indexes on time and channel cover exact queries. |
| **Source time as the join key** | Every index refers back to the same source timeline. | Every record carries `start_ts`/`end_ts` (UTC epoch) and the path to the chunk file. |
| **Memory vs context vs evidence** | Memory is everything retained, context is what gets selected for a task, and evidence is the source intervals that support a result. | Memory is all chunks plus vectors. Context is the top-k retrieved scenes. Evidence is the merged, playable clip intervals returned to the user. |
| **Live streams are first-class** | The timeline keeps growing and indexes ingest new scenes incrementally. | A recorder process writes chunks and a worker embeds and upserts each new chunk within about a minute. |
| **Search surfaces** | Semantic search, Query (exact filters), Aggregate, and Ask (grounded answer). | `semantic_search`, `time_query`, hybrid search (semantic plus time filter), and `ask` as a stretch goal. |

**A finding to test rather than assume:** the paper reports that a pipeline of general-purpose components (VLM captions and transcripts turned into text, then reranked) **beat a video-native embedding engine** (TwelveLabs Marengo) at Recall@1 (73.1 vs 65.8). Their conclusion is that system design matters more than video-specific pretraining. That partly contradicts "drop transcription," so the evaluation phase compares the pure-embedding path against an optional text-artifact layer on our own data (§7).

## 3. Architecture

```
 YouTube Live (Tamil news)
        │  yt-dlp resolves HLS URL (refreshed on expiry)
        ▼
 ┌──────────────┐  30 s .mp4 chunks named by wall-clock start
 │  Recorder    │──────────────────────────────► data/chunks/<channel>/YYYYMMDD_HHMMSS.mp4
 │ ffmpeg -f    │
 │  segment     │
 └──────────────┘
        │ (folder watch / queue)
        ▼
 ┌──────────────┐  per chunk:
 │ Preprocess   │  • N keyframes → JPEG (default 6, or 1 fps)
 │ (ffmpeg)     │  • audio → mono MP3 (64 kbps)
 │              │  • thumbnail
 └──────────────┘
        ▼
 ┌──────────────┐  Gemini Embedding 2 (gemini-embedding-2), 1536-d (MRL)
 │ Embedder     │  • fused  = [frames + audio] interleaved → 1 vector
 │              │  • visual = frames only  (layer, for ablation)
 │              │  • audio  = audio only   (layer, for ablation)
 └──────────────┘
        ▼
 ┌──────────────┐  collection "scenes", named vectors fused/visual/audio
 │ Qdrant       │  payload: channel, start_ts, end_ts, chunk_path,
 │ (local mode) │           thumb_path, model, dims, sampling
 └──────────────┘  payload indexes: start_ts (range), channel (keyword)
        ▲
        │
 ┌──────────────┐  query → parse time expression ("12 o'clock", "yesterday evening")
 │ Search API   │        → embed text/image/audio with GE2 (query prefix)
 │              │        → vector search + time/channel filter
 │              │        → merge adjacent hits into intervals (evidence)
 │              │  ask (stretch) → top-k clips + question → Gemini Flash → cited answer
 └──────────────┘
        ▼
 ┌──────────────┐  search box, time/channel filters, result cards with thumbnail,
 │ Streamlit UI │  timestamp and score, video player starting at the hit, day timeline,
 └──────────────┘  Ask tab
```

### Key design decisions

1. **Embedding model: Gemini Embedding 2** (`gemini-embedding-2`, generally available as of Nov 2026)
   - It natively embeds text, image, video, audio and PDF into **one space**, works in 100+ languages, has a free tier, and runs without a GPU.
   - Constraints from the docs: video ≤ 120 s per request (≤ 32 s is sampled at 1 fps, longer clips at 32 frames); audio ≤ 180 s; 8,192-token input; output dims 128–3072 (we use 1536, which the model auto-normalizes).
   - **Important:** the Gemini API **does not process the audio track inside a video file**. Audio therefore goes in as a separate MP3 part in the same interleaved request. Without that, all speech content would be lost.
   - Queries use the documented task prefix: `task: search result | query: <text>`.
   - **Cost** (paid-tier rates, for when we leave the free tier): sending 6 keyframes as images plus 30 s of audio costs about $0.0055 per chunk, roughly **$0.66 per stream-hour**. Sending the full video at 1 fps costs about $0.028 per chunk, roughly $3.4/hour. The default is keyframes; frame count is configurable.
   - Alternatives considered: Qwen3-VL-Embedding is open source and runs on Colab, but it has **no audio**, so Tamil speech would be lost without ASR. TwelveLabs Marengo 3.5 is strong and video-native, but it is a paid closed API (it was the paper's baseline). Amazon Nova MME needs AWS Bedrock.
2. **Chunk length: 30 s** keeps a full chunk under the 32 s 1 fps limit, under the audio limit, and matches news-segment granularity. It is configurable down to 5–10 s (the paper's choice) at the cost of more API calls.
3. **Source: YouTube live Tamil news** (e.g. News18 Tamil Nadu, Puthiya Thalaimurai, Thanthi TV live). `yt-dlp -g` resolves the HLS URL, and `ffmpeg -c copy -f segment -segment_time 30 -strftime 1` writes chunks with no re-encoding. A wrapper re-resolves the URL when it expires (about every 6 h) or the stream drops. IPTV `.m3u8` URLs plug into the same ffmpeg step.
4. **Time:** everything is stored as UTC epoch and displayed in IST.

## 4. Stack choice: vector DB and interface

| Option | Runs locally without a server | Several vectors per scene (layered indexes) | Range filter on time | Hybrid / full-text | Path beyond the POC | Verdict |
|---|---|---|---|---|---|---|
| **Qdrant (local mode)** | Yes, `QdrantClient(path=...)`, pure Python, works on Windows | **Yes, named vectors** | Yes, payload range index | Sparse vectors / BM25 | Same code works on Docker or Qdrant Cloud | **Chosen** |
| LanceDB | Yes, embedded | Yes, multiple vector columns | Yes, SQL filters | Built-in FTS hybrid | LanceDB Cloud | Strong runner-up, and can store blobs |
| Chroma | Yes | No, one embedding per collection (needs 3 collections) | Yes, but filters are basic | Limited | Chroma Cloud | Fine for a toy, weak fit for layered indexes |
| Pinecone | No, cloud only | Namespaces only | Yes | Sparse-dense | Managed | Adds an account dependency with no POC benefit |

**Decision: Qdrant local mode.** Named vectors map directly to the paper's layered-index idea (`fused`/`visual`/`audio`, plus `text` later). Time-range filtering is first-class, and the code moves to a server unchanged. Storage is small: 2,880 chunks/day × 3 × 1536 floats is about 53 MB/day.

**Interface: Streamlit** for the demo UI (`st.video(..., start_time=)` makes jump-to-timestamp trivial), calling a thin Python `search` module. A FastAPI wrapper is optional and only needed if another client wants an API.

**Language: Python 3.11+.** Libraries: `google-genai`, `qdrant-client`, `yt-dlp`, `ffmpeg` (system binary), `streamlit`, `dateparser`, `watchdog`, `pydantic`.

## 5. Repository layout

```
video-search-poc/
  config.yaml            # channel URL, chunk_sec, frames_per_chunk, dims, paths
  .env                   # GEMINI_API_KEY (not committed)
  capture/recorder.py    # yt-dlp + ffmpeg segmenter with auto-reconnect
  pipeline/preprocess.py # keyframes, audio mp3, thumbnail
  pipeline/embed.py      # GE2 calls: fused / visual / audio, retry + rate limit
  pipeline/index.py      # Qdrant collection, upsert, payload indexes
  pipeline/worker.py     # watches chunks folder → preprocess → embed → upsert
  search/timeparse.py    # "12 o'clock", "yesterday evening" → [start, end]
  search/search.py       # semantic / time / hybrid search, interval merging
  search/ask.py          # (stretch) grounded answer with citations
  app/streamlit_app.py   # UI
  eval/queries.jsonl     # hand-labelled queries → ground-truth time ranges
  eval/run_eval.py       # Recall@1/5/10 per vector layer
```

## 6. Milestones

| When | Deliverable |
|---|---|
| **Fri 27 Nov** | Plan submitted. Environment set up (Python, ffmpeg, yt-dlp, Gemini key). **Spike:** embed about 10 chunks and run 5 Tamil/English text queries to confirm that Tamil speech in the audio part is retrievable. This is the main technical risk. |
| **Sat 28 Nov (MVP)** | Recorder → chunks → embed → Qdrant → CLI search and a basic Streamlit search page over a 1–2 h recording. Semantic and time queries work. |
| Sun 29 – Mon 30 Nov | Continuous live ingestion worker (chunks searchable within about 1 min), hybrid queries, merging adjacent hits into evidence intervals, day timeline view, image/audio query input. |
| Tue 1 Dec | Evaluation set (about 30 labelled queries), recall per layer, Ask layer (stretch), optional transcript-layer ablation. |
| **Wed 2 Dec** | Buffer, README, demo recording, results summary. |

## 7. Evaluation (small, but measured)

- Record about 2 h of one channel and hand-label about 30 queries (mixed Tamil/English; visual-only, speech-only and both) with ground-truth time ranges.
- Metrics: Recall@1/5/10 and median query latency, following the paper's metric set.
- Ablations: `fused` vs `visual` vs `audio` vectors, chunk length 30 s vs 10 s, and *(optional)* a `text` vector from an ASR transcript or captions to test the paper's finding against "no transcription."

## 8. Risks and mitigations

| Risk | Mitigation |
|---|---|
| GE2 may not capture **Tamil speech** semantics well from audio | Test it in Friday's spike. Fallback: add a `text` vector from Gemini/Whisper transcription, which slots in as one more named vector. |
| Free-tier rate limits (not published on the model page) | One stream produces about 2 requests/min (plus the query load), so it should fit. Use a queue with backoff, and fall back to the paid tier at about $0.66/stream-hour. |
| YouTube HLS URL expiry or stream drops | Wrapper re-resolves the URL and restarts ffmpeg. Gaps are logged. |
| Text-query ↔ video-embedding gap hurts top-1 precision | Hybrid time filters, and a reranking step later (the paper's biggest lever: BGE reranker over text artifacts). |
| YouTube ToS / content rights | Internal POC only, nothing redistributed, recordings deleted after the demo. |

## 9. Out of scope for the POC

Deployment, auth, multi-user access, retention policies, several simultaneous channels (the design supports them through the `channel` field but they won't be tested), and fine-tuning.

## 9a. Revisions (Fri 27 Nov, after the spike and pipeline review)

- **Spike passed:** the `audio` layer gets Tamil speech-only Recall@1 0.88; `fused` gets 0.38 ([spike/RESULTS.md](spike/RESULTS.md)).
- **Default search is now late fusion:** `audio` and `visual` are searched separately and combined by weighted cosine (0.7/0.3). This replaces the early-fused `fused` vector, which is still stored for the ablation.
- **Source time comes from chunk mtime.** The time a chunk finishes writing tracks the live edge; filenames are only IDs.
- **Planned additions** from [docs/RESEARCH.md](docs/RESEARCH.md):
  1. A per-chunk text artifact from Gemini Flash (Tamil transcript, on-screen text, summary), stored as a `text` vector and a sparse BM25 vector.
  2. A reranker over the top 20 (bge-reranker-v2-m3 or Gemini Flash).
  3. The evaluation compares audio + visual against audio + visual + text + rerank.
- **Text layer built (27 Nov).** `scene_text` collection with a `text` vector and a `kw` keyword vector. Default search is now `hybrid`. On the spike, audio + text reaches R@1 0.88 and R@3 1.00. It costs about $0.39 per stream-hour.
- **Reranker built (27 Nov).** Gemini Flash scores the top 20 using each chunk's text artifact. On the spike, R@1 goes to 1.00, at about 4.6 s and $0.0035 per search. Treat that as an upper bound, since Flash produced the queries, the artifacts and the rerank. It's on by default and can be toggled. bge-reranker-v2-m3 (a local model, about 2.3 GB to download) is still an option for the evaluation.

## 10. References

- VideoDB paper: https://arxiv.org/abs/2608.08075 · benchmark repo: https://github.com/video-db/search-over-the-visual-world
- VideoDB SDK (RTStream, understand/index/search/ask API shapes): https://docs.videodb.io
- Gemini Embedding 2: https://ai.google.dev/gemini-api/docs/embeddings · paper: https://arxiv.org/abs/2605.27295
- Qwen3-VL-Embedding (open alternative): https://github.com/QwenLM/Qwen3-VL-Embedding
- TwelveLabs Marengo 3.5 (commercial baseline): https://www.twelvelabs.io/blog/marengo-3.5
- Qdrant named vectors: https://qdrant.tech/documentation/concepts/vectors/#named-vectors
