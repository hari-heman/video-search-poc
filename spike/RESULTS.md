# Spike results: is Tamil speech retrievable through GE2's audio part?

**Date:** Fri 27 Nov 2026 · **Data:** News18 Tamil Nadu live, 14:48–14:54 IST, 11 × 30 s chunks
**Model:** `gemini-embedding-2`, 1536-d · 6 keyframes + mono 64 kbps MP3 per chunk

**Answer: yes.** With audio only, the right chunk ranks first for 7 of 8 speech-only queries, and for all 4 Tamil ones.

## Setup

- The whole recording is one story: the Thiruparankundram deepam contempt verdict. Every chunk shows the same graphics, reporter inset and hill photo, so the frames can't tell chunks apart. That makes it a strict test of the audio path.
- Each query states a fact that is **spoken but not shown on screen**. Ground truth came from `describe_chunks.py` (Gemini 3.8 Flash on each clip), and is listed in `descriptions.md`.
- 8 queries: 4 Tamil and 4 English. By chance, Recall@1 would be 1/11 = 0.09.

## Recall@1 (n = 8)

| Layer | Recall@1 | Tamil (4) | English (4) |
|---|---|---|---|
| `audio` | **0.88** | 4/4 | 3/4 |
| `fused` (frames + audio, one vector) | 0.38 | 1/4 | 2/4 |
| `visual` | 0.00 | 0/4 | 0/4 |

Full per-query output: [results.txt](results.txt).

## Findings

1. **Tamil speech retrieval works without transcription.** Tamil queries matched Tamil speech, and English queries matched Tamil speech across languages. Every audio miss still ranked the right chunk at 4 or better.
2. **Early fusion dilutes speech.** Sending 6 frames and the audio in one call gives a vector dominated by the frames. When visuals are near-identical, `fused` drops from 0.88 to 0.38. Scores are tightly packed (about 0.55–0.66), so small biases flip the ranking.
3. **The `visual` layer behaves as expected:** at or below chance on speech-only facts.

## Decisions for the MVP

- **Search `audio` and `visual` separately, then combine the rankings** (reciprocal rank fusion or a weighted score). This replaces using `fused` as the default. Keep `fused` stored for the ablation.
- **The `text` (transcript) fallback isn't needed for retrieval now.** Keep it as the planned ablation for the evaluation (PLAN §7).

## Follow-up: late fusion (same 8 queries, re-indexed)

| Variant | R@1 | R@3 | MRR |
|---|---|---|---|
| `audio` | **0.88** | 0.88 | **0.91** |
| late, weighted score, audio 0.7 / visual 0.3 | 0.75 | 0.88 | 0.84 |
| late, weighted score, 0.5 / 0.5 | 0.62 | 0.75 | 0.74 |
| late, RRF, 0.7 / 0.3 | 0.38 | 0.88 | 0.63 |
| `fused` (early) | 0.38 | 0.75 | 0.56 |
| `visual` | 0.00 | 0.38 | 0.23 |

Full output: [results_fusion.txt](results_fusion.txt). Re-embedding reproduced the audio numbers exactly.

- **Weighted-score late fusion (0.7/0.3) is the default.** It keeps most of the audio accuracy while still letting visual evidence count.
- **RRF does poorly here.** It turns cosine scores into ranks, so the visual ranking gets a full vote even when its scores are flat and meaningless (all chunks look the same).
- **Pure audio still wins on this set.** That's by construction: every query is speech-only. The weights should be tuned on the mixed 30-query evaluation, which has visual-only queries too, not on these 8.

## Follow-up: text-artifact layer (`pipeline/textlayer.py`)

One Gemini 3.8 Flash call per chunk (video at low resolution, low thinking) returns the Tamil transcript, on-screen text, an English summary and named entities. These are indexed in `scene_text`, which shares point IDs with `scenes`, as a dense `text` vector (GE2) and a sparse keyword vector `kw` (words plus Tamil 4-character pieces, IDF-weighted).

| Variant | R@1 | R@3 | MRR |
|---|---|---|---|
| audio 0.5 + text 0.5 (late) | **0.88** | **1.00** | **0.94** |
| `audio` | 0.88 | 0.88 | 0.91 |
| `text` | 0.75 | 1.00 | 0.85 |
| `kw` | 0.75 | 0.88 | 0.81 |
| `hybrid` (audio 0.5 / visual 0.1 / text 0.4 + keyword boost) | 0.75 | 0.88 | 0.84 |
| late audio 0.7 / visual 0.3 | 0.75 | 0.88 | 0.84 |

Full output: [results_text.txt](results_text.txt).

- **Combining audio and text fixes every remaining miss** (Recall@3 = 1.00). Where one layer ranks a chunk second, the other usually has it first.
- **Keyword search alone gets exact names** (Godavarman, Article 144, உச்சிப்பிள்ளையார்), with large score gaps. It misses paraphrased queries.
- **Transcript quality is good even at low resolution:** a faithful Tamil transcript, the full ticker text and correct entities, about 2.9k input and 0.3k output tokens per chunk. At $0.75 per 1M input tokens and $3.75 per 1M output tokens, that's about **$0.003 per chunk, or $0.39 per stream-hour**. The input price doubles on 1 Jan 2027, which brings it to about $0.65 per hour.
- **The text numbers are flattering.** The queries were written from Gemini Flash summaries of the same clips, and the text layer comes from the same model family. Only the hand-labelled 30-query evaluation will tell whether text beats audio, and what the hybrid weights should be.

## Follow-up: reranker (`search/rerank.py`)

The top 20 fused hits go to one Gemini 3.8 Flash call (low thinking). It scores each candidate 0–10 against the query, reading the candidate's summary, on-screen text and Tamil transcript. Results are ordered by rerank score, with ties broken by the fused score.

| Variant | R@1 | R@3 | MRR |
|---|---|---|---|
| `hybrid` + rerank | **1.00** | 1.00 | 1.00 |
| `audio` + rerank | **1.00** | 1.00 | 1.00 |
| `hybrid` (no rerank) | 0.75 | 0.88 | 0.84 |

Full output: [results_rerank.txt](results_rerank.txt).

- **The hardest query is fixed.** "Collector says he did not deliberately violate the order" went from rank 5 to rank 1, with the right chunk scored 10 and the next best 5.
- **Cost:** about 3.5k input and 0.25k output tokens per query, roughly **$0.0035 per search**, with a **median latency of 4.6 s**. Searching without rerank (the checkbox, or `--no-rerank`) skips the call.
- **8/8 is an upper bound, not a result.** The queries, the text artifacts and the reranker all come from Gemini Flash, so this measures how consistent Flash is with itself. The hand-labelled 30-query evaluation is the real test.

## Follow-up: search by image, audio or video clip (`search/media.py`)

Query files are normalised like the chunks: an image becomes one 640 px JPEG searched on `visual`; audio becomes the first 30 s as mono 16 kHz MP3 searched on `audio`; a video clip goes through `preprocess()` (6 frames plus MP3), and its two layers are combined with the late-fusion weights. There's no rerank, because the reranker needs a text query.

Test: "find where this aired". 12 chunks spread over the 2 h recording, each query cut from one chunk at offsets that differ from the indexed samples, ranked against all 251 chunks.

| Query | R@1 | R@5 |
|---|---|---|
| 20 s video clip (5–25 s) | **0.92** | **1.00** |
| 10 s audio (18–28 s) | 0.75 | 0.75 |
| 10 s audio (10–20 s) | 0.50 | 0.75 |
| single frame (at 2 s) | 0.17 | 0.50 |

- **A short broadcast clip finds where it aired.** The one miss (rank 5) is a clip from a long, repetitive event.
- **Audio misses fall on music and crowd noise.** Over an hour of the recording is one event (Vijay honouring students), and a 10 s query with no speech matches other chunks with the same music.
- **A single frame finds similar scenes, not the exact moment.** Near-identical event shots recur throughout the hour, and each chunk's `visual` vector aggregates 6 frames. That's expected from semantic embeddings, which are not fingerprinting. Use images for "scenes like this" queries.

## Follow-up: Ask (`search/ask.py`)

Ask retrieves the top 8 clips with hybrid search and rerank, and drops any the reranker scored below 3. When the question has a time window, it also adds 6 clips spaced evenly across the window, so a question like "what happened at 3 pm" sees more than the top story. One Gemini 3.8 Flash call then answers using only those clips' text artifacts, cites each claim as [n], and replies in the language of the question. With `--video` (or the UI's "Clips" box), the top 3 clips are also attached at low resolution, so the answer can use what is shown.

| Question | Result | Latency | Tokens in/out |
|---|---|---|---|
| What did the Supreme Court say in the lamp contempt case? (en) | correct, 4 cited clips, English | 3.7 s | 4.0k / 0.2k |
| விஜய் மாணவர்களுக்கு என்ன சொன்னார்? (ta) | Tamil answer; says the full speech isn't in the clips and quotes what is | 3.4 s | 2.2k / 0.2k |
| What happened on the channel? `--when "3:00 pm"` | both stories, each with its time span (court until 14:53, Vijay event from 15:08) | 3.0 s | 4.3k / 0.2k |
| What was the India vs Australia cricket score? | `answered=false`, says what the clips cover instead, cites nothing | 2.5 s | 0.8k / 0.1k |
| What colour shawl did Vijay give the students? `--video` | pink, yellow and green, from the attached clips (pink checked by eye) | 10.3 s | 9.8k / 0.1k |

- **Cost:** about $0.004 per question from text, or about $0.008 with clips, on top of about $0.0035 for the rerank.
- **Citations map to playable clips.** The UI shows each cited clip with its summary and lists the clips that were retrieved but not cited.
- No labelled evaluation yet. These are spot checks.

## Caveats

- 8 queries, one story, one channel. The 30-query evaluation will tell whether this holds up.
- Queries are paraphrased from Flash's summaries, so their wording may sit closer to what Flash heard than a real user's would. The labels are also one model's reading of each clip.
- Chunk timestamps are wall-clock file-open times. ffmpeg pulls a few buffered segments quickly at startup, so the first chunk names run ahead of the broadcast by up to about 30 s. The MVP will take times from the stream itself.
