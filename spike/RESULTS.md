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

## Caveats

- 8 queries, one story, one channel. The 30-query evaluation will tell whether this holds up.
- Queries are paraphrased from Flash's summaries, so their wording may sit closer to what Flash heard than a real user's would. The labels are also one model's reading of each clip.
- Chunk timestamps are wall-clock file-open times. ffmpeg pulls a few buffered segments quickly at startup, so the first chunk names run ahead of the broadcast by up to about 30 s. The MVP will take times from the stream itself.
