# Pipeline review: is there something better than our plan?

**Date:** Fri 27 Nov 2026 · **Question:** for searching a live Tamil news stream by meaning and time, is there a broader pipeline design that beats "Gemini Embedding 2 on frames and audio, stored in Qdrant"?

## Short answer

**Keep the plan's core, and add one cheap text layer plus a reranker.** No other pipeline family beats native-audio embeddings for *finding the right moment in Tamil speech*: our spike and Google's own benchmark both favour them. But every production broadcast-monitoring system is built on transcripts, for two reasons our embedding-only design doesn't cover:

- **Exact names:** people, places and case names, which dense embeddings blur.
- **On-screen text:** tickers and headlines, which on Tamil news carry the story's summary.

The strongest design is a **hybrid**: native-audio and visual embeddings for meaning, a text artifact for exact matching, and a reranker for top-1. This is what both the VideoDB paper and the video-RAG literature converge on.

## The pipeline families

| # | Family | How it works | Evidence | Fit for Tamil live news |
|---|---|---|---|---|
| A | **Native multimodal embeddings** (our plan) | Embed frames and audio directly into one text/image/audio vector space | GE2 paper: native audio beats an ASR→text-embedding pipeline on MSEB, mrr@10 **73.99 vs 70.40**, and cross-language **72.56 vs 67.55** [1]. Our spike: Tamil speech-only Recall@1 **0.88** from audio | Strong for meaning and cross-language search (English query → Tamil speech). Weaker on exact names and on-screen text |
| B | **Transcript-first** (ASR → text index) | Speech to text, then BM25 and/or text embeddings, keyword alerts | The basis of TVEyes and the other monitoring products: transcribe, enrich, match, clips in under 60 s [6] | Exact names and quotes work well. Loses visual-only content. Errors in the transcript carry through to search [1] |
| C | **Text artifacts from a VLM** (captions + ASR + OCR → text → rerank) | A vision-language model describes each scene; search the text | VideoDB: general-purpose components beat a video-native engine at R@1/3/10, **73.09/83.39/91.20 vs 65.75/77.13/89.10**, but lose at R@50 [2]. Video-RAG: the ASR/OCR auxiliary text is what drives its gains [3] | Best top-1 precision. Costs one VLM call per chunk. Tamil OCR and ASR quality matter |
| D | **Graph / structured RAG** (entities and relations over clips) | Build a knowledge graph from transcripts and captions, retrieve subgraphs | VideoRAG (HKUDS) [4] | Aimed at Q&A across many hours (the Ask stretch goal), not at locating a moment. Out of scope for the MVP |
| E | **Scene/story segmentation** instead of fixed windows | Cut on shot or story boundaries, not every 30 s | SceneRAG: fixed windows fragment context and hurt retrieval [5]. News story segmentation is a long-studied problem | Real benefit for news, where stories run 1–5 min. Our merged evidence intervals approximate this after retrieval |
| F | **Long-context "just ask the model"** | Send the whole recording to Gemini per question | About 342k tokens per video hour on Gemini 3 [7] | Too costly per query for a growing live archive. Only for re-reading the retrieved clips (Ask) |
| G | **Video-native search APIs** (TwelveLabs Marengo 3.5, Bedrock Nova) | Hosted video embedding/search | Marengo was the baseline VideoDB beat at R@1 [2] | Paid, closed, no clear Tamil-speech advantage. Not worth the lock-in for a POC |

## What the data says about Tamil

**ASR quality for Tamil** (Voice of India benchmark [8]; spontaneous telephone speech, so news-studio audio should be easier):

| Model | Tamil WER | Notes |
|---|---|---|
| Sarvam Audio | **14.2** | ₹29.4/h (about $0.35/h) pay-as-you-go, ₹100 free credit [9] |
| Saarika 2.5 (Sarvam) | 14.9 | |
| Gemini 3 Pro | 15.7 | Via generate_content |
| Gemini 3 Flash | 19.9 | Same family as our `ask` model |
| IndicConformer (AI4Bharat, open, MIT) | 19.9 | Runs locally, no API cost |
| GPT-4o Transcribe / Deepgram Nova 3 | 64.2 / 67.8 | Unusable for Tamil |

`gemini-3.5-transcribe` (about $0.005/min) doesn't list Tamil among its supported languages, per its docs as read today [10]. So for a Tamil transcript use Gemini 3 Pro/Flash via a prompt, Sarvam, or IndicConformer.

**Reranking for Indic languages:** bge-reranker-v2-m3 (568M parameters, open) is among the best multilingual rerankers on MIRACL-style benchmarks, with strong Indic scores: bn 80.2, te 79.5, hi 68.3 [11]. It works on text, so it needs a text artifact (B or C) to rerank against.

## What our own experiments add

- **Native audio works for Tamil:** Recall@1 0.88 on speech-only queries, with every audio miss still in the top 4 ([spike/RESULTS.md](../spike/RESULTS.md)).
- **Early fusion (frames + audio in one call) hurts:** 0.38. **Late fusion with weighted scores** (audio 0.7 / visual 0.3) gets 0.75. **RRF** gets 0.38, because it gives a flat visual ranking an equal vote.
- **Scores are tightly packed** (about 0.52–0.66 across a 6-minute single-story recording). That's why a reranker matters for top-1: the right chunk is usually near the top but not first.

## Recommended changes to PLAN.md

| Priority | Change | Why | Cost |
|---|---|---|---|
| **Done (MVP)** | Late fusion of `audio` and `visual` (weighted scores) as the default search; `fused` kept for the ablation | Spike: early fusion drowns out speech | None |
| **1 (Sun–Mon)** | **Text-artifact layer per chunk:** one Gemini Flash call per 30 s clip returning a Tamil transcript, the on-screen headline and ticker text, and a 1-line English summary. Store it as payload, embed it into a `text` named vector, and add a BM25/sparse vector for exact names | Covers exact names and on-screen text, gives the reranker something to read, feeds the Ask layer, and is the planned paper ablation anyway | One Flash call per chunk. Measure cost on the 2 h recording |
| **2 (Mon–Tue)** | **Rerank the top 20** with bge-reranker-v2-m3 over the text artifacts, or with a Gemini Flash listwise rerank | Scores are packed; the reranker is the paper's biggest lever for R@1 | Local CPU inference, about 0.5 s per query [12] |
| 3 (Tue) | Evaluate **audio + visual + text + rerank** against **audio + visual** on the 30-query set, split by speech / visual / both | Decides whether "no transcription" survives as the default | None |
| 4 (stretch) | **Story-level evidence:** grow intervals along adjacent chunks with similar audio vectors | News stories run 1–5 min; returns a whole story rather than a 30 s fragment | None |
| 5 (stretch) | **10 s overlap** between chunks (40 s windows every 30 s) | A spoken fact that straddles a boundary is currently split across two vectors | About +33% embedding cost |

**Not recommended for the POC:** graph RAG (D), whole-recording long-context search (F), and switching to a video-native API (G).

## Sources

1. Gemini Embedding 2 paper, §4.3 MSEB: https://arxiv.org/html/2605.27295v1
2. VideoDB, *Search over the Visual World* (abstract): https://arxiv.org/abs/2608.08075. The abstract doesn't name the exact captioner, ASR or reranker.
3. Video-RAG (Luo et al.): https://arxiv.org/abs/2411.13093, as summarised by Fora Soft: https://www.forasoft.com/learn/ai-for-video-engineering/articles-ai/video-rag-multimodal-rag-over-video-archive
4. VideoRAG (Ren et al., HKUDS): https://arxiv.org/abs/2502.01549
5. SceneRAG: https://arxiv.org/html/2506.07600v1
6. TVEyes, AI media monitoring: https://www.tveyes.com/blog/ai-media-monitoring-what-it-is-how-it-works-top-tools/ · AssemblyAI, media monitoring: https://www.assemblyai.com/blog/what-is-media-monitoring
7. Fora Soft, video RAG cost figures (link in 3)
8. Voice of India ASR benchmark: https://arxiv.org/html/2604.19151v1
9. Sarvam API pricing: https://www.sarvam.ai/api-pricing
10. Gemini 3.5 Transcribe docs: https://ai.google.dev/gemini-api/docs/transcribe and https://aistudio.google.com/docs/models/gemini-3.5-transcribe
11. LAMAR multilingual reranker comparison: https://arxiv.org/html/2607.22042v2
12. AIMultiple reranker benchmark (latency): https://aimultiple.com/rerankers
