"""Rerank the top-N fused hits (docs/RESEARCH.md priority 2).

Backend `gemini` (default): one Gemini Flash call scores every candidate 0-10
against the query, reading each chunk's text artifact (English summary,
on-screen text, Tamil transcript). It is multilingual and needs no model
download. Candidates without a text artifact yet (still being processed) keep
their fused order after the scored ones.

The final score is the rerank score, with ties broken by the original fused score.
A local cross-encoder (bge-reranker-v2-m3) is the planned alternative backend;
it needs a ~2.3 GB model download, so it is not wired in yet.
"""
from __future__ import annotations

import logging
import time

from google.genai import errors, types
from pydantic import BaseModel

from common import cfg, fmt_ts
from pipeline.embed import client

log = logging.getLogger("rerank")

PROMPT = """You rank clips from a recorded Tamil TV news stream for a search query.
Query (Tamil or English): {query}

For each candidate clip below, give a relevance score from 0 to 10:
10 = the clip clearly contains exactly what the query asks about (said or shown),
5 = same story but not the specific detail, 0 = unrelated.
Judge from the speech transcript and on-screen text, not only the summary.
Return a score for every candidate id.

{candidates}"""


class Score(BaseModel):
    id: int
    score: int


class Scores(BaseModel):
    scores: list[Score]


def _clip(s: str, n: int) -> str:
    s = " ".join(s.split())
    return s if len(s) <= n else s[:n] + "…"


def rerank(query: str, hits: list, texts: dict[str, dict]) -> tuple[list, dict]:
    """Returns (reranked hits, usage). `texts` maps point id -> scene_text payload."""
    rc = cfg()["search"]["rerank"]
    cand = [h for h in hits[:rc["top_n"]] if h.id in texts]
    if not cand:
        return hits, {}
    blocks = []
    for i, h in enumerate(cand):
        t = texts[h.id]
        blocks.append(f"[{i}] {fmt_ts(h.start_ts)}\nSummary: {t['summary_en']}\n"
                      f"On screen: {_clip(t['onscreen_text'], rc['max_chars_onscreen'])}\n"
                      f"Speech: {_clip(t['transcript_ta'], rc['max_chars_transcript'])}")
    prompt = PROMPT.format(query=query, candidates="\n\n".join(blocks))

    t0 = time.perf_counter()
    for attempt in range(4):
        try:
            res = client().models.generate_content(
                model=rc["model"], contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json", response_schema=Scores, temperature=0,
                    thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel[rc["thinking_level"]]),
                ),
            )
            break
        except errors.APIError as err:
            if err.code not in (429, 500, 502, 503, 504) or attempt == 3:
                log.warning("rerank failed (%s); keeping fused order", err.code)
                return hits, {}
            time.sleep(2 ** attempt)

    parsed = res.parsed if isinstance(res.parsed, Scores) else Scores.model_validate_json(res.text)
    score = {s.id: s.score for s in parsed.scores if 0 <= s.id < len(cand)}
    for i, h in enumerate(cand):
        h.parts["rerank"] = float(score.get(i, 0))
    scored = sorted(cand, key=lambda h: (-h.parts["rerank"], -h.score))
    rest = [h for h in hits if h not in cand]
    um = res.usage_metadata
    usage = {"latency_s": round(time.perf_counter() - t0, 2), "input_tokens": um.prompt_token_count,
             "output_tokens": (um.candidates_token_count or 0) + (um.thoughts_token_count or 0)}
    return scored + rest, usage
