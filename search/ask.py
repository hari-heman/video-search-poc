"""Ask: a grounded answer to a question, citing the clips it comes from.

1. Retrieve: hybrid search + rerank (optionally inside a time window), top k.
2. Ground: one Gemini Flash call gets the question plus each clip's text
   artifact (time, English summary, on-screen text, full Tamil transcript) as
   numbered sources. With `with_video`, the top clips themselves are attached at
   low resolution too, so the model can check what is shown, not only the text.
3. The model must answer only from the sources, cite them as [n], and say so
   when they don't answer the question. Citations map back to playable clips.

CLI: python -m search.ask "What did the court say about the collector?" [--when "3 pm"] [--video]
"""
from __future__ import annotations

import argparse
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from google.genai import errors, types
from pydantic import BaseModel

from common import ROOT, cfg, fmt_ts
from pipeline.embed import client
from search.search import Hit, search, text_payloads, time_query

TAMIL = re.compile(r"[஀-௿]")

PROMPT = """You answer questions about a recorded Tamil TV news stream (News18 Tamil Nadu),
using ONLY the numbered source clips below. Each source has its broadcast time (IST),
an English summary, the on-screen text, and a Tamil speech transcript.{video_note}

Rules:
- Use only facts stated in the sources. Do not add outside knowledge.
- Cite every claim with its source number in square brackets, e.g. [2] or [1][3].
- Mention broadcast times when they help (e.g. "at 15:23").
- If the sources do not answer the question, set answered=false and say briefly what
  they do cover instead.
- Write the answer in {lang}, whatever the language of the sources.
- Cite as separate brackets: [1][3], not [1, 3].
- Be concise: a few sentences, or a short list for "what happened" questions.

Question: {question}

Sources:
{sources}"""


class Answer(BaseModel):
    answer: str
    answered: bool
    cited: list[int]


@dataclass
class AskResult:
    question: str
    answer: str
    answered: bool
    sources: list[Hit]                       # numbered 1..n as in the prompt
    cited: list[int] = field(default_factory=list)
    window: tuple[float, float] | None = None
    usage: dict = field(default_factory=dict)

    def cited_hits(self) -> list[Hit]:
        return [self.sources[i - 1] for i in self.cited if 1 <= i <= len(self.sources)]


def _source_block(n: int, h: Hit, t: dict | None) -> str:
    head = f"[{n}] {fmt_ts(h.start_ts)} - {fmt_ts(h.end_ts)[-12:]}"
    if not t:
        return head + "\n(no text artifact yet)"
    return (f"{head}\nSummary: {t['summary_en']}\nOn screen: {' '.join(t['onscreen_text'].split())}\n"
            f"Speech (Tamil): {' '.join(t['transcript_ta'].split())}")


def ask(question: str, when: str = "", k: int | None = None, with_video: bool | None = None) -> AskResult:
    ac = cfg()["ask"]
    k = k or ac.get("k", 8)
    with_video = ac.get("with_video", False) if with_video is None else with_video
    hits, window = search(question, when, layer="hybrid", k=k, rerank=True)
    min_rr = ac.get("min_rerank", 3)
    hits = [h for h in hits if h.parts.get("rerank", min_rr) >= min_rr] or hits[:3]
    if window:  # "what happened at 4 pm": also sample the window evenly, not just the top story
        span = time_query(window)
        n = ac.get("window_samples", 6)
        have = {h.key for h in hits}
        step = max(1, len(span) // n)
        hits += [h for h in span[step // 2::step][:n] if h.key not in have]
    if not hits:
        return AskResult(question, "Nothing recorded matches that question or time.", False, [], window=window)

    texts = text_payloads([h.id for h in hits])
    sources = "\n\n".join(_source_block(i, h, texts.get(h.id)) for i, h in enumerate(hits, 1))
    n_video = min(len(hits), ac.get("video_clips", 3)) if with_video else 0
    note = (f"\nThe video of sources 1-{n_video} is attached in order; use it to check what is shown."
            if n_video else "")
    lang = "Tamil" if TAMIL.search(question) else "English"
    parts = [types.Part.from_text(text=PROMPT.format(video_note=note, question=question, sources=sources, lang=lang))]
    for h in hits[:n_video]:
        parts.append(types.Part.from_bytes(data=(ROOT / h.chunk_path).read_bytes(), mime_type="video/mp4"))

    t0 = time.perf_counter()
    for attempt in range(4):
        try:
            res = client().models.generate_content(
                model=ac["model"], contents=[types.Content(role="user", parts=parts)],
                config=types.GenerateContentConfig(
                    response_mime_type="application/json", response_schema=Answer, temperature=0,
                    media_resolution=types.MediaResolution[ac.get("media_resolution", "MEDIA_RESOLUTION_LOW")],
                    thinking_config=types.ThinkingConfig(
                        thinking_level=types.ThinkingLevel[ac.get("thinking_level", "LOW")]),
                ),
            )
            break
        except errors.APIError as err:
            if err.code not in (429, 500, 502, 503, 504) or attempt == 3:
                raise
            time.sleep(2 ** attempt)

    a = res.parsed if isinstance(res.parsed, Answer) else Answer.model_validate_json(res.text)
    # normalise "[1, 2]" -> "[1][2]", take the inline markers as the citations,
    # drop out-of-range numbers; a non-answer cites nothing as evidence
    text = re.sub(r"\[(\d+(?:\s*,\s*\d+)+)\]",
                  lambda m: "".join(f"[{x.strip()}]" for x in m.group(1).split(",")), a.answer)
    cited = sorted({int(m) for m in re.findall(r"\[(\d+)\]", text)} | set(a.cited))
    cited = [i for i in cited if 1 <= i <= len(hits)] if a.answered else []
    um = res.usage_metadata
    usage = {"latency_s": round(time.perf_counter() - t0, 2), "sources": len(hits), "video_clips": n_video,
             "input_tokens": um.prompt_token_count,
             "output_tokens": (um.candidates_token_count or 0) + (um.thoughts_token_count or 0)}
    return AskResult(question, text, a.answered, hits, cited, window, usage)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--when", default="")
    ap.add_argument("-k", type=int)
    ap.add_argument("--video", action="store_true", help="also attach the top clips themselves")
    a = ap.parse_args()
    r = ask(a.question, a.when, a.k, with_video=a.video or None)
    if r.window:
        print(f"window: {fmt_ts(r.window[0])} -> {fmt_ts(r.window[1])}")
    print(r.answer, "\n")
    for i, h in enumerate(r.sources, 1):
        mark = "*" if i in r.cited else " "
        print(f"{mark}[{i}] {fmt_ts(h.start_ts)}  rerank={h.parts.get('rerank', '-')}  {Path(h.chunk_path).name}")
    print(f"\n{'answered' if r.answered else 'NOT answered'} · {r.usage}")


if __name__ == "__main__":
    main()
