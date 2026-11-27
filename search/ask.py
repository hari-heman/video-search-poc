"""(Stretch) Ask: answer a question from the top-k clips with timestamp citations.

Planned for Tue 1 Dec: retrieve top-k via semantic_search, send the clip files
(or frames + audio) and the question to Gemini Flash, require [HH:MM:SS]
citations that map back to returned chunks.
"""
from __future__ import annotations


def ask(question: str, k: int = 5) -> str:
    raise NotImplementedError("stretch goal; see PLAN.md §6")
