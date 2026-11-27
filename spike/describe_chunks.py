"""Ground-truth helper for the spike (NOT part of the index).

Asks Gemini Flash what is said and shown in each chunk, so we can write
speech-only and visual-only queries with known expected chunks without
watching every clip.

    python -m spike.describe_chunks > spike/descriptions.md
"""
from __future__ import annotations

from google.genai import types

from common import cfg
from pipeline.embed import client
from pipeline.worker import finished_chunks

PROMPT = (
    "This is a 30-second clip of a live Tamil TV news channel. Reply in English, briefly:\n"
    "SPEECH: what is being said (topic, names, places); include 1-2 short Tamil phrases verbatim.\n"
    "ONSCREEN: what is visible (people, scene, on-screen text/tickers).\n"
    "SPEECH_ONLY_FACT: one detail that is said but NOT visible on screen."
)


def main() -> None:
    model = cfg()["ask"]["model"]
    for chunk in finished_chunks(include_newest=True):
        res = client().models.generate_content(
            model=model,
            contents=[types.Content(parts=[
                types.Part.from_bytes(data=chunk.read_bytes(), mime_type="video/mp4"),
                types.Part.from_text(text=PROMPT),
            ])],
        )
        print(f"## {chunk.stem}\n{res.text.strip()}\n")


if __name__ == "__main__":
    main()
