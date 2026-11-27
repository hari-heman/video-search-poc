"""Streamlit UI (MVP, Sat 28 Nov). Run from the repo root:

    streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from common import fmt_ts  # noqa: E402
from pipeline.index import LAYERS  # noqa: E402
from search.search import semantic_search, time_query  # noqa: E402
from search.timeparse import parse_window  # noqa: E402

st.set_page_config(page_title="Live TV search", layout="wide")
st.title("Live TV semantic search")

c1, c2, c3 = st.columns([3, 2, 1])
query = c1.text_input("What to find (Tamil or English)", placeholder="மழை நிவாரணம் / rain relief")
when = c2.text_input("When (optional)", placeholder="12 o'clock, yesterday evening")
layer = c3.selectbox("Layer", LAYERS)

window = parse_window(when) if when.strip() else None
if when.strip() and window is None:
    st.warning(f"Couldn't parse time: {when!r}")
if window:
    st.caption(f"Window: {fmt_ts(window[0])} → {fmt_ts(window[1])}")

hits = []
if query.strip():
    hits = semantic_search(query, layer=layer, k=10, window=window)
elif window:
    hits = time_query(window)

for h in hits:
    with st.container(border=True):
        a, b = st.columns([1, 2])
        a.image(str(ROOT / h.thumb_path))
        a.markdown(f"**{fmt_ts(h.start_ts)}**  \n{h.channel} · score {h.score:.3f}")
        b.video(str(ROOT / h.chunk_path), start_time=0)
