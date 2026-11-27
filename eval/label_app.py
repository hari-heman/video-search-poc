"""Labelling helper for eval/queries.jsonl. Run from the repo root:

    streamlit run eval/label_app.py --server.port 8502

Write a query the way a user would, find the chunks that answer it (candidate
finder or browse by hour), watch them, tick the ones that count, save.
Selected chunks become merged ground-truth ranges [[start_ts, end_ts], ...].

The candidate finder pools the top hits of several layers *without* rerank,
so the labeller sees what each layer retrieves. Always check against the
browse view for chunks no layer found, or the labels inherit the system's bias.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from common import cfg  # noqa: E402
from pipeline.embed import embed_query_text  # noqa: E402
from search.search import semantic_search, text_payloads, time_query  # noqa: E402

QUERIES = ROOT / "eval" / "queries.jsonl"
TZ = ZoneInfo(cfg().get("display_tz", "Asia/Kolkata"))
FINDER_LAYERS = ("audio", "text", "kw", "visual")
st.set_page_config(page_title="Eval labelling", layout="wide")


def hhmmss(ts: float) -> str:
    return datetime.fromtimestamp(ts, TZ).strftime("%H:%M:%S")


def load_rows() -> list[dict]:
    if not QUERIES.exists():
        return []
    return [json.loads(l) for l in QUERIES.read_text(encoding="utf-8").splitlines() if l.strip()]


def save_rows(rows: list[dict]) -> None:
    QUERIES.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


@st.cache_data(ttl=120, show_spinner=False)
def all_chunks() -> tuple[list[dict], dict[str, dict]]:
    hits = time_query((0, 4e9), limit=100_000)
    chunks = [dict(id=h.id, start=h.start_ts, end=h.end_ts, path=h.chunk_path, thumb=h.thumb_path) for h in hits]
    return chunks, text_payloads([c["id"] for c in chunks])


def merge_ranges(chunks: list[dict], gap: float = 5.0) -> list[list[float]]:
    out: list[list[float]] = []
    for c in sorted(chunks, key=lambda c: c["start"]):
        if out and c["start"] <= out[-1][1] + gap:
            out[-1][1] = max(out[-1][1], c["end"])
        else:
            out.append([c["start"], c["end"]])
    return out


def toggle(cid: str) -> None:
    sel: set = st.session_state.sel
    sel.symmetric_difference_update({cid})


def clear_selection() -> None:
    st.session_state.sel = set()
    st.session_state.gen += 1  # new checkbox keys, else the browser keeps them ticked


def chunk_row(c: dict, texts: dict, where: str, found_by: str = "") -> None:
    t = texts.get(c["id"], {})
    with st.container(border=True):
        a, b, d = st.columns([1, 4, 1])
        a.image(str(ROOT / c["thumb"]))
        b.markdown(f"**{hhmmss(c['start'])}–{hhmmss(c['end'])}**"
                   + (f" · found by {found_by}" if found_by else "")
                   + f"  \n_{t.get('summary_en', '(no text layer)')}_")
        with b.expander("On screen · transcript"):
            st.caption(t.get("onscreen_text", ""))
            st.write(t.get("transcript_ta", ""))
        d.checkbox("✓", help="This chunk answers the query", value=c["id"] in st.session_state.sel,
                   key=f"{where}{st.session_state.gen}_{c['id']}", on_change=toggle, args=(c["id"],))
        if d.button("▶ play", key=f"{where}_play_{c['id']}"):
            st.session_state.play = c["id"]
            st.rerun()


st.session_state.setdefault("sel", set())
st.session_state.setdefault("gen", 0)
chunks, texts = all_chunks()
by_id = {c["id"]: c for c in chunks}
rows = load_rows()

st.title("Eval labelling")
st.caption(f"{len(rows)} labelled queries in {QUERIES.relative_to(ROOT)} · {len(chunks)} chunks · "
           f"times in {TZ.key}. Target: ~30, mixed Tamil/English, speech/visual/both.")

left, right = st.columns([2, 3])

with left:
    st.subheader("New query")
    q = st.text_input("Query (as a user would type it)", key="q")
    c1, c2 = st.columns(2)
    lang = c1.radio("Language", ["ta", "en"], horizontal=True)
    kind = c2.radio("Answered by", ["speech", "visual", "both"], horizontal=True,
                    help="speech: only said aloud · visual: only on screen · both")
    note = st.text_input("Note (optional)")

    sel = [by_id[i] for i in st.session_state.sel if i in by_id]
    gt = merge_ranges(sel)
    st.markdown(f"**Ground truth:** {len(sel)} chunk(s) → "
                + (", ".join(f"{hhmmss(s)}–{hhmmss(e)}" for s, e in gt) or "none selected"))
    s1, s2 = st.columns(2)
    if s1.button("Save query", type="primary", disabled=not (q.strip() and gt)):
        rows.append(dict(q=q.strip(), lang=lang, kind=kind, gt=gt,
                         chunks=sorted(Path(c["path"]).stem for c in sel), note=note))
        save_rows(rows)
        clear_selection()
        for k in ("cands", "q"):
            st.session_state.pop(k, None)
        st.success(f"Saved #{len(rows)}")
        st.rerun()
    if s2.button("Clear selection"):
        clear_selection()
        st.rerun()

    st.subheader(f"Labelled ({len(rows)})")
    counts = {k: sum(r["kind"] == k for r in rows) for k in ("speech", "visual", "both")}
    st.caption(" · ".join(f"{k} {v}" for k, v in counts.items())
               + f" · ta {sum(r['lang'] == 'ta' for r in rows)} · en {sum(r['lang'] == 'en' for r in rows)}")
    for i, r in enumerate(rows):
        x, y = st.columns([6, 1])
        x.markdown(f"{i + 1}. `{r['lang']}/{r['kind']}` {r['q']}  \n"
                   + ", ".join(f"{hhmmss(s)}–{hhmmss(e)}" for s, e in r["gt"]))
        if y.button("✕", key=f"del_{i}", help="Delete this query"):
            save_rows(rows[:i] + rows[i + 1:])
            st.rerun()

with right:
    playing = by_id.get(st.session_state.get("play", ""))
    if playing:  # one shared player, so pages with many rows stay light
        st.markdown(f"**Playing {hhmmss(playing['start'])}–{hhmmss(playing['end'])}**")
        st.video(str(ROOT / playing["path"]), autoplay=True)
    # a keyed radio, not st.tabs: tab choice must survive reruns (play, tick)
    mode = st.radio("View", ["Candidates", "Browse by hour"], horizontal=True, key="mode",
                    label_visibility="collapsed")

    if mode == "Candidates":
        st.caption("Pools the top hits of " + ", ".join(FINDER_LAYERS)
                   + " (no rerank). Check Browse too for chunks none of them found.")
        per = st.slider("Hits per layer", 3, 20, 8)
        if st.button("Find candidates", disabled=not q.strip()):
            vec = embed_query_text(q)
            found: dict[str, list[str]] = {}
            for layer in FINDER_LAYERS:
                for h in semantic_search(q, layer=layer, k=per, vector=vec):
                    found.setdefault(h.id, []).append(layer)
            st.session_state.cands = (q, found)
        if "cands" in st.session_state:
            cq, found = st.session_state.cands
            if cq != q:
                st.info("Candidates are for an earlier query; press Find again.")
            for cid in sorted(found, key=lambda i: (-len(found[i]), by_id[i]["start"] if i in by_id else 0)):
                if cid in by_id:
                    chunk_row(by_id[cid], texts, "f", ", ".join(found[cid]))

    else:
        hours = sorted({datetime.fromtimestamp(c["start"], TZ).strftime("%Y-%m-%d %H:00") for c in chunks})
        if hours:
            hour = st.selectbox("Hour", hours, index=len(hours) - 1)
            for c in chunks:
                if datetime.fromtimestamp(c["start"], TZ).strftime("%Y-%m-%d %H:00") == hour:
                    chunk_row(c, texts, "b")
