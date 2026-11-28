"""Streamlit UI. Run from the repo root:

    streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import hmac
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402
import streamlit.components.v1 as components  # noqa: E402

from common import cfg, fmt_ts  # noqa: E402
from pipeline import index  # noqa: E402
from search.ask import ask  # noqa: E402
from search.evidence import clip_for  # noqa: E402
from search.media import MEDIA_EXT, media_search, modality, save_upload  # noqa: E402
from search.search import SEARCH_LAYERS, merge_intervals, search, text_payloads, time_query  # noqa: E402
from search.timeparse import parse_window  # noqa: E402

TZ = ZoneInfo(cfg().get("display_tz", "Asia/Kolkata"))
st.set_page_config(page_title="Live TV search", layout="wide")


AUTH_COOKIE = "vsp_auth"


def _auth_token(password: str) -> str:
    # Derived from the password, so changing APP_PASSWORD signs everyone out.
    return hmac.new(password.encode(), b"vsp-session-v1", "sha256").hexdigest()


def require_password() -> None:
    """Shared-password gate, on only when APP_PASSWORD is set (Cloud Run, from Secret Manager).

    A sign-in also sets a 7-day cookie: Cloud Run closes the websocket after the
    request timeout (and on every restart or deploy), and the reconnect starts a
    new Streamlit session, which would otherwise ask for the password again.
    """
    want = os.environ.get("APP_PASSWORD")
    if not want or st.session_state.get("authed"):
        return
    token = _auth_token(want)
    if hmac.compare_digest(st.context.cookies.get(AUTH_COOKIE, "").encode(), token.encode()):
        st.session_state.authed = True
        return
    with st.form("login"):
        pw = st.text_input("Password", type="password")
        ok = st.form_submit_button("Enter")
    if ok and hmac.compare_digest(pw.encode(), want.encode()):
        st.session_state.authed = True
        st.session_state.set_auth_cookie = token
        st.rerun()
    if ok:
        st.error("Wrong password")
    st.stop()


def set_auth_cookie() -> None:
    token = st.session_state.pop("set_auth_cookie", None)
    if token:  # the component iframe is same-origin, so it can set the app's cookie
        components.html(f"<script>parent.document.cookie = '{AUTH_COOKIE}={token}; "
                        f"max-age=604800; path=/; secure; samesite=strict';</script>", height=0)


require_password()
set_auth_cookie()


def hhmmss(ts: float) -> str:
    return datetime.fromtimestamp(ts, TZ).strftime("%H:%M:%S")


def thumb(where, rel: str, caption: str | None = None) -> None:
    """A chunk thumbnail, or a placeholder if its file isn't there (e.g. not synced yet)."""
    p = ROOT / rel
    if p.exists():
        where.image(str(p), caption=caption)
    else:
        where.caption(f"{caption or ''} · thumbnail not available")


def show_evidence(evs, scored: bool) -> None:
    texts = text_payloads([h.id for ev in evs for h in ev.hits])
    for ev in evs:
        best = max(ev.hits, key=lambda h: (h.parts.get("rerank", -1), h.score)) if scored else ev.hits[0]
        chunks = sorted(ev.hits, key=lambda h: h.start_ts)
        offset = sum(h.end_ts - h.start_ts for h in chunks[:chunks.index(best)])  # in the concat clip
        with st.container(border=True):
            a, b = st.columns([1, 2])
            thumb(a, best.thumb_path)
            dur = ev.end_ts - ev.start_ts
            a.markdown(f"**{fmt_ts(best.start_ts)}**  \ninterval {hhmmss(ev.start_ts)}–{hhmmss(ev.end_ts)} "
                       f"({dur:.0f} s, {len(ev.hits)} chunk{'s' * (len(ev.hits) > 1)})  \n{ev.channel}"
                       + (f" · score {ev.score:.4f}" if scored else ""))
            if scored and best.parts:
                a.caption(" · ".join(f"{k} {v:.3f}" for k, v in best.parts.items()))
            b.video(str(clip_for(ev)), start_time=int(offset))
            t = texts.get(best.id)
            if t:
                b.markdown(f"_{t['summary_en']}_")
                with b.expander("On screen · transcript"):
                    st.caption(t["onscreen_text"])
                    st.write(t["transcript_ta"])


st.title("Live TV search")
try:
    st.caption(f"{index.count()} chunks indexed · times in {TZ.key}")
except Exception as e:  # noqa: BLE001
    st.error(f"Index unavailable: {e}")
    st.stop()

# Not st.tabs: tabs run every page on each rerun, so Timeline's 360 thumbnails
# would be re-registered (and earlier media dropped) on every search keystroke.
page = st.segmented_control("Page", ["Search", "Ask", "Timeline"], default="Search",
                            label_visibility="collapsed") or "Search"

if page == "Search":
    c1, c2, c3, c4, c5 = st.columns([4, 3, 1, 1, 1])
    query = c1.text_input("What (Tamil or English)", placeholder="மழை நிவாரணம் / court verdict on temple lamp")
    when = c2.text_input("When (optional)", placeholder="12 o'clock · yesterday evening · 2:30 pm")
    layer = c3.selectbox("Layer", SEARCH_LAYERS)
    k = c4.number_input("Top k", 1, 50, 10)
    use_rerank = c5.checkbox("Rerank", value=bool(cfg()["search"]["rerank"]["enabled"]))
    up = st.file_uploader("…or search by an image, audio or video clip (replaces the text query; "
                          "a 20–30 s clip of a broadcast finds where it aired)", type=MEDIA_EXT)

    if up is not None:
        src = save_upload(up.name, up.getvalue())
        kind = modality(src)
        m1, m2 = st.columns([1, 2])
        if kind == "image":
            m1.image(str(src))
        elif kind == "audio":
            m1.audio(str(src))
        else:
            m1.video(str(src))
        side = m2.radio("Match on", ["visual + audio", "visual", "audio"], horizontal=True) \
            if kind == "video" else None
        window = parse_window(when) if when.strip() else None
        if when.strip() and window is None:
            st.warning(f"Couldn't parse the time {when!r}")
        key = (up.file_id, int(k), window, side)  # don't re-embed the file on every rerun
        if st.session_state.get("media_key") != key:
            with st.spinner("Embedding the query file…"):
                st.session_state.media_result = media_search(
                    src, int(k), window, layer=None if side in (None, "visual + audio") else side)
            st.session_state.media_key = key
        hits, used = st.session_state.media_result
        m2.caption(f"{kind} query · layers: {', '.join(used)} · no rerank (needs a text query)"
                   + (f" · window {fmt_ts(window[0])} → {fmt_ts(window[1])}" if window else ""))
        if not hits:
            st.info("No results.")
        show_evidence(merge_intervals(hits), scored=True)

    elif query.strip() or when.strip():
        hits, window = search(query, when, layer=layer, k=int(k), rerank=use_rerank)
        if when.strip() and window is None:
            st.warning(f"Couldn't parse the time {when!r}")
        elif window:
            st.caption(f"Window: {fmt_ts(window[0])} → {fmt_ts(window[1])}")
        if not hits:
            st.info("No results.")
        evs = merge_intervals(hits) if query.strip() else merge_intervals(hits, gap_sec=1e9)
        show_evidence(evs, scored=bool(query.strip()))

elif page == "Ask":
    st.caption("A grounded answer from the recording: retrieves clips (hybrid + rerank), "
               "answers only from them, and cites each claim as [n].")
    with st.form("ask"):
        a1, a2, a3 = st.columns([5, 3, 1])
        question = a1.text_input("Question (Tamil or English)",
                                 placeholder="What did the court say about the collector? / விஜய் என்ன சொன்னார்?")
        ask_when = a2.text_input("When (optional)", placeholder="3:00 pm · this afternoon")
        with_video = a3.checkbox("Clips", help="Also attach the top 3 clips, so the answer can use what is "
                                               "shown (slower, ~3x the tokens)")
        asked = st.form_submit_button("Ask", type="primary")
    if asked and question.strip():
        with st.spinner("Retrieving clips and answering…"):
            st.session_state.ask_result = ask(question, ask_when, with_video=with_video)
    r = st.session_state.get("ask_result")
    if r:
        if r.window:
            st.caption(f"Window: {fmt_ts(r.window[0])} → {fmt_ts(r.window[1])}")
        (st.success if r.answered else st.warning)(r.answer)
        st.caption(f"{len(r.sources)} sources · {r.usage.get('latency_s', '-')} s · "
                   f"{r.usage.get('input_tokens', 0)} in / {r.usage.get('output_tokens', 0)} out tokens"
                   + (f" · {r.usage['video_clips']} clips attached" if r.usage.get("video_clips") else ""))
        src_texts = text_payloads([h.id for h in r.cited_hits()])
        for i, h in enumerate(r.sources, 1):
            if i not in r.cited:
                continue
            with st.container(border=True):
                c, d = st.columns([1, 2])
                c.markdown(f"**[{i}] {fmt_ts(h.start_ts)}**")
                c.markdown(f"_{src_texts.get(h.id, {}).get('summary_en', '')}_")
                d.video(str(ROOT / h.chunk_path))
        others = [f"[{i}] {hhmmss(h.start_ts)}" for i, h in enumerate(r.sources, 1) if i not in r.cited]
        if others:
            st.caption("Also retrieved, not cited: " + " · ".join(others))

else:
    day = st.date_input("Day", datetime.now(TZ).date())
    start = datetime(day.year, day.month, day.day, tzinfo=TZ)
    hits = time_query((start.timestamp(), (start + timedelta(days=1)).timestamp()))
    if not hits:
        st.info("Nothing recorded that day.")
    by_hour: dict[int, list] = {}
    for h in hits:
        by_hour.setdefault(datetime.fromtimestamp(h.start_ts, TZ).hour, []).append(h)
    if by_hour:
        # One hour at a time: every thumbnail is read through the bucket mount, and a
        # whole day (~500) takes 20 s+ to render.
        hours = sorted(by_hour)
        hour = st.segmented_control(
            "Hour", hours, default=hours[-1],
            format_func=lambda x: f"{x:02d}:00 · {len(by_hour[x]) * 30 // 60} min") or hours[-1]
        cols = st.columns(6)
        for i, h in enumerate(by_hour[hour]):
            thumb(cols[i % 6], h.thumb_path, hhmmss(h.start_ts))
