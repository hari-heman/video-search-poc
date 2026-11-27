"""Turn a time expression into a [start, end] UTC epoch window.

"12 o'clock" -> 12:00-13:00 today (or yesterday if still in the future)
"yesterday evening" -> yesterday 17:00-21:00
"""
from __future__ import annotations

import re
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import dateparser

from common import cfg

PARTS_OF_DAY = {
    "morning": (6, 12), "afternoon": (12, 17), "evening": (17, 21),
    "night": (21, 24), "noon": (12, 13), "midnight": (0, 1),
}


def _tz() -> ZoneInfo:
    return ZoneInfo(cfg().get("display_tz", "Asia/Kolkata"))


def parse_window(expr: str, now: datetime | None = None) -> tuple[float, float] | None:
    tz = _tz()
    now = now or datetime.now(tz)
    text = expr.lower().strip()
    bare_hour = bool(re.search(r"o'?\s?clock", text) or re.fullmatch(r"((at|around|about)\s+)?\d{1,2}\s*(am|pm)?", text))

    for word, (h0, h1) in PARTS_OF_DAY.items():
        if word in text:
            rest = text.replace(word, "").strip() or "today"
            day = dateparser.parse(rest, settings={"RELATIVE_BASE": now.replace(tzinfo=None)})
            day = (day or now.replace(tzinfo=None)).date()
            start = datetime(day.year, day.month, day.day, tzinfo=tz) + timedelta(hours=h0)
            return start.timestamp(), (start + timedelta(hours=h1 - h0)).timestamp()

    text = re.sub(r"^(at|around|about)\s+", "", text)
    text = re.sub(r"(\d{1,2})\s*o'?\s?clock", r"\1:00", text)       # "12 o'clock" -> "12:00"
    text = re.sub(r"^(\d{1,2})$", r"\1:00", text)                    # "15" -> "15:00"
    dt = dateparser.parse(text, settings={
        "TIMEZONE": str(tz), "RETURN_AS_TIMEZONE_AWARE": True,
        "RELATIVE_BASE": now.replace(tzinfo=None), "PREFER_DATES_FROM": "past",
    })
    if dt is None:
        return None
    if dt > now:  # "12 o'clock" said at 11:00 means yesterday's 12:00
        dt -= timedelta(days=1)
    # A bare hour means the hour around it; an explicit minute means +/- 10 min.
    if bare_hour:
        return dt.timestamp(), (dt + timedelta(hours=1)).timestamp()
    return (dt - timedelta(minutes=10)).timestamp(), (dt + timedelta(minutes=10)).timestamp()
