"""Tidying what a model wrote before it is shown: plain text, one paragraph, a hard length limit."""

from __future__ import annotations

import re

_MARKUP = re.compile(r"[*_`#>]+")
_SPACE = re.compile(r"\s+")


def tidy(text: str | None, limit: int) -> str | None:
    """Plain text (no markdown, no quotation marks round it), whitespace collapsed, cut at a word or sentence end
    within `limit` characters. None if nothing is left."""
    if not text:
        return None
    t = _SPACE.sub(" ", _MARKUP.sub("", text)).strip().strip("\"'“”‘’ ")
    if not t:
        return None
    if len(t) <= limit:
        return t
    cut = t[:limit]
    end = max(cut.rfind(". "), cut.rfind("! "), cut.rfind("? "))
    if end >= limit // 2:
        return cut[: end + 1]
    return cut.rsplit(" ", 1)[0].rstrip(",;:-") + "…"
