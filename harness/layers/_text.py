"""Shared text helpers for the layers.

Matching mirrors the scorer's normalisation (NFC + casefold + collapsed
whitespace) so a claim the scorer would accept is never dropped here just
because a real model changed case or spacing. None of these helpers rewrite
a claim: `trimmed_variants` only yields SUBSTRINGS of the original text
(stripping decoration such as `**`, quotes or a trailing period), which keeps
provenance intact.
"""

from __future__ import annotations

import re
import unicodedata

_WS_RE = re.compile(r"\s+")
_EDGE_CHARS = " \t\r\n*_`\"'“”‘’«»-•>.,;:!?…()[]"
MIN_CHARS = 12


def norm(text) -> str:
    text = "" if text is None else str(text)
    return _WS_RE.sub(" ", unicodedata.normalize("NFC", text).casefold()).strip()


def doc_lines(doc) -> list[str]:
    return [n for n in (norm(raw) for raw in (doc.body or "").splitlines()) if n]


def on_a_line(text: str, lines) -> bool:
    n = norm(text)
    return len(n) >= MIN_CHARS and any(n in line for line in lines)


def trimmed_variants(text: str):
    """The text itself, then the text with decorative edges stripped."""
    yield text
    stripped = text.strip(_EDGE_CHARS)
    if stripped and stripped != text:
        yield stripped
