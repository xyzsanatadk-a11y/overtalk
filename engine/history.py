"""What the bot actually said aloud, given how much audio the listener has heard."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class SpokenClause:
    text: str
    start: int  # first sample of this clause within the reply's audio
    end: int  # one past the last sample


def spoken_text(clauses: list[SpokenClause], played: int) -> tuple[str, bool]:
    """Return (text heard so far, was_cut). A clause cut mid-way keeps the words proportionally heard + '—'."""
    out: list[str] = []
    for c in clauses:
        if played >= c.end:
            out.append(c.text)
            continue
        if played > c.start:
            ws = c.text.split()
            n = int(len(ws) * (played - c.start) / max(1, c.end - c.start))
            if n:
                out.append(" ".join(ws[:n]))
        text = " ".join(out).strip()
        return (text + "—") if text else "—", True
    return " ".join(out).strip(), False
