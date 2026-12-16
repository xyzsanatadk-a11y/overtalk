"""Text helpers: cleanup for speech, clause streaming, acknowledgement and echo detection."""
from __future__ import annotations

import re

_EMOJI = re.compile(
    "[\U0001F000-\U0001FFFF☀-➿⬀-⯿️‍]", flags=re.UNICODE
)
_MARKDOWN = re.compile(r"[*_#`>~|]|^\s*(?:[-•]|\d+[.)])\s+", flags=re.MULTILINE)
_SPACES = re.compile(r"\s+")
_BREAK = re.compile(r"[।॥!?.,;:\n]")

ACK_WORDS = {
    "हाँ", "हां", "हा", "हम्म", "हम", "हम्म्म", "अच्छा", "अच्छाा", "ओके", "ठीक", "है", "सही", "जी", "हाँजी",
    "हांजी", "उम्म", "अम्म", "हूँ", "हुँ", "हु", "बिल्कुल", "राइट", "येस", "यस", "या", "यप", "मम",
    "ok", "okay", "haan", "han", "hmm", "hm", "mm", "accha", "acha", "right", "yes", "yeah", "yep",
    "theek", "thik", "sahi", "ji", "uh", "huh",
    "हो", "हजुर", "अँ", "हस्", "ठिक", "ल",  # Nepali
}

# Words that mark a Devanagari sentence as Nepali rather than Hindi.
NEPALI_MARKERS = {
    "छ", "छु", "छौं", "छन्", "छैन", "हुनुहुन्छ", "गर्नुहोस्", "हजुर", "तपाईं", "तपाईँ", "मलाई", "तिमी", "तिमीलाई",
    "भयो", "थियो", "हुन्छ", "गर्छु", "गर्छ", "सक्छु", "सक्नुहुन्छ", "पनि", "अनि", "धेरै", "राम्रो", "कस्तो", "किन",
    "चिन्ता", "नगर्नुहोस्", "बिस्तारै", "सँगै", "हामी", "उहाँ", "यहाँ", "त्यो", "यो", "होइन", "ठिक", "छन",
}
_LATIN = re.compile(r"[A-Za-z]")
_DEVANAGARI = re.compile(r"[\u0900-\u097F]")


def clause_language(text: str) -> str:
    """Language tag for the voice: "en" for Latin-script text, "Nepali" or "hi" for Devanagari."""
    if len(_LATIN.findall(text)) > len(_DEVANAGARI.findall(text)):
        return "en"
    ws = words(text)
    nepali = sum(w in NEPALI_MARKERS for w in ws)
    return "Nepali" if nepali >= max(1, len(ws) // 6) else "hi"


_VOCATIVE = re.compile(r"(?<!\S)बेटा(?:जी)?[,!]?(?=\s|$|[।?])")


def clean_for_speech(text: str) -> str:
    """Remove emojis, markdown, list markers and the "बेटा" vocative small models love; collapse whitespace."""
    text = _VOCATIVE.sub("", _EMOJI.sub("", text))
    text = _MARKDOWN.sub(" ", text)
    return _SPACES.sub(" ", text).strip()


def words(text: str) -> list[str]:
    return [w for w in re.split(r"[\s।॥!?.,;:\"'()\-—]+", text.lower()) if w]


def is_ack_only(text: str) -> bool:
    """True if the text is non-empty and made only of acknowledgement words (हाँ, ok, हम्म...)."""
    ws = words(text)
    return bool(ws) and all(w in ACK_WORDS for w in ws)


def is_echo(partial: str, bot_text: str, threshold: float = 0.6) -> bool:
    """True if most words heard are words the bot itself just said (speaker leaking into the mic)."""
    heard = words(partial)
    if not heard:
        return False
    said = set(words(bot_text))
    return sum(w in said for w in heard) / len(heard) >= threshold


CONTINUATION_WORDS = {  # joiners only: Hindi often ends a sentence on से/में/के ("विस्तार से"), so those don't count
    "कि", "और", "लेकिन", "तो", "क्योंकि", "मतलब", "जैसे", "अगर", "जब", "या", "फिर", "उम्म", "अम्म", "यानी",
    "and", "but", "so", "because", "the", "a", "an", "of", "to", "or", "if", "when", "um", "uh", "like", "i",
}
FINAL_WORDS = {
    "है", "हैं", "था", "थी", "थे", "हो", "हूँ", "हूं", "ना", "न", "क्या", "बताओ", "बताइए", "करो", "सुनाओ",
    "समझाओ", "दो", "चलो", "ठीक", "धन्यवाद", "शुक्रिया", "जी", "गया", "गई", "गए", "सकते", "चाहिए", "हाँ", "नहीं",
}


def text_turn_hint(partial: str) -> float | None:
    """Word-based guess of whether the user finished: low after "कि/और/लेकिन…", high after "है/बताओ/?", else None."""
    if partial.rstrip().endswith("?"):
        return 0.95
    ws = words(partial)
    if not ws:
        return None
    last = ws[-1]
    if last in CONTINUATION_WORDS:
        return 0.05
    if last in FINAL_WORDS or last.endswith(("ओ", "ो", "इए", "िए", "ेंगे", "ूँगा", "ूंगा")):
        return 0.9
    return None


def combine_turn(acoustic: float, partial: str) -> float:
    """Blend Smart Turn's acoustic score with the word hint. Continuation words always win."""
    hint = text_turn_hint(partial)
    if hint is None:
        return acoustic
    if hint < 0.5:
        return min(acoustic, 0.3)
    return max((acoustic + hint) / 2, 0.55)  # a clearly finished sentence never waits for the hard cap


class ClauseSplitter:
    """Turns a token stream into speakable clauses. The first clause is cut early so speech starts fast."""

    def __init__(self, first_max_words: int = 5, max_words: int = 22, min_words: int = 2):
        self.first_max_words = first_max_words
        self.max_words = max_words
        self.min_words = min_words
        self.buf = ""
        self.emitted = 0

    def _limit(self) -> int:
        return self.first_max_words if self.emitted == 0 else self.max_words

    def push(self, token: str) -> list[str]:
        self.buf += token
        out: list[str] = []
        while True:
            clause = self._take()
            if clause is None:
                return out
            out.append(clause)

    def _take(self) -> str | None:
        for m in _BREAK.finditer(self.buf):
            head = self.buf[: m.end()]
            if len(words(head)) >= self.min_words:
                return self._emit(m.end())
        # force a cut at a word boundary when the clause is too long (only on completed words)
        parts = self.buf.split(" ")
        if len(parts) - 1 >= self._limit():
            cut = len(" ".join(parts[: self._limit()]))
            return self._emit(cut)
        return None

    def _emit(self, end: int) -> str | None:
        clause = clean_for_speech(self.buf[:end])
        self.buf = self.buf[end:]
        if not words(clause):
            return None if not self.buf.strip() else self._take()
        self.emitted += 1
        return clause

    def flush(self) -> list[str]:
        rest = clean_for_speech(self.buf)
        self.buf = ""
        if words(rest):
            self.emitted += 1
            return [rest]
        return []
