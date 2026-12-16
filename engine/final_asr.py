"""Final transcript of a whole user turn with Whisper large-v3-turbo (Hindi, English and Hinglish)."""
from __future__ import annotations

import glob
import logging
import os
import sys

import numpy as np

log = logging.getLogger("duplex")

# Whisper often "hears" these in noise or echo; never treat them as a real turn.
HALLUCINATIONS = {"thank you.", "thanks for watching!", "you", ".", "धन्यवाद।", "धन्यवाद", "शुक्रिया", "सब्सक्राइब करें"}


def _add_cuda_dlls() -> None:
    """Make the pip-installed CUDA libraries (cuBLAS, cuDNN) visible on Windows."""
    for d in glob.glob(os.path.join(sys.prefix, "Lib", "site-packages", "nvidia", "*", "bin")):
        os.add_dll_directory(d)
        os.environ["PATH"] = d + os.pathsep + os.environ["PATH"]


def _avg_logprob(segs) -> float:
    return float(np.mean([s.avg_logprob for s in segs])) if segs else -9.0


def trim_to_speech(audio: np.ndarray, sr: int = 16000) -> np.ndarray:
    """Cut the silence before the first and after the last speech (pauses in between are kept).
    Whisper garbles a short phrase that follows many seconds of silence."""
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    ts = get_speech_timestamps(audio, VadOptions(min_silence_duration_ms=400, speech_pad_ms=250))
    if not ts:
        return np.zeros(0, np.float32)
    start, end = ts[0]["start"], ts[-1]["end"]
    return audio[max(0, start): min(len(audio), end)]


class FinalASR:
    def __init__(self, model: str = "large-v3-turbo", device: str = "cuda", compute_type: str = "int8_float16"):
        _add_cuda_dlls()
        from faster_whisper import WhisperModel

        try:
            self.m = WhisperModel(model, device=device, compute_type=compute_type)
            self.transcribe(np.zeros(16000, np.float32))  # warm-up
            log.info("final ASR: whisper %s on %s", model, device)
        except Exception as e:  # no GPU: fall back to a CPU-sized model
            log.warning("whisper on %s failed (%s); using 'small' on CPU", device, e)
            self.m = WhisperModel("small", device="cpu", compute_type="int8")

    def transcribe(self, audio: np.ndarray, lock: str = "auto") -> tuple[str, str]:
        """Return (text, language) with language in hi/ne/en. `lock` forces one language ("auto" decides)."""
        audio = trim_to_speech(audio)
        if len(audio) < 1600:
            return "", ""
        opts = dict(beam_size=1, condition_on_previous_text=False, without_timestamps=True, vad_filter=False,
                    max_new_tokens=128, repetition_penalty=1.15, no_repeat_ngram_size=3)  # no "जुजुजुजु" loops
        if lock in ("hi", "ne", "en"):
            text, lang = self._decode(audio, lock, opts)[0], lock
        else:
            text, lang = self._auto(audio, opts)
        if text.lower().strip(" .!?") in HALLUCINATIONS:
            return "", lang
        return text, lang

    def _auto(self, audio: np.ndarray, opts: dict) -> tuple[str, str]:
        """Hindi first. Whisper's detector calls an Indian speaker's Hindi/Hinglish "English", and decoding Hindi
        audio as English TRANSLATES it, so the Devanagari reading is the default. Read as Hindi, real English comes
        out in Latin letters anyway; that, or a detector and a decoder that are both clearly sure, means English."""
        _, _, probs = self.m.detect_language(audio)
        p = dict(probs)
        dev = "ne" if p.get("ne", 0) > p.get("hi", 0) + p.get("ur", 0) else "hi"
        text, conf = self._decode(audio, dev, opts)
        latin = sum(c.isascii() and c.isalpha() for c in text)
        letters = max(1, sum(c.isalpha() for c in text))
        if latin / letters > 0.6:  # the Hindi reading itself came out as English
            return self._decode(audio, "en", opts)[0] if p.get("en", 0) > 0.3 else text, "en"
        if p.get("en", 0) >= 0.9:
            en_text, en_conf = self._decode(audio, "en", opts)
            log.debug("hi %.2f vs en %.2f", conf, en_conf)
            if en_conf > conf + 0.4:
                return en_text, "en"
        return text, dev

    def _decode(self, audio: np.ndarray, lang: str, opts: dict) -> tuple[str, float]:
        segs, _ = self.m.transcribe(audio, language=lang, **opts)
        segs = list(segs)
        return " ".join(s.text for s in segs).strip(), _avg_logprob(segs)
