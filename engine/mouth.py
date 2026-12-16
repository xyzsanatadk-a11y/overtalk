"""Mouth: turns clauses into speech.

OmniMouth (default): OmniVoice cloning one voice for Hindi, Nepali and English, run as a helper process on the GPU.
SanoMouth (fallback): sanoTTS, tiny and CPU-only, robotic.
Both pre-render the short backchannels and fillers so they play instantly.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import random
import subprocess
import tempfile
import threading
from pathlib import Path

import numpy as np

from .text import clause_language

log = logging.getLogger("duplex")
ROOT = Path(__file__).resolve().parent.parent
BACKCHANNELS = ["हम्म।", "हाँ।", "अच्छा।", "हम्म, हाँ।", "अच्छा, अच्छा।"]
# A mentor's soft "thinking" sound while the answer forms, in the user's language.
FILLERS = {"hi": ["हम्म…", "अच्छा…", "हम्म, देखिए…"], "ne": ["हम्म…", "हजुर…", "ल, हेर्नुस्…"],
           "en": ["Hmm…", "I see…", "Right…"]}


class _Clips:
    def _make_clips(self) -> None:
        self.backchannels = [self._cached(t) * 0.6 for t in BACKCHANNELS]  # softer than normal speech
        self.fillers = {lang: [self._cached(t) for t in ts] for lang, ts in FILLERS.items()}

    def _cached(self, text: str) -> np.ndarray:
        return self.synth(text)

    def backchannel(self) -> np.ndarray:
        return random.choice(self.backchannels)

    def filler(self, lang: str = "hi") -> np.ndarray:
        return random.choice(self.fillers.get(lang, self.fillers["hi"]))


class SanoMouth(_Clips):
    def __init__(self, voice: str = "hi-nano"):
        from sanotts import Synthesizer

        self.syn = Synthesizer(voice)
        self.sr = int(self.syn.sample_rate)
        self.synth("नमस्ते")  # warm-up: first call is ~100x slower
        self._make_clips()

    def synth(self, text: str) -> np.ndarray:
        chunks = list(self.syn.synthesize_stream(text))
        audio = np.concatenate(chunks).astype(np.float32) if chunks else np.zeros(0, np.float32)
        return _trim(audio, self.sr)


class OmniMouth(_Clips):
    def __init__(self, python: str, library: str, voice: str, steps: int = 8, speed: float = 0.8):
        library = _resolve(library)
        lib = json.loads(library.read_text(encoding="utf-8"))
        lib = lib.get("voices", lib)
        entry = lib[voice]
        ref = library.parent / entry["file"]
        ref_audio = str(ref if ref.exists() else library.parent / "clips" / entry["file"])
        ref_txt = Path(tempfile.gettempdir()) / f"duplex_ref_{voice}.txt"
        ref_txt.write_text(entry["transcript"], encoding="utf-8")
        self.speed, self.key = speed, f"{voice}-{steps}-{speed}"
        self.lock = threading.Lock()
        # The engine puts its own CUDA/cuDNN (for Whisper) on PATH; the OmniVoice env must use its own, or
        # torch fails with CUDNN_STATUS_SUBLIBRARY_VERSION_MISMATCH.
        env = os.environ.copy()
        env["PATH"] = os.pathsep.join(p for p in env.get("PATH", "").split(os.pathsep)
                                      if not ("site-packages" in p and "nvidia" in p))
        self.proc = subprocess.Popen(
            [python, str(ROOT / "engine" / "omni_worker.py"), ref_audio, str(ref_txt), str(steps), str(speed)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(ROOT / "out" / "omni_worker.log", "w"),
            env=env,
        )
        ready = json.loads(self.proc.stdout.readline() or b"{}")
        if not ready.get("ready"):
            raise RuntimeError("OmniVoice worker failed to start; see out/omni_worker.log")
        self.sr = int(ready["sr"])
        log.info("OmniVoice ready (voice %s, speed %.2f, %d steps)", voice, speed, steps)
        self._make_clips()

    def synth(self, text: str) -> np.ndarray:
        req = {"text": text, "lang": clause_language(text), "speed": self.speed}
        with self.lock:
            self.proc.stdin.write((json.dumps(req, ensure_ascii=False) + "\n").encode())
            self.proc.stdin.flush()
            n = json.loads(self.proc.stdout.readline())["n"]
            raw = self.proc.stdout.read(n * 4)
        return _trim(np.frombuffer(raw, dtype="<f4").astype(np.float32), self.sr)

    def _cached(self, text: str) -> np.ndarray:
        """Clips are rendered once per voice/speed and kept on disk, so restarts stay fast."""
        import soundfile as sf

        d = ROOT / "out" / "clips"
        d.mkdir(parents=True, exist_ok=True)
        f = d / f"{self.key}-{hashlib.md5(text.encode()).hexdigest()[:10]}.wav"
        if f.exists():
            a, _ = sf.read(f, dtype="float32")
            return a
        a = self.synth(text)
        sf.write(f, a, self.sr)
        return a

    def close(self) -> None:
        try:
            self.proc.kill()
        except OSError:
            pass


def _resolve(path: str | Path) -> Path:
    p = Path(path).expanduser()
    return p if p.is_absolute() else ROOT / p


def find_omni_python(configured: str = "") -> str:
    """The Python that has OmniVoice: the config, then $OMNIVOICE_PYTHON, then the setup script's .venv-omni."""
    for c in (configured, os.environ.get("OMNIVOICE_PYTHON", "")):
        if c:
            return str(_resolve(c))
    for c in (ROOT / ".venv-omni" / "Scripts" / "python.exe", ROOT / ".venv-omni" / "bin" / "python"):
        if c.exists():
            return str(c)
    raise FileNotFoundError("OmniVoice not installed: run `python scripts/setup.py` or set mouth.omni_python")


def make_mouth(cfg: dict):
    if cfg.get("engine", "omnivoice") == "omnivoice":
        try:
            return OmniMouth(find_omni_python(cfg.get("omni_python", "")), cfg.get("omni_library", "voices/voices.json"),
                             cfg.get("omni_voice", "guruji"),
                             int(cfg.get("omni_steps", 8)), float(cfg.get("omni_speed", 0.8)))
        except Exception as e:  # noqa: BLE001
            log.error("OmniVoice unavailable (%s); falling back to sanoTTS", e)
    try:
        return SanoMouth(cfg.get("voice", "hi-nano"))
    except ImportError as e:
        raise RuntimeError("No voice available: install OmniVoice (python scripts/setup.py) "
                           "or the small fallback (pip install sanotts)") from e


def _trim(a: np.ndarray, sr: int, thresh: float = 0.01, keep_ms: int = 40) -> np.ndarray:
    """Trim leading/trailing silence, keeping a short natural margin."""
    idx = np.flatnonzero(np.abs(a) > thresh)
    if not len(idx):
        return a
    k = sr * keep_ms // 1000
    return a[max(0, idx[0] - k): idx[-1] + k]
