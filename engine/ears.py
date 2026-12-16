"""Ears: Silero VAD + streaming Hindi Zipformer ASR + Smart Turn end-of-turn model."""
from __future__ import annotations

import os
import re

import numpy as np
import onnxruntime as ort
import sherpa_onnx

SR = 16000
_TAG = re.compile(r"<?\b(hi|ta|te|ur)>\s*")


class SmartTurn:
    """Probability that the user has finished their turn, from up to 8 s of their audio (16 kHz)."""

    def __init__(self, path: str, threads: int = 1):
        from transformers import WhisperFeatureExtractor

        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(path, sess_options=so, providers=["CPUExecutionProvider"])
        self.fe = WhisperFeatureExtractor(chunk_length=8)

    def prob(self, audio: np.ndarray) -> float:
        n = 8 * SR
        audio = audio[-n:]
        if len(audio) < n:  # pad at the beginning so speech sits at the end
            audio = np.concatenate([np.zeros(n - len(audio), np.float32), audio])
        feats = self.fe(audio, sampling_rate=SR, return_tensors="np", padding="max_length",
                        max_length=n, truncation=True, do_normalize=True).input_features
        out = self.sess.run(None, {"input_features": feats.astype(np.float32)})
        return float(np.asarray(out[0]).reshape(-1)[0])


class Ears:
    def __init__(self, asr_dir: str, vad_model: str, turn_model: str, vad_threshold: float = 0.5, threads: int = 2):
        self.rec = sherpa_onnx.OnlineRecognizer.from_transducer(
            tokens=os.path.join(asr_dir, "tokens.txt"),
            encoder=os.path.join(asr_dir, "encoder.int8.onnx"),
            decoder=os.path.join(asr_dir, "decoder.int8.onnx"),
            joiner=os.path.join(asr_dir, "joiner-hi.int8.onnx"),
            num_threads=threads, sample_rate=SR, feature_dim=80, decoding_method="greedy_search",
        )
        cfg = sherpa_onnx.VadModelConfig()
        cfg.silero_vad.model = vad_model
        cfg.silero_vad.threshold = vad_threshold
        cfg.silero_vad.min_silence_duration = 0.1
        cfg.silero_vad.min_speech_duration = 0.12
        cfg.silero_vad.max_speech_duration = 30.0
        cfg.sample_rate = SR
        self.vad = sherpa_onnx.VoiceActivityDetector(cfg, buffer_size_in_seconds=60)
        self.vad_window = cfg.silero_vad.window_size or 512
        self.turn = SmartTurn(turn_model)
        self._vad_buf = np.zeros(0, np.float32)
        self.stream = self.rec.create_stream()
        self.turn_audio = np.zeros(0, np.float32)
        self.utt_audio = np.zeros(0, np.float32)
        self.speech = False
        self.text = ""  # cached transcript; the recognizer is only touched on the ears thread

    def feed(self, samples: np.ndarray) -> None:
        """Feed 16 kHz float32 mono audio (any length)."""
        self._vad_buf = np.concatenate([self._vad_buf, samples])
        w = self.vad_window
        while len(self._vad_buf) >= w:
            self.vad.accept_waveform(self._vad_buf[:w])
            self._vad_buf = self._vad_buf[w:]
        while not self.vad.empty():
            self.vad.pop()
        self.speech = bool(self.vad.is_speech_detected())
        self.stream.accept_waveform(SR, samples)
        while self.rec.is_ready(self.stream):
            self.rec.decode_stream(self.stream)
        self.text = _TAG.sub("", self.rec.get_result(self.stream)).strip()
        self.turn_audio = np.concatenate([self.turn_audio, samples])[-8 * SR:]
        self.utt_audio = np.concatenate([self.utt_audio, samples])[-30 * SR:]

    def partial(self) -> str:
        return self.text

    def flush(self) -> str:
        """Push 0.4 s of silence through the recognizer so the last spoken word is decoded now."""
        self.stream.accept_waveform(SR, np.zeros(int(0.4 * SR), np.float32))
        while self.rec.is_ready(self.stream):
            self.rec.decode_stream(self.stream)
        self.text = _TAG.sub("", self.rec.get_result(self.stream)).strip()
        return self.text

    def reset_all(self) -> None:
        """Forget everything (new conversation)."""
        self.vad.reset()
        self._vad_buf = np.zeros(0, np.float32)
        self.speech = False
        self.reset_asr()

    def reset_asr(self, preroll_s: float = 0.0) -> None:
        """Start a fresh transcript and turn recording. preroll_s keeps the last bit of audio, so speech that
        began just before the voice detector fired (e.g. the first word of an interruption) isn't clipped."""
        self.rec.reset(self.stream)
        self.text = ""
        keep = self.utt_audio[len(self.utt_audio) - int(preroll_s * SR):] if preroll_s else np.zeros(0, np.float32)
        self.turn_audio = keep.copy()
        self.utt_audio = keep.copy()

    def turn_prob(self) -> float:
        return self.turn.prob(self.turn_audio.copy())
