# Duplex Voice — Design

Date: 2026-12-15

## Intent

A Hindi + English (Hinglish) voice companion that **feels like a true full-duplex model** in conversation:
it listens while it talks, can be interrupted mid-word, says "हम्म / अच्छा" while you talk, and answers almost
instantly. It must be smart, small and smooth on ordinary machines.

The user's rule: **multiple models are fine, but the result must be indistinguishable from one true duplex model.**
No training of the brain (LLM). Fast to deliver.

## Goals

1. **Always listening.** The microphone stream is processed continuously, including while the bot speaks.
2. **Barge-in:** when the user really interrupts, the bot stops within **≤150 ms** (short fade, not a hard cut).
3. **Backchannels both ways:**
   - User says "haan / ok / hmm / अच्छा" while the bot talks → the bot **keeps talking** (does not treat it as an interruption).
   - The user talks for a long time → the bot occasionally drops a short "हम्म / हाँ / अच्छा" at natural pauses, without taking the turn.
4. **Fast reply:** median time from end of user speech to first bot audio **≤ 500 ms** on this PC, ≤ 900 ms on CPU-only machines.
5. **Smart:** answers come from a capable small LLM (Qwen3.5 2B by default, 4B optional), Hinglish-natural, short spoken sentences.
6. **Honest memory of overlaps:** if interrupted, the conversation history records only what the bot actually said aloud, so the next reply follows on naturally ("…हाँ, तो जैसा मैं कह रहा था…" only when appropriate).
7. **Small:** total model footprint ≈ 0.6 GB (0.8B brain) to ≈ 2 GB (2B brain), no cloud.
8. **Measurable:** every turn logs per-stage latency; a replay harness runs recorded conversations to check timing.

## Non-goals (v1)

- Training or fine-tuning any model.
- Voice cloning, emotion control, laughter.
- Phone/telephony integration.
- Multi-user / server deployment.

## Anti-goals (failure even if it "works")

- Bot interrupts itself because it hears its own voice (echo).
- Bot stops talking every time the user says "hmm".
- Bot jumps in while the user is just pausing to think mid-sentence.
- Noticeable dead air (>1 s) before replies, or robotic, list-style answers read aloud.
- Spoken reply contradicts what was cut off (history includes words never spoken).

## Constraints

- Windows 11 dev machine: Ryzen AI 9 HX 375, 63 GB RAM, RTX 5080 Laptop 16 GB. Must also run CPU-only.
- Already installed: Python 3.13, onnxruntime, kokoro-onnx, sounddevice, fastapi, websockets, Ollama
  (models present: `qwen3.5:0.8b-q8_0`, `qwen3.5:2b-q4_K_M`, `qwen3.5:4b`). Kokoro v1.0 ONNX + voices on disk.
- No brain training.

## Approaches considered

| Approach | Trade-off | Decision |
|---|---|---|
| Single-model duplex trained small (text-led, 80 ms clock) | Truly one model; needs training the brain | Rejected — user: no brain training |
| Human-1 (Josh Talks, Moshi-based Hindi full-duplex, ~7B) | True duplex, zero training; GPU-only, weak at staying on topic, no tools | Rejected as product; may be used later only as a "feel" reference |
| **Duplex engine around frozen models** | Smart, small, any machine; duplex behaviour lives in the engine | **Chosen** — user: "multiple models OK, must be indistinguishable" |

## Architecture

```
Browser page (mic + speaker, WebRTC echo cancellation, noise suppression, AGC)
      │  20 ms PCM frames over WebSocket (16 kHz up / 24 kHz down)
      ▼
Python duplex engine — one asyncio loop, 80 ms "tick"
  ├─ Ears:   Silero VAD (2 MB) on every frame
  │          Streaming Hindi Zipformer ASR via sherpa-onnx (indic-lekhan, ~26M, int8) → partial text
  ├─ Turn:   Smart Turn v3.x (ONNX, ~8 MB, Hindi supported) → P(user finished)
  ├─ Floor controller (state machine, see below)
  ├─ Brain:  Ollama, qwen3.5:2b-q4_K_M (configurable), streaming tokens, thinking off,
  │          system prompt kept warm (keep_alive), Hinglish spoken style
  └─ Mouth:  sanoTTS (Ampixa, pure-numpy, streaming `synthesize_stream`), voice `hi-nano`
             (~110k params, 24 kHz) via `pip install "sanotts[piper]"`; clause-by-clause synthesis,
             pre-rendered backchannel/filler clips in the same voice.
             Fallback (config switch): Kokoro v1.0 ONNX Hindi voice, already on disk.
```

Mouth choice (user's decision): sanoTTS replaces Kokoro as the default. Known facts from its card: Hindi `hi-nano`
self-reported WER 10.7 %, UTMOS 3.27 (its weakest nano voice; no non-English listening tests published);
English `heart-nano` TTFA ≈ 2 ms, ≈ 170–190× realtime on one CPU core. The project is GPL-3.0 (espeak-ng G2P),
which matters only if this app is ever distributed. One voice is used for both languages (English words written in
Devanagari) so the bot never audibly switches speakers mid-conversation.

Why the browser: it gives production-grade **echo cancellation for free** on every OS (the hardest part of
always-listening), and lets any device on the LAN (phone, laptop) be the client while the engine runs on one box.

## Floor controller (the "indistinguishable" part)

States: `LISTENING`, `USER_SPEAKING`, `PRE_REPLY`, `BOT_SPEAKING`, `OVERLAP`.

Rules, evaluated every 80 ms tick:

1. **Speculative reply.** When the user goes silent ≥ 160 ms and Smart Turn says finished with p ≥ 0.5, start the LLM
   immediately (`PRE_REPLY`) using the current transcript. Audio is synthesized but **held**.
   - Release audio when silence reaches the adaptive threshold (≈ 250 ms if p ≥ 0.8, ≈ 500 ms if 0.5–0.8).
   - If the user resumes before release → cancel generation silently, back to `USER_SPEAKING`.
   - If p < 0.5 → keep listening up to a hard cap of 1.5 s of silence, then reply anyway.
2. **Backchannel from bot.** In `USER_SPEAKING`, after ≥ 4 s of user speech, at a pause of 250–600 ms where
   Smart Turn says *not* finished, play one short clip (हम्म/हाँ/अच्छा) at low volume; at most once per 6 s, randomized.
3. **Overlap while bot speaks.** VAD speech during `BOT_SPEAKING` → `OVERLAP`, duck bot volume 30 % immediately.
   - If ASR partial within 400 ms is only an acknowledgement word (हाँ, हम्म, अच्छा, ok, haan, right, sahi…) and speech
     ends < 600 ms → restore volume, continue speaking.
   - Otherwise (content words, or speech > 600 ms) → **yield**: 80 ms fade-out, cancel LLM + TTS queue, go to
     `USER_SPEAKING`. Target total stop time ≤ 150 ms from yield decision.
4. **Truthful history.** Track playback position per clause; on yield, the assistant message stored is the text of
   clauses fully played plus the partial clause cut at its estimated word position, marked with "—".
5. **Fillers.** If first LLM token is not ready 600 ms after release (cold model, long prompt), play a filler clip
   ("हम्म…", "एक सेकंड…") — never more than one per turn.

## Brain prompt rules

- Speak like a person on a call: 1–3 short sentences per turn unless asked for more, no lists, no markdown, no emojis.
- Hinglish: Hindi in Devanagari, English words written in Devanagari as Indians say them (मीटिंग, फ़ोन), so Kokoro's
  Hindi voice pronounces them naturally. If the user speaks only English, reply in English but still through the same
  voice, unless listening tests show `hi-nano` mangles English; then the builder may switch to an English sanoTTS
  voice for whole English-only conversations (never mid-conversation).
- Knows it may be interrupted; if history shows a cut-off line, continue naturally instead of repeating.
- Streaming output is split into clauses at । ? ! , and after 6–8 words max for the first clause, so speech starts early.

## Latency budget (target, GPU machine)

| Stage | Budget |
|---|---|
| End-of-speech detect (silence + Smart Turn) | 160–250 ms |
| LLM time-to-first-clause (warm, prompt cached) | 150–200 ms |
| sanoTTS first chunk (CPU) | ≈ 5–25 ms |
| Network/audio buffer | 40 ms |
| **Total to first audio** | **≈ 400–550 ms** (speculation hides part of it) |

## Deliverables

1. `engine/` Python package: audio I/O over WebSocket, VAD, ASR, turn detector, floor controller, LLM client, TTS, logging.
2. `web/index.html`: one page — talk button, live transcript of both sides, live state indicator, latency readout.
3. `models/` download script (fetches ASR, Smart Turn, Silero VAD; reuses existing Kokoro + Ollama models).
4. `config.yaml`: model choices (brain size, voice, thresholds).
5. Replay harness: feeds recorded two-sided scenarios (interrupt, backchannel, thinking-pause, quick question)
   and reports latencies + whether each rule fired correctly.
6. `README.md`: one-command start (`python -m engine`), how to open from a phone on the LAN.

## Open items left to the builder

- If the streaming Hindi Zipformer's accuracy is too poor on real Hinglish, swap in a Whisper-small Hindi model
  that re-decodes only the final segment (partials still from Zipformer). Decide after testing with real speech.
- First build step: a 10-sentence Hinglish listening A/B of sanoTTS `hi-nano` vs the 1.50M Hindi browser voice
  (`web/voices/hindi`, if loadable from Python) vs Kokoro `hf_alpha`. sanoTTS stays default unless it is clearly
  unintelligible; report the result to the user either way.
- Web search tool: **v1.1**, after the core feel is right (DuckDuckGo query on intent, filler covers the wait).
