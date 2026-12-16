# Overtalk

**A voice companion you can talk over, like a real phone call.** It listens while it speaks, stops when you
cut in, carries on when you just say "हाँ" or "ok", and answers in Hindi, Nepali or English. Everything runs
on your own computer: no account, no cloud, nothing leaves the machine.

The voice inside is **Guruji**, a calm mentor.

![Overtalk: a glowing orb in the middle of a dark blue page, with a box to type underneath](docs/screenshot.png)

## What it does

- **Full duplex.** Guruji keeps listening while he talks. Interrupt him and he fades out within about half a
  second. A short "हाँ", "हम्म" or "ok" doesn't stop him, and neither does his own voice coming back through
  your speakers.
- **Three languages, one voice.** Speak Hindi, Nepali, English or a mix. He answers in the language you used, in
  the same voice.
- **Natural pauses.** He doesn't jump in while you're thinking ("मैं सोच रहा था कि…"). He says a soft "हम्म…"
  while he forms an answer.
- **Honest memory.** If you cut him off, he remembers only what you actually heard.
- **Type instead.** Type in the box when you'd rather not speak. Typing works without a microphone.

## What you need

| | Minimum | Tested on |
|---|---|---|
| Computer | Windows 10/11 or Linux, Python 3.10+ | Windows 11, Python 3.13 |
| Graphics | NVIDIA GPU with 8 GB or more for the natural voice; it also runs on the CPU, but much slower | RTX 5080 Laptop (16 GB) |
| Disk | about 10 GB (models and PyTorch) | |
| Brain | [Ollama](https://ollama.com) | Qwen3.5 4B |
| Browser | Chrome or Edge | Edge |

macOS should work with the CPU paths, but hasn't been tested.

## Install

```bash
git clone https://github.com/xyzsanatadk-a11y/overtalk.git
cd overtalk
python scripts/setup.py
```

`setup.py` does everything once:
1. It creates `.venv` for the engine and downloads the small speech models (about 40 MB).
2. It creates `.venv-omni` for the voice and installs PyTorch and OmniVoice (about 3 GB).
3. It runs `ollama pull qwen3.5:4b` if Ollama is installed.

No NVIDIA GPU? Run `python scripts/setup.py --no-voice` to use a tiny robotic voice instead.

## Start

```bash
# Windows
.\.venv\Scripts\python.exe -m engine
# Linux / macOS
.venv/bin/python -m engine
```

The first start takes about a minute, while Whisper and OmniVoice download and load. Then open
**http://127.0.0.1:8765** and tap the light. Headphones work best, but speakers are fine: the browser
cancels the echo.

## How fast

These were measured on the test laptop, from the moment you stop talking:

| | Time |
|---|---|
| Soft "हम्म…" | about 0.7–1 s |
| Spoken answer begins | about 1.5–1.8 s |
| Answer to a typed message | about 1 s |
| He stops after you interrupt | about 0.5–0.8 s |

## How it works

Five small models, each running on its own, held together by one turn-taking clock:

| Part | Model | Job |
|---|---|---|
| Voice activity | [Silero VAD](https://github.com/snakers4/silero-vad) | Is someone speaking right now? |
| Quick ears | Streaming Hindi Zipformer ([indic-lekhan](https://huggingface.co/Henil1/indic-lekhan)) | Live words, to tell "हाँ" from a real interruption |
| Turn end | [Smart Turn v3.2](https://github.com/pipecat-ai/smart-turn) + a check on the last words | Has the user finished, or is this a thinking pause? |
| Ears | [Whisper large-v3-turbo](https://github.com/SYSTRAN/faster-whisper) | What exactly did they say, and in which language? |
| Brain | [Qwen3.5 4B](https://ollama.com/library/qwen3.5) via Ollama | What should Guruji say? |
| Voice | [OmniVoice](https://github.com/k2-fsa/OmniVoice) | Say it in Guruji's voice |

The **floor controller** (`engine/floor.py`) ticks every 80 ms:
- It starts thinking 80 ms into every pause, so the answer is already forming.
- It lets the answer out only once it's sure you've finished: 200 ms of silence when sure, 450 ms when unsure,
  1.2 s at most.
- If you keep talking, the half-made answer is thrown away. You never hear it.

The full design is in [docs/2026-12-15-duplex-voice-design.md](docs/2026-12-15-duplex-voice-design.md).

## Settings

Change anything in `config.toml`. To change settings on your machine only, put them in `config.local.toml`,
which uses the same sections and is never committed.

| Setting | What it does |
|---|---|
| `brain.model` | Any Ollama model. `qwen3.5:4b` gives the best Hindi; `qwen3.5:2b-q4_K_M` suits smaller machines. |
| `mouth.omni_speed` | Speaking pace; 0.8 is calm. |
| `mouth.omni_steps` | Voice quality: 8 is fast, 16 richer and about twice as slow. |
| `mouth.omni_voice` | Any voice in `voices/voices.json`. Add your own by giving a 5–10 s clip and its transcript. |
| `ears.final_device` | `cuda` or `cpu` for Whisper. |
| `privacy.save_recordings` | `true` keeps each sentence you say in `out/turns/` for debugging. Off by default. |

## Privacy

- Overtalk makes no network calls while you talk. The models are downloaded once, during setup and the first start.
- Your voice is not stored unless you turn on `privacy.save_recordings`.
- The conversation lives only in memory and is gone when you close the page.

## Tests

```bash
.venv/bin/python -m pytest -q tests/test_logic.py   # turn-taking, text and memory logic
.venv/bin/python -m tests.replay                    # end to end: speaks into the running engine in real time
```

`tests.replay` checks the following against the running engine:
- Hindi, Nepali, English and Hinglish understanding
- reply speed
- a real interruption
- that a "हाँ" doesn't interrupt
- that a thinking pause doesn't make Guruji jump in
- typed messages

## Known limits

- **A 4B brain makes mistakes.** It sounds natural but sometimes invents facts. Use a bigger Ollama model if you
  have the memory.
- **Quiet or distant microphones** make Whisper mishear, especially in Nepali. Speak close to the mic.
- **One conversation at a time** per running engine.
- **A phone on the same Wi-Fi** needs HTTPS, because browsers only allow the microphone on `localhost` or HTTPS.

## Roadmap and changes

See [CHANGELOG.md](CHANGELOG.md) for releases and what's next.

## License

Overtalk is released under the [Apache License 2.0](LICENSE).

The models it downloads have their own licenses: OmniVoice (Apache-2.0), Whisper (MIT), Qwen3.5 (Apache-2.0),
Silero VAD (MIT), Smart Turn and indic-lekhan (see their pages). The optional fallback voice, sanoTTS, is
GPL-3.0 and is installed only for tests or with `--no-voice`.
