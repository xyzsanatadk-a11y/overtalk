# Changelog

Each release gets a version tag (`v0.1.0`, `v0.2.0`, …) and a GitHub release with these notes. The format follows
[Keep a Changelog](https://keepachangelog.com), and versions follow [Semantic Versioning](https://semver.org).

## Next milestones

- **v0.2: Faster answers.** Bring the spoken answer under 1 s, by streaming the voice word by word and starting
  Whisper while the user is still talking.
- **v0.3: Better ears.** Use a Nepali- and Hindi-tuned speech model, and add a language picker on the page.
- **v0.4: Anywhere.** Add HTTPS for phones on the same Wi-Fi, a one-file Windows installer, and a tested macOS path.
- **v0.5: Memory.** Optionally remember earlier conversations on this computer.

## [0.1.0]: 2026-12-15, first public release

### Added
- A full-duplex conversation engine. An 80 ms turn-taking clock starts replies speculatively, lets them out once the
  turn has ended, and lets you interrupt at any time. Backchannels ("हाँ", "ok") don't stop the reply, and echo is
  ignored.
- Hindi, Nepali and English. Whisper large-v3-turbo reads each turn, choosing Hindi first so Hinglish isn't
  translated. Nepali is recognised from its words.
- Guruji, a calm mentor voice: one OmniVoice voice for all three languages at 0.8× speed, with soft "हम्म…" fillers.
  He always speaks respectfully: तपाईं in Nepali, आप in Hindi.
- A web page with a glowing orb that follows who is speaking, a two-line caption whose words light up as Guruji says
  them, a conversation sidebar, and a box for typing.
- `scripts/setup.py`, a one-command install on Windows and Linux.
- Privacy by default: nothing leaves the computer, and recordings are saved only if `privacy.save_recordings` is on.
