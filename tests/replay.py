"""End-to-end replay harness: a fake client talks to the running server in real time.

Usage: python -m tests.replay   (server must be running: python -m engine)
Scenarios: quick question, real interruption, "हाँ" while bot talks, long turn with thinking pause.
"""
from __future__ import annotations

import asyncio
import json
import struct
import sys
import time

import numpy as np
import scipy.signal as ss
import websockets
from sanotts import Synthesizer

URL = "ws://127.0.0.1:8765/ws"
FRAME = 320  # 20 ms at 16 kHz
syn = Synthesizer("hi-nano")
syn_en = Synthesizer("heart-nano")


def say(text: str, voice=None) -> np.ndarray:
    a = np.concatenate(list((voice or syn).synthesize_stream(text))).astype(np.float32)
    return ss.resample_poly(a, 2, 3).astype(np.float32) * 0.8


def silence(sec: float) -> np.ndarray:
    return np.zeros(int(16000 * sec), np.float32)


class Client:
    def __init__(self, ws):
        self.ws = ws
        self.events: list[tuple[float, dict]] = []
        self.audio_in: dict[int, int] = {}  # samples received per reply id
        self.played: dict[int, float] = {}
        self.queue: list[tuple[int, int]] = []  # (id, samples) waiting to "play"
        self.stopped: set[int] = set()
        self.t0 = time.monotonic()
        self.user_speaking_until = 0.0

    def t(self) -> float:
        return time.monotonic() - self.t0

    async def recv_loop(self):
        async for msg in self.ws:
            if isinstance(msg, bytes):
                rid = struct.unpack("<I", msg[:4])[0]
                n = (len(msg) - 4) // 2
                if rid not in self.stopped:
                    self.queue.append((rid, n))
                    self.audio_in[rid] = self.audio_in.get(rid, 0) + n
                    self.events.append((self.t(), {"type": "audio", "id": rid, "n": n}))
            else:
                m = json.loads(msg)
                self.events.append((self.t(), m))
                if m["type"] == "stop":
                    self.stopped.add(m["id"])
                    self.queue = [q for q in self.queue if q[0] != m["id"]]

    async def play_loop(self):
        """Consume queued audio at real-time speed (24 kHz) and report progress like the browser does."""
        while True:
            await asyncio.sleep(0.02)
            budget = 480  # 20 ms of 24 kHz
            while budget and self.queue:
                rid, n = self.queue[0]
                take = min(n, budget)
                budget -= take
                if rid:
                    self.played[rid] = self.played.get(rid, 0) + take
                    await self.ws.send(json.dumps({"type": "played", "id": rid, "samples": int(self.played[rid])}))
                self.queue[0] = (rid, n - take)
                if n - take == 0:
                    self.queue.pop(0)

    async def speak(self, audio: np.ndarray):
        pcm = (audio * 32767).astype("<i2")
        start = time.monotonic()
        for i in range(0, len(pcm), FRAME):
            await self.ws.send(pcm[i:i + FRAME].tobytes())
            target = start + (i + FRAME) / 16000
            await asyncio.sleep(max(0, target - time.monotonic()))

    async def wait_for(self, pred, timeout: float) -> tuple[float, dict] | None:
        end = time.monotonic() + timeout
        seen = len(self.events)  # only events that arrive after this call
        while time.monotonic() < end:
            for ev in self.events[seen:]:
                if pred(ev[1]):
                    return ev
            seen = len(self.events)
            await self.speak(silence(0.04))  # keep the mic stream alive (silence)
        return None

    def idle(self) -> bool:
        return not self.queue


async def scenario(name, fn):
    async with websockets.connect(URL, max_size=None) as ws:
        c = Client(ws)
        tasks = [asyncio.create_task(c.recv_loop()), asyncio.create_task(c.play_loop())]
        await c.wait_for(lambda m: m["type"] == "ready", 10)
        try:
            ok, info = await fn(c)
        finally:
            for t in tasks:
                t.cancel()
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {info}")
    return ok


async def quick_question(c: Client):
    a = say("नमस्ते, आज दिल्ली में घूमने के लिए एक अच्छी जगह बताओ?")
    await c.speak(a)
    eos = c.t() - (len(a) - np.flatnonzero(np.abs(a) > 0.01)[-1]) / 16000  # true end of speech
    early = [m for t, m in c.events if m["type"] == "audio" and m["id"] > 0 and t < eos - 0.1]
    ev = await c.wait_for(lambda m: m["type"] == "audio" and m["id"] > 0, 8)
    if not ev:
        return False, "no reply audio"
    lat = (ev[0] - eos) * 1000
    m = next(((t, x) for t, x in reversed(c.events) if x["type"] == "metric"), None)
    await c.wait_for(lambda m: m["type"] == "state" and m["state"] == "listening", 20)
    bot = " ".join(m["text"] for _, m in c.events if m["type"] == "bot")
    if early:
        return False, f"bot started talking before the user finished ({len(early)} chunks)"
    filler = [t for t, m in c.events if m["type"] == "audio" and m["id"] == 0 and t > eos]
    first = min([ev[0]] + filler)
    hmm = f"{(filler[0] - eos) * 1000:.0f} ms" if filler else "none"
    return (first - eos) < 1.0 and lat < 2000, f"soft 'हम्म' at {hmm}, answer at {lat:.0f} ms after user stopped | server metric {m[1] if m else None} | bot: {bot}"


async def interruption(c: Client):
    await c.speak(say("मुझे भारत के इतिहास के बारे में विस्तार से बताओ, पूरी कहानी सुनाओ।"))
    ev = await c.wait_for(lambda m: m["type"] == "audio" and m["id"] > 0, 8)
    if not ev:
        return False, "no reply"
    await c.wait_for(lambda m: False, 1.5)  # let the bot talk for a bit
    t_int = c.t()
    await c.speak(say("रुको रुको, मुझे बस मुग़लों के बारे में बताओ।"))
    st = next(((t, m) for t, m in c.events if m["type"] == "stop" and t >= t_int), None)
    if not st:
        return False, "bot never stopped"
    stop_ms = (st[0] - t_int) * 1000
    await c.wait_for(lambda m: m["type"] == "audio" and m["id"] > st[1]["id"], 8)
    after = [(t, m) for t, m in c.events if t >= t_int]
    cut = next(((t, m) for t, m in after if m["type"] == "bot_cut"), None)
    nxt = next(((t, m) for t, m in after if m["type"] == "audio" and m["id"] > st[1]["id"]), None)
    return stop_ms < 900 and nxt is not None, (
        f"stop sent {stop_ms:.0f} ms after interruption began | remembered as: {cut[1]['text'] if cut else '?'} | "
        f"new reply: {'yes' if nxt else 'no'}")


async def ack_does_not_interrupt(c: Client):
    await c.speak(say("मुझे सुबह जल्दी उठने के तीन तरीक़े बताओ, थोड़ा विस्तार से।"))
    ev = await c.wait_for(lambda m: m["type"] == "audio" and m["id"] > 0, 8)
    if not ev:
        return False, "no reply"
    rid = ev[1]["id"]
    await c.wait_for(lambda m: False, 1.2)
    await c.speak(say("हाँ।"))
    st = await c.wait_for(lambda m: m["type"] == "stop", 1.5)
    gains = [m["value"] for _, m in c.events if m["type"] == "gain"]
    return st is None, f"stopped={'yes' if st else 'no'} (reply {rid}) | gain events {gains}"


async def thinking_pause(c: Client):
    await c.speak(say("मैं सोच रहा था कि"))
    await c.speak(silence(0.45))
    await c.speak(say("इस वीकेंड पर कहीं पहाड़ों में चलें, तुम्हारी क्या राय है?"))
    ev = await c.wait_for(lambda m: m["type"] == "audio" and m["id"] > 0, 8)
    # Pass if the brain answered the WHOLE thought. A false start that the bot abandons within 1.5 s and
    # joins back together ("sorry, go on") is allowed; answering just "मैं सोच रहा था कि" is not.
    users = [m["text"] for _, m in c.events if m["type"] == "user" and m.get("final")]
    cuts = [m["text"] for _, m in c.events if m["type"] == "bot_cut"]
    ok = ev is not None and "सोच" in users[-1] and "पहाड" in users[-1]  # with or without nukta
    return ok, f"brain got: {users[-1] if users else None} | false start: {cuts or 'none'}"


async def understands(c: Client, text: str, voice, must: list[str]):
    await c.speak(say(text, voice))
    ev = await c.wait_for(lambda m: m["type"] == "user" and m.get("final"), 8)
    await c.wait_for(lambda m: m["type"] == "state" and m["state"] == "listening", 25)
    heard = ev[1]["text"] if ev else ""
    bot = " ".join(m["text"] for _, m in c.events if m["type"] == "bot")
    ok = all(w.lower() in heard.lower() for w in must)
    return ok, f"heard: {heard} | bot: {bot[:140]}"


async def english(c: Client):
    return await understands(c, "I am speaking in a different language, can you understand me?", syn_en,
                             ["different language", "understand"])


async def hinglish(c: Client):
    return await understands(c, "यार कल मेरी मीटिंग है, कुछ टिप्स दो ना।", None, ["मीटिंग", "टिप्स"])


async def nepali(c: Client):
    # natural Nepali from OmniVoice (the tiny sanoTTS Nepali voice is too robotic for Whisper)
    import soundfile as sf
    a, sr = sf.read("tests/audio/nepali.wav", dtype="float32")
    a = ss.resample_poly(a, 16000, sr).astype(np.float32) * 0.8
    await c.speak(a)
    ev = await c.wait_for(lambda m: m["type"] == "user" and m.get("final"), 8)
    await c.wait_for(lambda m: m["type"] == "state" and m["state"] == "listening", 25)
    heard = ev[1]["text"] if ev else ""
    bot = " ".join(m["text"] for _, m in c.events if m["type"] == "bot")
    return "हजुर" in heard and "चिन्ता" in heard.replace("चिंता", "चिन्ता"), f"heard: {heard} | bot: {bot[:140]}"


async def typed(c: Client):
    """Typing cuts Guruji off mid-reply and gets an English answer to an English message."""
    await c.speak(say("मुझे भारत के इतिहास के बारे में विस्तार से बताओ।"))
    first = await c.wait_for(lambda m: m["type"] == "audio" and m["id"] > 0, 10)
    await c.wait_for(lambda m: False, 1.5)
    await c.ws.send(json.dumps({"type": "text", "text": "Sorry, one quick thing: what is a good way to sleep early?"}))
    stop = await c.wait_for(lambda m: m["type"] == "stop", 3)
    ev = await c.wait_for(lambda m: m["type"] == "bot" and m["id"] > (first[1]["id"] if first else 0), 10)
    await c.wait_for(lambda m: m["type"] == "state" and m["state"] == "listening", 25)
    if not ev:
        return False, "no answer to the typed message"
    answer = " ".join(m["text"] for _, m in c.events if m["type"] == "bot" and m["id"] == ev[1]["id"])
    latin = sum(ch.isascii() and ch.isalpha() for ch in answer) / max(1, sum(ch.isalpha() for ch in answer))
    return bool(stop) and latin > 0.8, f"stopped first reply: {bool(stop)} | answer: {answer[:140]}"


async def main():
    names = sys.argv[1:] or ["nepali", "english", "hinglish", "quick", "interrupt", "ack", "pause", "typed"]
    table = {"typed": typed, "nepali": nepali, "english": english, "hinglish": hinglish, "quick": quick_question, "interrupt": interruption, "ack": ack_does_not_interrupt, "pause": thinking_pause}
    results = [await scenario(n, table[n]) for n in names]
    print(f"\n{sum(results)}/{len(results)} scenarios passed")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    asyncio.run(main())
