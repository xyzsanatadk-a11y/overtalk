"""One live conversation: runs the 80 ms tick, wires ears → floor → brain → mouth → client."""
from __future__ import annotations

import asyncio
import json
import os
import logging
import struct
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from .brain import Brain
from .ears import Ears
from .floor import Act, Floor, Obs, State
from .history import SpokenClause, spoken_text
from .text import ClauseSplitter, clause_language, combine_turn, is_echo, words

log = logging.getLogger("duplex")
TICK_MS = 80
CLIP_ID = 0
TURN_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "out", "turns")


@dataclass
class Reply:
    id: int
    user_text: str
    eos_ms: int  # when the user's speech ended
    started_ms: int
    clauses: list[SpokenClause] = field(default_factory=list)
    held: list[tuple[str, np.ndarray]] = field(default_factory=list)
    total: int = 0  # samples synthesized
    sent: int = 0  # samples sent to the client
    played: int = 0  # samples the client reports as played
    released: bool = False
    gen_done: bool = False
    first_token_ms: int | None = None
    first_audio_ms: int | None = None
    first_sent_ms: int | None = None
    task: asyncio.Task | None = None
    audio: np.ndarray | None = None  # the user's utterance, for Whisper
    asr_ms: int = 0
    lang: str = "hi"
    discarded: bool = False
    transcribed: asyncio.Event = field(default_factory=asyncio.Event)

    @property
    def text(self) -> str:
        return " ".join(c.text for c in self.clauses)


class Session:
    def __init__(self, ws, ears: Ears, mouth, brain: Brain, floor: Floor, final_asr=None, save_turns: bool = False):
        self.ws, self.ears, self.mouth, self.brain, self.floor = ws, ears, mouth, brain, floor
        self.final_asr = final_asr
        self.save_turns = save_turns  # keep what Whisper heard in out/turns (off unless config says so)
        self.lang_lock = "auto"  # the page's language choice: auto, hi, ne or en
        self.typed: list[str] = []  # messages typed on the page, answered on the next tick
        self.final_x = ThreadPoolExecutor(1, thread_name_prefix="whisper")
        self.last_bot_text, self.last_bot_end = "", -10**9
        self.asr_job = 0  # only the newest Whisper job runs; stale speculative ones are skipped
        self.carry_audio: np.ndarray | None = None  # user's audio from a turn the bot jumped into too early
        self.ears_x = ThreadPoolExecutor(1, thread_name_prefix="ears")
        self.turn_x = ThreadPoolExecutor(1, thread_name_prefix="turn")
        self.mouth_x = ThreadPoolExecutor(1, thread_name_prefix="mouth")
        self.inbox: list[np.ndarray] = []
        self.turn_prob: float | None = None
        self.reply: Reply | None = None
        self.next_id = 1
        self.t0 = time.monotonic()
        self.last_state = None
        self.last_partial = ""
        self.closed = False

    def now(self) -> int:
        return int((time.monotonic() - self.t0) * 1000)

    # ---------------- client I/O --------------------------------------------------------------------
    async def send_json(self, **msg) -> None:
        if not self.closed:
            await self.ws.send_text(json.dumps(msg, ensure_ascii=False))

    async def send_audio(self, rid: int, audio: np.ndarray) -> None:
        pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes()
        if not self.closed:
            await self.ws.send_bytes(struct.pack("<I", rid) + pcm)

    def on_audio(self, data: bytes) -> None:
        self.inbox.append(np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0)

    def on_message(self, msg: dict) -> None:
        if msg.get("type") == "text" and str(msg.get("text", "")).strip():
            self.typed.append(str(msg["text"]).strip()[:500])
        if msg.get("type") == "lang" and msg.get("value") in ("auto", "hi", "ne", "en"):
            self.lang_lock = msg["value"]
            log.info("language: %s", self.lang_lock)
        if msg.get("type") == "played" and self.reply and msg.get("id") == self.reply.id:
            self.reply.played = max(self.reply.played, int(msg.get("samples", 0)))

    # ---------------- tick loop ---------------------------------------------------------------------
    async def run(self) -> None:
        loop = asyncio.get_running_loop()
        await self.send_json(type="ready", sr_out=self.mouth.sr)
        next_t = time.monotonic()
        while not self.closed:
            next_t += TICK_MS / 1000
            if self.inbox:
                audio, self.inbox = np.concatenate(self.inbox), []
                await loop.run_in_executor(self.ears_x, self.ears.feed, audio)
            await self.tick()
            await asyncio.sleep(max(0, next_t - time.monotonic()))

    async def tick(self) -> None:
        r = self.reply
        if r and r.first_sent_ms is not None:  # fallback if the client's "played" reports lag or stop
            est = (self.now() - r.first_sent_ms - 500) * self.mouth.sr // 1000
            r.played = max(r.played, min(r.sent, est))
        speech = self.ears.speech
        if speech:
            self.turn_prob = None
        partial = self.ears.partial()
        obs = Obs(
            now=self.now(), speech=speech, partial=partial, turn_prob=self.turn_prob,
            reply_ready=bool(r and r.total > 0),
            reply_done=bool(r and r.released and r.gen_done and r.played >= r.sent - self.mouth.sr // 10),
            bot_text=r.text if r else (self.last_bot_text if self.now() - self.last_bot_end < 1500 else ""),
        )
        if self.typed:
            await self.answer_typed(self.typed.pop(0))
            return
        prev = self.floor.state
        acts = self.floor.step(obs)
        for a in acts:
            await self.act(a, obs)
        if prev == State.BOT_SPEAKING and self.floor.state == State.LISTENING and self.reply:
            self.finish_reply(cut=False)
        if self.floor.state != self.last_state:
            self.last_state = self.floor.state
            await self.send_json(type="state", state=self.floor.state.value)
        if partial != self.last_partial:
            self.last_partial = partial
            await self.send_json(type="user", text=partial, final=False)

    # ---------------- actions -----------------------------------------------------------------------
    async def act(self, a: Act, o: Obs) -> None:
        loop = asyncio.get_running_loop()
        if a == Act.REQUEST_TURN_PROB:
            self.turn_prob = None
            asyncio.create_task(self.compute_turn_prob())
        elif a == Act.START_REPLY:
            eos = self.floor.silence_start if self.floor.silence_start is not None else o.now
            self.start_reply(None, eos, o.now)  # the transcript is filled in by Whisper inside generate()
        elif a == Act.CANCEL_REPLY:
            log.info("speculative reply cancelled (user kept talking)")
            self.cancel_reply()
        elif a == Act.RELEASE and self.reply:
            r = self.reply
            r.released = True
            if r.transcribed.is_set():
                if await self._drop_if_discarded(r):
                    return
                await self.send_json(type="user", text=r.user_text, final=True)
            await loop.run_in_executor(self.ears_x, self.ears.reset_asr)
            self.last_partial = ""
            for clause, chunk in r.held:
                await self._send_reply_chunk(r, clause, chunk)
            r.held.clear()
        elif a == Act.BACKCHANNEL:
            await self.send_audio(CLIP_ID, self.mouth.backchannel())
            await self.send_json(type="backchannel")
        elif a == Act.FILLER:
            await self.send_audio(CLIP_ID, self.mouth.filler(self.reply.lang if self.reply else "hi"))
        elif a == Act.DUCK:
            await self.send_json(type="gain", value=0.6)
        elif a == Act.UNDUCK:
            await self.send_json(type="gain", value=1.0)
        elif a == Act.YIELD:
            if self.reply:
                await self.send_json(type="stop", id=self.reply.id)
                self.finish_reply(cut=True)
        elif a == Act.RESET_ASR:
            preroll = 0.5 if self.floor.state == State.OVERLAP else 0.0
            await loop.run_in_executor(self.ears_x, self.ears.reset_asr, preroll)
            self.last_partial = ""

    async def compute_turn_prob(self) -> None:
        loop = asyncio.get_running_loop()
        t = time.monotonic()
        acoustic = await loop.run_in_executor(self.turn_x, self.ears.turn_prob)
        partial = self.ears.partial()
        p = combine_turn(acoustic, partial)
        if not self.ears.speech:
            self.turn_prob = p
        log.info("turn end p=%.2f (acoustic %.2f, %.0f ms) | %s", p, acoustic, (time.monotonic() - t) * 1000, partial[-40:])

    def _save_heard(self, r: Reply) -> None:
        """Keep every clip Whisper read, named by time and with its transcript, to debug recognition."""
        if not self.save_turns or r.audio is None:
            return
        import soundfile as sf

        os.makedirs(TURN_DIR, exist_ok=True)
        stem = os.path.join(TURN_DIR, time.strftime("%H%M%S") + f"_{r.id}")
        sf.write(stem + ".wav", r.audio, 16000)
        with open(stem + ".txt", "w", encoding="utf-8") as f:
            f.write(f"{r.lang}\t{r.user_text}\n")

    async def _drop_if_discarded(self, r: Reply) -> bool:
        """Whisper heard nothing real (noise or our own echo): forget the turn without saying anything."""
        if not r.discarded:
            return False
        log.info("turn %d discarded (no real speech)", r.id)
        if self.reply is r:
            self.reply = None
        self.floor.state = State.LISTENING
        await asyncio.get_running_loop().run_in_executor(self.ears_x, self.ears.reset_asr)
        return True

    async def answer_typed(self, text: str) -> None:
        """Typed input skips listening: stop whatever Guruji is saying and answer the text."""
        if self.reply:
            if self.reply.released:
                await self.send_json(type="stop", id=self.reply.id)
                self.finish_reply(cut=True)
            else:
                self.cancel_reply()
        await asyncio.get_running_loop().run_in_executor(self.ears_x, self.ears.reset_asr)
        self.last_partial = ""
        now = self.now()
        r = self.start_reply(text, now, now)
        lang = clause_language(text)
        r.lang = "ne" if lang == "Nepali" else lang if lang in ("hi", "en") else "hi"
        r.transcribed.set()
        r.released = True
        self.floor.typed_turn(now)
        log.info("typed (%s): %s", r.lang, text)
        await self.send_json(type="user", text=text, final=True, typed=True)
        self.last_state = self.floor.state
        await self.send_json(type="state", state=self.floor.state.value)

    def start_reply(self, text: str | None, eos_ms: int, started_ms: int) -> Reply:
        self.cancel_reply()
        r = Reply(self.next_id, text or "", eos_ms, started_ms)
        r.audio = None if text else self.ears.utt_audio.copy()
        if r.audio is not None and self.carry_audio is not None:  # re-hear the whole sentence in one go
            r.audio = np.concatenate([self.carry_audio, np.zeros(3200, np.float32), r.audio])
        self.next_id += 1
        self.reply = r
        r.task = asyncio.create_task(self.generate(r))
        return r

    def cancel_reply(self) -> None:
        if self.reply and self.reply.task and not self.reply.task.done():
            self.reply.task.cancel()
        self.reply = None

    def finish_reply(self, cut: bool) -> None:
        r = self.reply
        if not r:
            return
        said, was_cut = spoken_text(r.clauses, r.played) if cut else (r.text, False)
        if cut and r.played < self.mouth.sr * 1.5 and r.audio is not None:  # typed turns are always kept
            # The bot barely started (it jumped into a pause): treat it as if it never spoke and join the
            # user's words to whatever they say next, like a person saying "sorry, go on".
            self.carry_audio = r.audio
            log.info("turn %d false start; will re-hear with what comes next: %s", r.id, r.user_text)
            self.cancel_reply()
            return
        self.carry_audio = None
        self.brain.commit(r.user_text, said)
        self.last_bot_text, self.last_bot_end = r.text, self.now()

        if cut:
            asyncio.create_task(self.send_json(type="bot_cut", id=r.id, text=said))
        log.info("turn %d %s | user: %s | bot: %s", r.id, "CUT" if was_cut else "done", r.user_text, said)
        self.cancel_reply()

    # ---------------- generation --------------------------------------------------------------------
    async def generate(self, r: Reply) -> None:
        loop = asyncio.get_running_loop()
        splitter = ClauseSplitter()
        try:
            if not r.user_text:
                t = time.monotonic()
                if self.final_asr is not None:
                    self.asr_job += 1
                    job = self.asr_job

                    def run(audio=r.audio):
                        return self.final_asr.transcribe(audio, self.lang_lock) if job == self.asr_job else ("", "stale")

                    r.user_text, lang = await loop.run_in_executor(self.final_x, run)
                    if lang == "stale":
                        return
                else:
                    r.user_text, lang = await loop.run_in_executor(self.ears_x, self.ears.flush), "hi"
                r.asr_ms = int((time.monotonic() - t) * 1000)
                r.lang = lang if lang in ("hi", "ne", "en") else "hi"
                if r.lang != "en" and clause_language(r.user_text) == "Nepali":  # Whisper calls Nepali "Hindi"
                    r.lang = "ne"
                log.info("heard (%s, %d ms): %s", r.lang, r.asr_ms, r.user_text)
                self._save_heard(r)
                recent = self.last_bot_text if r.started_ms - self.last_bot_end < 1500 else ""
                if not words(r.user_text) or is_echo(r.user_text, recent):
                    r.discarded = True
                r.transcribed.set()
                if r.released:  # release happened while Whisper was still working
                    if await self._drop_if_discarded(r):
                        return
                    await self.send_json(type="user", text=r.user_text, final=True)
                if r.discarded:
                    r.gen_done = True
                    return
            async for tok in self.brain.stream(r.user_text, r.lang):
                if r.first_token_ms is None:
                    r.first_token_ms = self.now()
                for clause in splitter.push(tok):
                    await self._emit(r, clause, loop)
            for clause in splitter.flush():
                await self._emit(r, clause, loop)
            log.info("reply %d brain stats %s (first token %s ms after start)", r.id, self.brain.last_stats,
                     (r.first_token_ms or 0) - r.started_ms)
        except asyncio.CancelledError:
            raise
        except Exception as e:  # brain offline etc.: say so instead of going silent
            log.exception("generation failed")
            await self._emit(r, "माफ़ करना, अभी मेरा दिमाग़ जवाब नहीं दे रहा।", loop)
            await self.send_json(type="error", text=str(e))
        r.gen_done = True

    async def _emit(self, r: Reply, clause: str, loop) -> None:
        audio = await loop.run_in_executor(self.mouth_x, self.mouth.synth, clause)
        pause = 0.32 if clause[-1:] in "।?!." else 0.12 if clause[-1:] in ",;:" else 0.03  # unhurried, mentor-like
        audio = np.concatenate([audio, np.zeros(int(self.mouth.sr * pause), np.float32)])
        if r is not self.reply:
            return
        if r.first_audio_ms is None:
            r.first_audio_ms = self.now()
        r.clauses.append(SpokenClause(clause, r.total, r.total + len(audio)))
        r.total += len(audio)
        if r.released:
            await self._send_reply_chunk(r, clause, audio)
        else:
            r.held.append((clause, audio))  # speculative: nothing reaches the listener until release

    async def _send_reply_chunk(self, r: Reply, clause: str, audio: np.ndarray) -> None:
        if r.first_sent_ms is None:
            r.first_sent_ms = self.now()
            m = dict(
                response_ms=r.first_sent_ms - r.eos_ms,  # user stopped talking → bot audio leaves the server
                reply_started_after_eos_ms=r.started_ms - r.eos_ms,
                asr_ms=r.asr_ms,
                llm_first_token_ms=(r.first_token_ms or r.first_sent_ms) - r.started_ms,
                first_audio_ms=(r.first_audio_ms or r.first_sent_ms) - r.started_ms,
            )
            log.info("latency %s", m)
            await self.send_json(type="metric", **m)
        r.sent += len(audio)
        await self.send_json(type="bot", id=r.id, text=clause)
        await self.send_audio(r.id, audio)

    def close(self) -> None:
        self.closed = True
        self.cancel_reply()
        for x in (self.ears_x, self.turn_x, self.mouth_x, self.final_x):
            x.shutdown(wait=False, cancel_futures=True)
