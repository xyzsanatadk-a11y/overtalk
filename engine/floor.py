"""Floor controller: decides every 80 ms tick who holds the floor. Pure logic, no I/O."""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from enum import Enum

from .text import is_ack_only, is_echo, words


class State(str, Enum):
    LISTENING = "listening"
    USER_SPEAKING = "user_speaking"
    PRE_REPLY = "pre_reply"
    BOT_SPEAKING = "bot_speaking"
    OVERLAP = "overlap"


class Act(str, Enum):
    REQUEST_TURN_PROB = "request_turn_prob"
    START_REPLY = "start_reply"
    CANCEL_REPLY = "cancel_reply"
    RELEASE = "release"
    BACKCHANNEL = "backchannel"
    FILLER = "filler"
    DUCK = "duck"
    UNDUCK = "unduck"
    YIELD = "yield"
    RESET_ASR = "reset_asr"


@dataclass
class Params:
    start_ms: int = 80  # silence before the brain starts a speculative reply
    turn_check_ms: int = 80  # silence before Smart Turn is asked
    start_prob: float = 0.5
    sure_prob: float = 0.8
    release_sure_ms: int = 200
    release_unsure_ms: int = 450
    hard_cap_ms: int = 1200
    bc_min_turn_ms: int = 4000
    bc_window: tuple[int, int] = (250, 600)
    bc_gap_ms: int = 6000
    bc_chance: float = 0.6
    filler_ms: int = 250  # a soft "हम्म…" if the answer isn't ready yet (natural for a calm mentor)
    overlap_yield_ms: int = 450
    noise_reset_ms: int = 2500


@dataclass
class Obs:
    now: int  # ms
    speech: bool  # VAD says the user is speaking
    partial: str = ""  # ASR text since last reset
    turn_prob: float | None = None  # Smart Turn result for the current silence
    reply_ready: bool = False  # first reply audio synthesized
    reply_done: bool = False  # reply fully generated and fully played
    bot_text: str = ""  # text of the bot's current reply (for echo rejection)


@dataclass
class Floor:
    p: Params = field(default_factory=Params)
    rng: random.Random = field(default_factory=random.Random)
    state: State = State.LISTENING
    turn_start: int = 0
    silence_start: int | None = None
    prob_requested: bool = False
    bc_done_this_silence: bool = False
    last_bc: int = -10**9
    release_at: int = 0
    filler_done: bool = False
    overlap_start: int = 0
    overlap_speech_end: int | None = None

    # ---- helpers -------------------------------------------------------------------------
    def _track_silence(self, o: Obs) -> int:
        if o.speech:
            self.silence_start = None
            return 0
        if self.silence_start is None:
            self.silence_start = o.now
            self.prob_requested = False
            self.bc_done_this_silence = False
        return o.now - self.silence_start

    def _go(self, s: State) -> None:
        self.state = s

    def typed_turn(self, now: int) -> None:
        """A typed message is a finished turn: Guruji answers at once."""
        self._go(State.BOT_SPEAKING)
        self.release_at, self.filler_done, self.silence_start = now, False, None

    # ---- main step ---------------------------------------------------------------------------
    def step(self, o: Obs) -> list[Act]:
        return getattr(self, "_" + self.state.value)(o)

    def _listening(self, o: Obs) -> list[Act]:
        if o.speech:
            self._go(State.USER_SPEAKING)
            self.turn_start = o.now
            self.silence_start = None
        return []

    def _request_prob(self, silence: int) -> list[Act]:
        if silence >= self.p.turn_check_ms and not self.prob_requested:
            self.prob_requested = True
            return [Act.REQUEST_TURN_PROB]
        return []

    def _user_speaking(self, o: Obs) -> list[Act]:
        silence = self._track_silence(o)
        if silence == 0:
            return []
        acts = self._request_prob(silence)
        if o.bot_text and is_echo(o.partial, o.bot_text):  # the tail of our own voice, not the user
            self._go(State.LISTENING)
            return [Act.RESET_ASR]
        if not words(o.partial):
            if silence >= self.p.noise_reset_ms:
                self._go(State.LISTENING)
                acts.append(Act.RESET_ASR)
            return acts
        if silence >= self.p.start_ms:  # speculate early: the brain starts while we decide whether to speak
            self._go(State.PRE_REPLY)
            return acts + [Act.START_REPLY] + self._pre_reply_decide(o, silence)
        return acts

    def _backchannel(self, o: Obs, silence: int) -> list[Act]:
        prob = o.turn_prob if self.prob_requested else None  # never trust a score from an older pause
        lo, hi = self.p.bc_window
        talked = (self.silence_start or o.now) - self.turn_start
        if (
            prob is not None
            and prob < self.p.start_prob
            and lo <= silence <= hi
            and talked >= self.p.bc_min_turn_ms
            and o.now - self.last_bc >= self.p.bc_gap_ms
            and not self.bc_done_this_silence
        ):
            self.bc_done_this_silence = True
            if self.rng.random() < self.p.bc_chance:
                self.last_bc = o.now
                return [Act.BACKCHANNEL]
        return []

    def _pre_reply(self, o: Obs) -> list[Act]:
        silence = self._track_silence(o)
        if silence == 0:  # user carried on: throw the speculative reply away
            self._go(State.USER_SPEAKING)
            return [Act.CANCEL_REPLY]
        return self._request_prob(silence) + self._pre_reply_decide(o, silence)

    def _pre_reply_decide(self, o: Obs, silence: int) -> list[Act]:
        prob = o.turn_prob if self.prob_requested else None
        if prob is None:
            need = self.p.hard_cap_ms
        elif prob >= self.p.sure_prob:
            need = self.p.release_sure_ms
        elif prob >= self.p.start_prob:
            need = self.p.release_unsure_ms
        else:
            need = self.p.hard_cap_ms
        if len(words(o.partial)) <= 1:  # "नमस्ते," is often a lead-in: give one-word turns the slower release
            need = max(need, self.p.release_unsure_ms)
        if silence >= need:
            self._go(State.BOT_SPEAKING)
            self.release_at, self.filler_done = o.now, False
            return [Act.RELEASE]
        return self._backchannel(o, silence)

    def _bot_speaking(self, o: Obs) -> list[Act]:
        if o.reply_done:
            self._go(State.LISTENING)
            return [Act.RESET_ASR]
        if o.speech:
            self._go(State.OVERLAP)
            self.overlap_start, self.overlap_speech_end = o.now, None
            return [Act.DUCK, Act.RESET_ASR]
        if not o.reply_ready and not self.filler_done and o.now - self.release_at >= self.p.filler_ms:
            self.filler_done = True
            return [Act.FILLER]
        return []

    def _overlap(self, o: Obs) -> list[Act]:
        heard = o.partial
        echo = is_echo(heard, o.bot_text)
        content = bool(words(heard)) and not is_ack_only(heard) and not echo
        if content:
            return self._yield(o)
        if o.speech:
            self.overlap_speech_end = None
            if o.now - self.overlap_start >= self.p.overlap_yield_ms and not echo:
                return self._yield(o)
            return []
        if self.overlap_speech_end is None:
            self.overlap_speech_end = o.now
        # short burst that was only "हाँ/ok/हम्म" (or our own echo): carry on talking
        if o.now - self.overlap_speech_end >= 240:
            self._go(State.BOT_SPEAKING)
            return [Act.UNDUCK, Act.RESET_ASR]
        return []

    def _yield(self, o: Obs) -> list[Act]:
        self._go(State.USER_SPEAKING)
        self.turn_start = self.overlap_start
        self.silence_start = None if o.speech else o.now
        self.prob_requested = False
        return [Act.YIELD]
