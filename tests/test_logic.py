import random

from engine.floor import Act, Floor, Obs, Params, State
from engine.history import SpokenClause, spoken_text
from engine.text import (ClauseSplitter, clause_language, clean_for_speech, combine_turn, is_ack_only, is_echo,
                         text_turn_hint)


# ---------------- text -------------------------------------------------------------------------
def test_clean_removes_vocative_beta():
    assert clean_for_speech("अरे बेटा, आराम करो।") == "अरे आराम करो।"
    assert clean_for_speech("नमस्ते बेटा!") == "नमस्ते"


def test_clean_removes_emoji_markdown_and_list_markers():
    assert clean_for_speech("**नमस्ते** दोस्त! 😅\n1. पानी पियो") == "नमस्ते दोस्त! पानी पियो"


def test_ack_only():
    assert is_ack_only("हाँ")
    assert is_ack_only("हम्म, अच्छा")
    assert is_ack_only("ok ok")
    assert not is_ack_only("हाँ लेकिन रुको")
    assert not is_ack_only("")


def test_clause_language():
    assert clause_language("Take a deep breath, you have done enough today.") == "en"
    assert clause_language("हजुर, चिन्ता नगर्नुहोस्। बिस्तारै सोचौं।") == "Nepali"
    assert clause_language("म त धेरै खुसी छु।") == "Nepali"
    assert clause_language("अरे, लंबा दिन था लगता है, थोड़ा आराम करो।") == "hi"
    assert clause_language("कल की मीटिंग के लिए तीन पॉइंट्स लिख लो।") == "hi"


def test_echo_detects_own_words():
    bot = "आज मेरी मीटिंग तीन बजे है फिर मैं ऑफिस से निकलूँगा"
    assert is_echo("मीटिंग तीन बजे", bot)
    assert not is_echo("रुको एक सवाल है", bot)
    assert not is_echo("", bot)


def test_turn_hint_continuation_and_final():
    assert text_turn_hint("मैं सोच रहा था कि") == 0.05
    assert text_turn_hint("पूरी कहानी सुनाओ") == 0.9
    assert text_turn_hint("आज मौसम अच्छा है") == 0.9
    assert text_turn_hint("चलें क्या?") == 0.95
    assert text_turn_hint("दिल्ली") is None


def test_combine_turn():
    assert combine_turn(0.9, "मैं सोच रहा था कि") == 0.3  # continuation word caps acoustic confidence
    assert combine_turn(0.2, "पूरी कहानी सुनाओ") == 0.55  # final word lifts a timid acoustic score
    assert combine_turn(0.0, "थोड़ा विस्तार से बताओ") == 0.55
    assert text_turn_hint("थोड़ा विस्तार से") is None  # postpositions can end a Hindi sentence
    assert combine_turn(0.7, "दिल्ली") == 0.7


def _feed(splitter, text):
    out = []
    for tok in text.split(" "):
        out += splitter.push(tok + " ")
    return out + splitter.flush()


def test_splitter_cuts_first_clause_early_and_at_punctuation():
    sp = ClauseSplitter(first_max_words=7)  # explicit: the default is 5
    out = _feed(sp, "अरे यार थोड़ा आराम कर लो और पानी पी लो। फिर बात करते हैं, ठीक है?")
    assert out[0] == "अरे यार थोड़ा आराम कर लो और"
    assert out[1] == "पानी पी लो।"
    assert out[-1] == "ठीक है?"


def test_splitter_never_emits_single_word_clause_from_comma():
    sp = ClauseSplitter()
    assert _feed(sp, "हाँ, बिल्कुल सही कहा आपने।") == ["हाँ, बिल्कुल सही कहा आपने।"]


def test_splitter_drops_emoji_only_tail():
    sp = ClauseSplitter()
    assert _feed(sp, "बहुत बढ़िया है यार। 😅") == ["बहुत बढ़िया है यार।"]


# ---------------- history ----------------------------------------------------------------------
CL = [SpokenClause("एक दो तीन चार", 0, 1000), SpokenClause("पाँच छह", 1000, 2000)]


def test_history_full_reply():
    assert spoken_text(CL, 2000) == ("एक दो तीन चार पाँच छह", False)


def test_history_cut_mid_clause():
    assert spoken_text(CL, 500) == ("एक दो—", True)


def test_history_cut_at_clause_boundary():
    assert spoken_text(CL, 1000) == ("एक दो तीन चार—", True)


def test_history_cut_before_anything_played():
    assert spoken_text(CL, 0) == ("—", True)


# ---------------- floor ------------------------------------------------------------------------
def run(floor, frames, t=0):
    """frames: list of (ms_duration, Obs-kwargs). Steps every 80 ms; returns list of (t, acts)."""
    log = []
    for dur, kw in frames:
        end = t + dur
        while t < end:
            acts = floor.step(Obs(now=t, **kw))
            if acts:
                log.append((t, acts))
            t += 80
    return log


def acts_of(log):
    return [a for _, acts in log for a in acts]


def first_t(log, act):
    return next(t for t, acts in log if act in acts)


def test_reply_starts_speculatively_on_first_pause():
    f = Floor()
    log = run(f, [(1200, dict(speech=True, partial="नमस्ते")), (160, dict(speech=False, partial="नमस्ते"))])
    assert Act.START_REPLY in acts_of(log) and Act.RELEASE not in acts_of(log)
    assert f.state == State.PRE_REPLY


def test_confident_turn_end_releases_fast():
    f = Floor()
    log = run(f, [(1200, dict(speech=True, partial="कैसे हो")), (800, dict(speech=False, partial="कैसे हो", turn_prob=0.95))])
    assert first_t(log, Act.RELEASE) - 1200 <= 280  # ~200 ms of silence (+ one tick)
    assert f.state == State.BOT_SPEAKING


def test_one_word_turn_gets_slower_release():
    f = Floor()
    log = run(f, [(800, dict(speech=True, partial="नमस्ते")), (800, dict(speech=False, partial="नमस्ते", turn_prob=0.95))])
    assert first_t(log, Act.RELEASE) - 800 >= 450


def test_unsure_turn_end_waits_longer():
    f = Floor()
    log = run(f, [(1200, dict(speech=True, partial="नमस्ते")), (800, dict(speech=False, partial="नमस्ते", turn_prob=0.6))])
    assert 450 <= first_t(log, Act.RELEASE) - 1200 <= 530


def test_thinking_pause_cancels_speculative_reply():
    f = Floor()
    log = run(
        f,
        [
            (1000, dict(speech=True, partial="मैं सोच रहा था कि")),
            (400, dict(speech=False, partial="मैं सोच रहा था कि", turn_prob=0.3)),
            (800, dict(speech=True, partial="मैं सोच रहा था कि कल चलें")),
        ],
    )
    a = acts_of(log)
    assert Act.START_REPLY in a and Act.CANCEL_REPLY in a and Act.RELEASE not in a
    assert f.state == State.USER_SPEAKING


def test_low_prob_waits_for_hard_cap():
    f = Floor()
    log = run(f, [(800, dict(speech=True, partial="तो मतलब")), (1700, dict(speech=False, partial="तो मतलब", turn_prob=0.1))])
    assert first_t(log, Act.RELEASE) - 800 >= 1200


def test_noise_without_words_never_replies():
    f = Floor()
    log = run(f, [(400, dict(speech=True, partial="")), (3000, dict(speech=False, partial="", turn_prob=0.9))])
    assert Act.START_REPLY not in acts_of(log)
    assert f.state == State.LISTENING


def test_backchannel_during_long_user_turn():
    f = Floor(rng=random.Random(0), p=Params(bc_chance=1.0))
    log = run(f, [(5000, dict(speech=True, partial="बहुत लंबी बात")), (400, dict(speech=False, partial="बहुत लंबी बात", turn_prob=0.1))])
    assert Act.BACKCHANNEL in acts_of(log)
    assert Act.RELEASE not in acts_of(log)


def test_no_backchannel_in_short_turn():
    f = Floor(rng=random.Random(0), p=Params(bc_chance=1.0))
    log = run(f, [(1500, dict(speech=True, partial="छोटी बात")), (400, dict(speech=False, partial="छोटी बात", turn_prob=0.1))])
    assert Act.BACKCHANNEL not in acts_of(log)


def test_no_backchannel_when_turn_is_finished():
    f = Floor(rng=random.Random(0), p=Params(bc_chance=1.0))
    log = run(f, [(5000, dict(speech=True, partial="बात पूरी हुई")), (400, dict(speech=False, partial="बात पूरी हुई", turn_prob=0.9))])
    assert Act.BACKCHANNEL not in acts_of(log)


def _bot_speaking():
    f = Floor()
    f.state = State.BOT_SPEAKING
    return f


def test_ack_while_bot_talks_does_not_interrupt():
    f = _bot_speaking()
    bot = "आज मौसम अच्छा है बाहर चलते हैं"
    log = run(f, [(320, dict(speech=True, partial="हाँ", bot_text=bot, reply_ready=True)), (400, dict(speech=False, partial="हाँ", bot_text=bot, reply_ready=True))])
    a = acts_of(log)
    assert Act.DUCK in a and Act.UNDUCK in a and Act.YIELD not in a
    assert f.state == State.BOT_SPEAKING


def test_real_interruption_yields():
    f = _bot_speaking()
    log = run(f, [(160, dict(speech=True, partial="", reply_ready=True)), (160, dict(speech=True, partial="रुको मेरी बात सुनो", reply_ready=True))])
    assert Act.YIELD in acts_of(log)
    assert f.state == State.USER_SPEAKING


def test_long_overlap_without_text_yields():
    f = _bot_speaking()
    log = run(f, [(800, dict(speech=True, partial="", reply_ready=True))])
    assert Act.YIELD in acts_of(log)


def test_echo_of_own_voice_does_not_yield():
    f = _bot_speaking()
    bot = "आज मेरी मीटिंग तीन बजे है फिर मैं ऑफिस से निकलूँगा"
    log = run(f, [(240, dict(speech=True, partial="मीटिंग तीन बजे", bot_text=bot, reply_ready=True)), (400, dict(speech=False, partial="मीटिंग तीन बजे", bot_text=bot, reply_ready=True))])
    assert Act.YIELD not in acts_of(log)


def test_filler_when_reply_is_slow():
    f = _bot_speaking()
    log = run(f, [(800, dict(speech=False, reply_ready=False))])
    assert acts_of(log).count(Act.FILLER) == 1


def test_reply_done_returns_to_listening():
    f = _bot_speaking()
    run(f, [(80, dict(speech=False, reply_ready=True, reply_done=True))])
    assert f.state == State.LISTENING
