from interview_integrity.live.answer_features import (
    compare_to_self,
    is_substantive_for_baseline,
    measure_answer,
    measure_answers,
)
from interview_integrity.live.answers import AnswerWindow, segment_answers


def _answer(texts_and_gaps, index=0, complete=True, start=0.0):
    """texts_and_gaps: list of (word, gap_before_word_seconds); each word lasts 0.3 s."""
    words, t = [], start
    for text, gap in texts_and_gaps:
        t += gap
        words.append({"text": text, "start": t, "end": t + 0.3})
        t += 0.3
    return AnswerWindow(
        index=index, start_seconds=words[0]["start"], end_seconds=words[-1]["end"],
        word_count=len(words), text=" ".join(w["text"] for w in words),
        gap_before_seconds=None, complete=complete, words=tuple(words),
    )


def test_measures_rate_pauses_fillers():
    a = _answer([("so", 0), ("um", 0.1), ("i", 0.1), ("would", 1.5), ("use", 0.1),
                 ("a", 0.1), ("uh", 0.1), ("hash", 0.1), ("map", 1.2), ("here", 0.1),
                 ("for", 0.1), ("lookups", 0.1)])
    m = measure_answer(a)
    assert m["word_count"] == 12
    assert m["long_pause_count"] == 2 and m["max_pause_seconds"] == 1.5
    assert m["filler_word_count"] == 2
    assert m["words_per_minute"] > 0
    assert m["baseline_eligible"] is True


def test_greetings_are_not_baseline_eligible():
    greeting = _answer(
        [("hi", 0), ("how", 0.1), ("are", 0.1), ("you", 0.1), ("doing", 0.1),
         ("today", 0.1), ("nice", 0.1), ("to", 0.1), ("meet", 0.1), ("you", 0.1),
         ("again", 0.1), ("friend", 0.1)],
        index=0,
    )
    m = measure_answer(greeting)
    assert m["substantive"] is False
    assert m["baseline_eligible"] is False
    assert m["baseline_excluded_reason"] == "non_substantive"
    assert is_substantive_for_baseline(
        "can you hear me okay", word_count=5, duration_seconds=2.0
    ) is False


def test_baseline_anchor_excludes_earlier_answers():
    early = measure_answer(_answer([("w", 0.1)] * 12, index=0, start=0.0), baseline_started_seconds=40.0)
    late = measure_answer(_answer([("w", 0.1)] * 12, index=1, start=50.0), baseline_started_seconds=40.0)
    assert early["baseline_eligible"] is False
    assert early["baseline_excluded_reason"] == "before_baseline_start"
    assert late["baseline_eligible"] is True


def test_no_comparison_until_three_other_complete_answers():
    ms = [measure_answer(_answer([("w", 0.1)] * 12, index=i)) for i in range(3)]
    out = compare_to_self(ms)
    assert all(o["self_comparison"]["status"] == "insufficient_baseline" for o in out)


def test_leave_one_out_flags_an_unusually_fluent_answer():
    hesitant = [("w", 0.1), ("um", 1.2)] * 6
    fluent = [("w", 0.1)] * 12
    ms = [measure_answer(_answer(hesitant, index=i)) for i in range(4)]
    ms.append(measure_answer(_answer(fluent, index=4)))
    out = compare_to_self(ms)
    odd = out[4]["self_comparison"]
    assert odd["status"] == "compared" and odd["baseline_answers"] == 4
    assert odd["features"]["long_pauses_per_100_words"]["difference"] < 0
    assert odd["features"]["filler_rate_per_100_words"]["difference"] < 0
    # Its own value is not part of its baseline.
    assert odd["features"]["filler_rate_per_100_words"]["self_median"] == ms[0]["filler_rate_per_100_words"]


def test_incomplete_answer_is_compared_but_not_used_as_baseline():
    ms = [measure_answer(_answer([("w", 0.1)] * 12, index=i)) for i in range(3)]
    ms.append(measure_answer(_answer([("w", 0.1)] * 12, index=3, complete=False)))
    out = compare_to_self(ms)
    assert out[3]["self_comparison"]["status"] == "compared"
    assert all(o["self_comparison"]["status"] == "insufficient_baseline" for o in out[:3])


def test_end_to_end_from_words():
    words = []
    for k in range(5):
        base = k * 30.0
        words += [{"text": "word", "start": base + i * 0.4, "end": base + i * 0.4 + 0.3} for i in range(12)]
    out = measure_answers(segment_answers(words, now_seconds=200.0))
    assert len(out) == 5 and all(o["self_comparison"]["status"] == "compared" for o in out)


def test_pause_hidden_inside_a_stretched_word_is_counted():
    # Whisper put a 1.5 s pause inside "to" (1.16-2.82 s) instead of between words.
    words = [("I", 0.0, 0.12), ("would", 0.12, 0.28), ("use", 0.28, 0.46), ("a", 0.46, 0.58),
             ("map", 0.58, 1.16), ("to", 1.16, 2.82), ("store", 2.82, 3.14)]
    ws = tuple({"text": t, "start": s, "end": e} for t, s, e in words)
    a = AnswerWindow(index=0, start_seconds=0.0, end_seconds=3.14, word_count=len(ws),
                     text=" ".join(w["text"] for w in ws), gap_before_seconds=None, complete=True, words=ws)
    m = measure_answer(a)
    assert m["long_pause_count"] == 1 and m["max_pause_seconds"] >= 1.0
