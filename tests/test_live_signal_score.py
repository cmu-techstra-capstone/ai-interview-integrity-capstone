from interview_integrity.live.signal_score import band, score_answer, session_signal, session_summary, suggest_followups


def _m(complete=True, status="compared", **feats):
    defaults = {
        "long_pauses_per_100_words": (10.0, 10.0),
        "words_per_minute": (150.0, 150.0),
        "filler_rate_per_100_words": (5.0, 5.0),
        "self_corrections_per_100_words": (2.0, 2.0),
    }
    defaults.update(feats)
    return {
        "complete": complete,
        "self_comparison": {
            "status": status, "baseline_answers": 3,
            "features": {k: {"value": v, "self_median": m} for k, (v, m) in defaults.items()},
        },
    }


def test_typical_answer_scores_zero():
    s = score_answer(_m())
    assert s["status"] == "scored" and s["score"] == 0 and s["band"] == "low"


def test_maximally_polished_answer_scores_nine():
    s = score_answer(_m(
        long_pauses_per_100_words=(0.0, 10.0), words_per_minute=(300.0, 150.0),
        filler_rate_per_100_words=(0.0, 5.0), self_corrections_per_100_words=(0.0, 2.0),
    ))
    assert s["score"] == 9 and s["band"] == "high"
    assert s["contributions"][0]["signal"] == "words_per_minute"  # biggest weight first


def test_less_polished_than_usual_never_goes_negative():
    s = score_answer(_m(long_pauses_per_100_words=(30.0, 10.0), words_per_minute=(80.0, 150.0)))
    assert s["score"] == 0


def test_waits_for_baseline_and_for_answer_end():
    assert score_answer(_m(status="insufficient_baseline"))["status"] == "waiting"
    assert score_answer(_m(complete=False))["reason"] == "answer_in_progress"


def test_missing_signal_is_excluded_not_counted_as_zero():
    m = _m(long_pauses_per_100_words=(0.0, 10.0))
    m["self_comparison"]["features"]["words_per_minute"] = {"value": None, "self_median": None}
    s = score_answer(m)
    # Self-corrections are measured but carry no weight, so they never appear.
    assert {c["signal"] for c in s["contributions"]} == {
        "long_pauses_per_100_words", "filler_rate_per_100_words"}
    assert s["score"] == round(9 * 0.35 / 0.55)


def test_bands_match_panel():
    assert [band(i) for i in range(10)] == ["low"] * 4 + ["second_look"] * 2 + ["high"] * 4


def test_session_gauge_uses_latest_scored_answer():
    answers = [
        {"index": 0, "start_seconds": 0, "end_seconds": 5, "measurements": _m(status="insufficient_baseline")},
        {"index": 1, "start_seconds": 10, "end_seconds": 15,
         "measurements": _m(long_pauses_per_100_words=(0.0, 10.0))},
        {"index": 2, "start_seconds": 20, "end_seconds": 25, "measurements": _m()},
        {"index": 3, "start_seconds": 30, "end_seconds": 35, "measurements": _m(complete=False)},
    ]
    s = session_signal(answers)
    assert s["calibrated"] is False and s["status"] == "scored"
    assert s["current"]["answer_index"] == 2 and s["current"]["score"] == 0
    assert [a["status"] for a in s["answers"]] == ["waiting", "scored", "scored", "waiting"]


def test_session_waiting_when_nothing_scored():
    assert session_signal([])["status"] == "waiting"


def test_partial_change_scales_against_full_scale():
    # 15% faster than usual with a 30% full scale is half strength on speed only.
    s = score_answer(_m(words_per_minute=(172.5, 150.0)))
    speed = next(c for c in s["contributions"] if c["signal"] == "words_per_minute")
    assert speed["strength"] == 0.5
    assert s["score"] == round(9 * 0.45 * 0.5)


def test_followup_for_high_score_quotes_the_answer_and_uses_top_signal():
    scored = score_answer(_m(words_per_minute=(220.0, 150.0), long_pauses_per_100_words=(0.0, 10.0)))
    scored["answer_index"] = 4
    f = suggest_followups(scored, "In my previous role an engineer and I disagreed about a launch")
    assert f["answer_index"] == 4 and len(f["questions"]) == 2
    assert f["questions"][0].startswith('You said "In my previous role an engineer and I...')
    assert f["reason"] == "faster speech than usual"
    assert f["source"] == "question_bank"


def test_no_followup_for_low_or_waiting():
    assert suggest_followups(score_answer(_m()), "text") is None
    assert suggest_followups({"status": "waiting"}, "text") is None


def test_session_signal_carries_followup_for_latest_answer():
    answers = [{"index": 0, "start_seconds": 0, "end_seconds": 5, "text": "So the answer is caching",
                "measurements": _m(words_per_minute=(220.0, 150.0), long_pauses_per_100_words=(0.0, 10.0))}]
    s = session_signal(answers)
    assert s["followup"]["answer_index"] == 0 and "caching" in s["followup"]["questions"][0]
    assert session_signal([])["followup"] is None


def test_followup_threshold_is_three():
    assert suggest_followups({"status": "scored", "score": 2, "contributions": []}, "text") is None
    f = suggest_followups({"status": "scored", "score": 3, "answer_index": 1, "contributions": []}, "text here")
    assert f is not None and len(f["questions"]) == 2


def test_every_flagged_answer_carries_its_own_followup_and_summary_counts_them():
    hot = _m(words_per_minute=(220.0, 150.0), long_pauses_per_100_words=(0.0, 10.0))
    answers = [
        {"index": 0, "start_seconds": 0, "end_seconds": 5, "text": "first", "measurements": _m(status="insufficient_baseline")},
        {"index": 1, "start_seconds": 10, "end_seconds": 15, "text": "caching layer answer", "measurements": hot},
        {"index": 2, "start_seconds": 20, "end_seconds": 25, "text": "calm", "measurements": _m()},
    ]
    s = session_signal(answers)
    assert s["answers"][1]["followup"]["answer_index"] == 1
    assert s["answers"][0]["followup"] is None and s["answers"][2]["followup"] is None
    assert session_summary(s) == {"answers": 3, "scored": 2, "flagged": 1, "max_score": s["answers"][1]["score"],
                                  "scores": [None, s["answers"][1]["score"], 0]}
