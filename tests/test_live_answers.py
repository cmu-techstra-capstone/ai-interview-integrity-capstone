from interview_integrity.live.answers import segment_answers


def _words(spec):
    """spec: list of (start, n_words); each word lasts 0.3 s with 0.1 s spacing."""
    out = []
    for start, n in spec:
        for i in range(n):
            s = start + i * 0.4
            out.append({"text": f"w{start}_{i}", "start": s, "end": s + 0.3})
    return out


def test_splits_on_long_silence():
    ws = _words([(0.0, 10), (20.0, 8)])
    a = segment_answers(ws, now_seconds=40.0)
    assert [x.word_count for x in a] == [10, 8]
    assert a[0].gap_before_seconds is None
    assert a[1].gap_before_seconds > 15
    assert all(x.complete for x in a)


def test_short_pause_stays_one_answer():
    ws = _words([(0.0, 6)]) + _words([(4.0, 6)])  # ~1.3 s gap, below 2.5 s
    a = segment_answers(ws, now_seconds=30.0)
    assert len(a) == 1 and a[0].word_count == 12


def test_last_answer_incomplete_while_candidate_may_still_speak():
    ws = _words([(0.0, 10)])
    end = ws[-1]["end"]
    assert segment_answers(ws, now_seconds=end + 1.0)[0].complete is False
    assert segment_answers(ws, now_seconds=end + 3.0)[0].complete is True
    assert segment_answers(ws)[0].complete is False  # no clock -> never claim complete


def test_backchannel_is_not_an_answer_and_does_not_set_gap():
    ws = _words([(0.0, 10)]) + _words([(10.0, 2)]) + _words([(20.0, 10)])
    a = segment_answers(ws, now_seconds=60.0)
    assert [x.word_count for x in a] == [10, 10]
    assert a[1].gap_before_seconds > 9  # measured from the first real answer, not the "okay"


def test_skips_untimed_words_and_handles_empty():
    assert segment_answers([]) == []
    assert segment_answers([{"text": "x", "start": None, "end": None}]) == []
