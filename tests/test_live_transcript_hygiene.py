"""Regressions found in the first real Meet call (2026-12-03)."""

from interview_integrity.live import processor
from interview_integrity.live.processor import _dedupe_token_suffix, _drop_already_transcribed
from interview_integrity.transcription.registry import FASTER_WHISPER_BASELINE_NAME


def test_overlap_dedupe_ignores_punctuation_and_case():
    # Window 1 ended on "it's..."; window 2 re-transcribed the same audio as "it's nice".
    assert _dedupe_token_suffix(["Hey,", "it's..."], ["hey", "It's", "nice", "to"]) == ["nice", "to"]


def test_real_repetition_is_still_kept():
    assert _dedupe_token_suffix(["yes"], ["no", "yes"]) == ["no", "yes"]


def test_reproduces_duplicate_partial_segment_from_real_call():
    words = [
        {"text": "Hey,", "start": 2.86, "end": 3.2},
        {"text": "it's", "start": 3.3, "end": 3.9},
        {"text": "nice", "start": 4.1, "end": 4.5},
        {"text": "to", "start": 4.6, "end": 4.8},
    ]
    kept = _drop_already_transcribed(words, through_seconds=4.06, existing_tokens=["Hey,", "it's..."])
    assert [w["text"] for w in kept] == ["nice", "to"]


def test_live_baseline_transcriber_enables_silence_filter(monkeypatch):
    seen = {}
    monkeypatch.setattr(processor, "create_transcriber", lambda name, **kw: seen.update(name=name, **kw) or object())
    processor.default_transcriber_factory(None)
    assert seen["name"] == FASTER_WHISPER_BASELINE_NAME and seen["vad_filter"] is True


def test_other_transcribers_are_untouched(monkeypatch):
    seen = {}
    monkeypatch.setattr(processor, "create_transcriber", lambda name, **kw: seen.update(name=name, **kw) or object())
    processor.default_transcriber_factory("whisperx")
    assert seen == {"name": "whisperx"}


def test_reworded_overlap_is_dropped_by_time():
    # Real call: window 2 re-heard "to fix him" as "to fix a minor bug"; text matching kept both.
    words = [
        {"text": "to", "start": 121.0, "end": 121.2},
        {"text": "fix", "start": 121.2, "end": 121.5},
        {"text": "a", "start": 121.5, "end": 121.6},
        {"text": "minor", "start": 121.6, "end": 122.0},
        {"text": "bug.", "start": 122.9, "end": 123.3},
        {"text": "I", "start": 123.4, "end": 123.5},
    ]
    kept = _drop_already_transcribed(
        words, through_seconds=122.8, existing_tokens="delay a launch to fix him.".split()
    )
    assert [w["text"] for w in kept] == ["bug.", "I"]


def test_live_transcriber_cuts_at_short_silences(monkeypatch):
    seen = {}
    monkeypatch.setattr(processor, "create_transcriber", lambda name, **kw: seen.update(kw) or object())
    processor.default_transcriber_factory(None)
    assert seen["vad_parameters"] == {"min_silence_duration_ms": 500}
