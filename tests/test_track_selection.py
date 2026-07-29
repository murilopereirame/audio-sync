"""Unit tests for correlation-track selection (no ffmpeg needed)."""

import argparse

import pytest

from audiosync.cli import (
    _correlation_selectors,
    choose_correlation_tracks,
    shared_audio_languages,
)
from audiosync.probe import MediaInfo, ProbeError, Track


def _audio(type_index: int, language: str) -> Track:
    return Track(index=type_index + 1, type="a", type_index=type_index,
                 codec="ac3", language=language)


def _info(path: str, languages: list[str]) -> MediaInfo:
    tracks = [Track(index=0, type="v", type_index=0, codec="h264")]
    tracks += [_audio(i, lang) for i, lang in enumerate(languages)]
    return MediaInfo(path=path, duration=100.0, tracks=tracks)


def _infos(a_langs: list[str], b_langs: list[str]) -> dict[str, MediaInfo]:
    return {"a": _info("A.mkv", a_langs), "b": _info("B.mkv", b_langs)}


def _selectors(a: str | None = None, b: str | None = None) -> dict[str, str | None]:
    return {"a": a, "b": b}


def _args(**kwargs) -> argparse.Namespace:
    defaults = {"track_a": None, "track_b": None, "sync_track": None,
                "ref_track": None, "other_track": None}
    return argparse.Namespace(**{**defaults, **kwargs})


# --- automatic language matching -------------------------------------------


def test_shared_language_is_matched_on_both_sides():
    # the dub release also carries the original english audio
    infos = _infos(["eng"], ["ger", "eng"])
    pair = choose_correlation_tracks(infos, "a", _selectors())
    assert pair.matched_language == "eng"
    assert pair.tracks["a"].type_index == 0
    assert pair.tracks["b"].type_index == 1


def test_first_shared_language_follows_reference_order():
    infos = _infos(["fre", "eng"], ["eng", "fre"])
    assert shared_audio_languages(infos["a"], infos["b"]) == ["fre", "eng"]
    assert choose_correlation_tracks(infos, "a", _selectors()).matched_language == "fre"
    # with B as the reference, B's order decides
    assert choose_correlation_tracks(infos, "b", _selectors()).matched_language == "eng"


def test_no_shared_language_falls_back_to_first_audio():
    infos = _infos(["eng"], ["ger"])
    pair = choose_correlation_tracks(infos, "a", _selectors())
    assert pair.matched_language is None
    assert [pair.tracks[k].type_index for k in ("a", "b")] == [0, 0]


def test_unknown_language_tags_are_not_matched():
    infos = _infos(["und", "eng"], ["und", "ger"])
    pair = choose_correlation_tracks(infos, "a", _selectors())
    assert pair.matched_language is None
    assert [pair.tracks[k].type_index for k in ("a", "b")] == [0, 0]


def test_untagged_language_is_not_matched():
    infos = _infos(["", "eng"], ["", "ger"])
    assert choose_correlation_tracks(infos, "a", _selectors()).matched_language is None


# --- explicit selectors -----------------------------------------------------


def test_explicit_selectors_win_over_matching():
    infos = _infos(["eng", "ger"], ["ger", "eng"])
    pair = choose_correlation_tracks(infos, "a", _selectors(a="0", b="0"))
    assert pair.matched_language is None
    assert [pair.tracks[k].language for k in ("a", "b")] == ["eng", "ger"]


def test_one_side_given_matches_the_language_on_the_other():
    infos = _infos(["eng", "ger"], ["ger", "eng"])
    pair = choose_correlation_tracks(infos, "a", _selectors(b="eng"))
    assert pair.matched_language == "eng"
    assert pair.tracks["a"].type_index == 0
    assert pair.tracks["b"].type_index == 1


def test_one_side_given_falls_back_when_language_is_absent():
    infos = _infos(["eng"], ["ger", "jpn"])
    pair = choose_correlation_tracks(infos, "a", _selectors(b="jpn"))
    assert pair.matched_language is None
    assert pair.tracks["a"].language == "eng"  # first audio
    assert pair.tracks["b"].language == "jpn"


def test_missing_language_is_an_error():
    infos = _infos(["eng"], ["ger"])
    with pytest.raises(ProbeError):
        choose_correlation_tracks(infos, "a", _selectors(b="jpn"))


def test_missing_index_is_an_error():
    infos = _infos(["eng"], ["ger"])
    with pytest.raises(ProbeError):
        choose_correlation_tracks(infos, "a", _selectors(a="3"))


# --- option folding ---------------------------------------------------------


def test_sync_track_sets_both_files():
    assert _correlation_selectors(_args(sync_track="eng"), "a") == {"a": "eng", "b": "eng"}


def test_per_file_options_are_file_anchored():
    args = _args(track_a="eng", track_b="ger")
    assert _correlation_selectors(args, "a") == {"a": "eng", "b": "ger"}
    # swapping the reference file must not swap what --track-a means
    assert _correlation_selectors(args, "b") == {"a": "eng", "b": "ger"}


def test_legacy_options_map_to_the_reference_role():
    args = _args(ref_track="eng", other_track="ger")
    assert _correlation_selectors(args, "a") == {"a": "eng", "b": "ger"}
    assert _correlation_selectors(args, "b") == {"a": "ger", "b": "eng"}


def test_conflicting_options_are_rejected():
    with pytest.raises(SystemExit):
        _correlation_selectors(_args(track_a="eng", ref_track="ger"), "a")
    with pytest.raises(SystemExit):
        _correlation_selectors(_args(track_b="ger", sync_track="eng"), "a")
