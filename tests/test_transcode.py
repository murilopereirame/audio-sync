"""Unit tests for the filter chains that change a track's length (no ffmpeg needed)."""

from fractions import Fraction

import pytest

from audiosync.cli import _audio_mode
from audiosync.probe import Track
from audiosync.transcode import (
    TIMESTAMP_ONLY_LIMIT,
    AudioStretch,
    VideoConform,
    audio_filters,
    build_audio_command,
    build_video_command,
)


def _audio_track(sample_rate: int = 48000, language: str = "ger") -> Track:
    return Track(index=1, type="a", type_index=0, codec="ac3",
                 language=language, channels=6, sample_rate=sample_rate)


def _duration_factor(filters: list[str], sample_rate: int) -> float:
    """How much longer the output is, read back out of the filter chain."""
    factor = 1.0
    for item in filters:
        name, _, value = item.partition("=")
        if name == "asetrate":
            factor *= sample_rate / float(value)
        elif name == "atempo":
            factor /= float(value)  # atempo is a speed, not a length
    return factor


# --- resampling (pitch follows the speed) -----------------------------------


def test_resample_uses_an_exact_rate_when_the_ratio_allows_one():
    filters = audio_filters(float(Fraction(25, 24)), "resample", 48000)
    assert "asetrate=46080" in filters  # 48000 * 24/25, exactly
    assert not any(f.startswith("atempo") for f in filters)
    assert _duration_factor(filters, 48000) == pytest.approx(25 / 24, rel=1e-12)


def test_resample_makes_up_the_rounding_error_of_a_ragged_ratio():
    # 25 fps against 23.976: 48000/scale is not a whole number, and asetrate
    # only takes whole numbers, so the remainder has to go somewhere.
    scale = float(Fraction(25 * 1001, 24000))
    filters = audio_filters(scale, "resample", 48000)
    assert any(f.startswith("asetrate") for f in filters)
    assert any(f.startswith("atempo") for f in filters)
    # Rounding alone would leave ~19 ms of drift over a two-hour film; the
    # correction has to bring that back to nothing.
    assert _duration_factor(filters, 48000) == pytest.approx(scale, rel=1e-11)


def test_resample_survives_an_unusual_sample_rate():
    scale = 1.0043
    filters = audio_filters(scale, "resample", 44100)
    assert _duration_factor(filters, 44100) == pytest.approx(scale, rel=1e-11)


# --- time stretching (pitch stays put) --------------------------------------


def test_tempo_asks_for_the_speed_not_the_length():
    filters = audio_filters(float(Fraction(25, 24)), "tempo", 48000)
    assert "atempo=0.96" in filters
    assert not any(f.startswith("asetrate") for f in filters)
    assert _duration_factor(filters, 48000) == pytest.approx(25 / 24, rel=1e-12)


def test_a_unity_ratio_only_normalizes_the_start():
    # first_pts=0 turns a container-level delay into real silence, which is
    # what the offset was measured against, so it is always there.
    assert audio_filters(1.0, "resample", 48000) == ["aresample=async=1000:first_pts=0"]


def test_the_chain_always_starts_by_materializing_container_delay():
    for mode in ("resample", "tempo"):
        assert audio_filters(1.04, mode, 48000)[0] == "aresample=async=1000:first_pts=0"


# --- the commands themselves ------------------------------------------------


def test_audio_command_keeps_the_track_identity_and_picks_a_real_encoder():
    stretch = AudioStretch(source="B.mkv", track=_audio_track(), scale=25 / 24,
                           mode="resample", codec="opus", bitrate="256k")
    cmd = build_audio_command(stretch, "/tmp/out.mka")
    assert cmd[cmd.index("-map") + 1] == "0:a:0"
    # ffmpeg's built-in `opus` encoder is experimental; libopus is the real one
    assert cmd[cmd.index("-c:a") + 1] == "libopus"
    assert cmd[cmd.index("-b:a") + 1] == "256k"
    assert "language=ger" in cmd
    assert cmd[-1] == "/tmp/out.mka"


def test_audio_command_leaves_an_unaliased_codec_alone():
    stretch = AudioStretch(source="B.mkv", track=_audio_track(), scale=1.04,
                           mode="tempo", codec="flac")
    cmd = build_audio_command(stretch, "/tmp/out.mka")
    assert cmd[cmd.index("-c:a") + 1] == "flac"
    assert "-b:a" not in cmd


def test_video_command_bakes_in_the_speed_ratio_only_when_there_is_one():
    track = Track(index=0, type="v", type_index=0, codec="h264")
    shifted = VideoConform(source="B.mkv", track=track, fps=Fraction(24000, 1001),
                           scale=25 / 24, preset="fast")
    cmd = build_video_command(shifted, "/tmp/v.mkv")
    assert cmd[cmd.index("-vf") + 1].startswith("setpts=PTS*1.04166")
    assert cmd[cmd.index("-r") + 1] == "24000/1001"
    assert cmd[cmd.index("-preset") + 1] == "fast"

    reference = VideoConform(source="A.mkv", track=track, fps=Fraction(25))
    assert "-vf" not in build_video_command(reference, "/tmp/v.mkv")


# --- choosing the mode ------------------------------------------------------


def test_auto_resamples_a_real_speed_difference():
    assert _audio_mode("auto", 25 / 24) == "resample"


def test_auto_leaves_a_negligible_ratio_to_the_muxer():
    # under a fifth of a second per hour: not worth re-encoding for
    assert _audio_mode("auto", 1.0 + TIMESTAMP_ONLY_LIMIT / 2) == "timestamps"


def test_an_explicit_mode_is_obeyed():
    assert _audio_mode("tempo", 25 / 24) == "tempo"
    assert _audio_mode("timestamps", 25 / 24) == "timestamps"
