"""Unit tests for speed-ratio detection and for retiming the mux (no ffmpeg needed)."""

from fractions import Fraction

import numpy as np
import pytest

from audiosync.analysis import (
    Anchor,
    DriftResult,
    _fit_line,
    resample_envelope,
    scale_candidates,
    search_scale,
)
from audiosync.mux import MuxInput, OutputStream, build_command
from audiosync.probe import Track


def _envelope(n: int, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.abs(rng.standard_normal(n)) * (rng.random(n) > 0.6)


# --- stretching an envelope -------------------------------------------------


def test_resample_envelope_changes_length_by_the_ratio():
    env = np.arange(100, dtype=np.float32)
    stretched = resample_envelope(env, 2.0)
    assert len(stretched) == 200
    # output position j came from input position j/2
    assert stretched[50] == pytest.approx(25.0, abs=0.01)
    assert stretched[198] == pytest.approx(99.0, abs=0.01)


def test_resample_envelope_at_unity_is_a_no_op():
    env = _envelope(50)
    assert resample_envelope(env, 1.0) is env


# --- finding the ratio ------------------------------------------------------


def test_search_scale_recovers_a_known_speed_difference():
    hop = 0.01
    reference = _envelope(6000)  # 60 s
    # the "other" release runs fast: the same material compressed by 1/1.04
    other = resample_envelope(reference, 1 / 1.04)
    result = search_scale(reference, other, hop, [1.0, 1.02, 1.04, 1.06])
    assert result.scale == pytest.approx(1.04)
    assert result.offset == pytest.approx(0.0, abs=0.02)
    assert result.improvement > 1.5  # far better than assuming a constant delay


def test_search_scale_also_finds_the_delay_that_goes_with_the_ratio():
    hop = 0.01
    reference = _envelope(6000, seed=3)
    other = resample_envelope(reference, 1 / 1.04)
    other = np.concatenate([np.zeros(200), other])  # starts 2 s late in its own timeline
    result = search_scale(reference, other, hop, [1.0, 1.02, 1.04, 1.06])
    assert result.scale == pytest.approx(1.04)
    # t_ref = 1.04 * (t_other) + offset, and the content sits 2 s into `other`
    assert result.offset == pytest.approx(-1.04 * 2.0, abs=0.05)


def test_search_scale_stays_at_unity_when_the_files_run_at_the_same_speed():
    hop = 0.01
    reference = _envelope(4000, seed=11)
    other = np.concatenate([np.zeros(50), reference[:-50]])  # 0.5 s late
    result = search_scale(reference, other, hop, [1.0, 1.01, 1.02, 0.99])
    assert result.scale == 1.0
    assert result.offset == pytest.approx(-0.5, abs=0.02)  # so it must be advanced


def test_scale_candidates_cover_the_range_and_keep_the_priors():
    candidates = scale_candidates([1.0037], span_s=600.0)
    assert 1.0 in candidates
    assert 1.0037 in candidates
    assert float(Fraction(25, 24)) in candidates
    assert min(candidates) < 0.9 and max(candidates) > 1.1
    # spacing fine enough that a wrong candidate smears by at most ~1 s
    gaps = np.diff(sorted(candidates))
    assert gaps.max() * 600.0 < 1.5


# --- fitting the anchors ----------------------------------------------------


def test_fit_line_recovers_slope_and_intercept():
    x = np.array([100.0, 500.0, 1000.0, 2000.0])
    slope, intercept, rms, stderr = _fit_line(x, 0.002 * x - 1.5)
    assert slope == pytest.approx(0.002)
    assert intercept == pytest.approx(-1.5)
    assert rms == pytest.approx(0.0, abs=1e-9)
    assert stderr == pytest.approx(0.0, abs=1e-9)


def _drift(scale: float, stderr: float = 0.0) -> DriftResult:
    return DriftResult(scale=scale, offset=0.0, anchors=[], scale_stderr=stderr)


def test_significance_needs_an_audible_amount_of_drift():
    # 25/24 over two hours is minutes; obviously worth fixing
    assert _drift(25 / 24).is_significant(7200, 0.1)
    # 10 ms over the same two hours is not
    assert not _drift(1 + 10e-3 / 7200).is_significant(7200, 0.1)


def test_significance_needs_the_measurement_to_be_solid():
    scale = 1 + 1.0 / 7200  # a full second of drift over the file
    assert _drift(scale, stderr=1e-6).is_significant(7200, 0.1)
    # same drift, but the anchors disagreed wildly: not evidence of anything
    assert not _drift(scale, stderr=1e-3).is_significant(7200, 0.1)


def test_accepted_anchors_are_the_ones_that_correlated():
    result = DriftResult(
        scale=1.0, offset=0.0,
        anchors=[
            Anchor(other_time=10.0, residual=0.0, peak_ratio=2.0, accepted=True),
            Anchor(other_time=90.0, residual=0.0, peak_ratio=1.0, accepted=False),
        ],
    )
    assert [a.other_time for a in result.accepted_anchors] == [10.0]


# --- handing the ratio to the muxer -----------------------------------------


def _track(letter: str, index: int = 0, language: str = "ger") -> Track:
    return Track(index=index, type=letter, type_index=index, codec="ac3", language=language)


def _inputs() -> list[MuxInput]:
    return [
        MuxInput("ref.mkv", keep_attachments=True, track_ids={("v", 0): 0, ("a", 0): 1}),
        MuxInput("other.mkv", track_ids={("a", 0): 0, ("s", 0): 1}),
    ]


def test_drift_is_passed_to_mkvmerge_as_an_exact_ratio():
    streams = [
        OutputStream(input_index=0, track=_track("v"), delay_ms=0.0),
        OutputStream(input_index=1, track=_track("s"), delay_ms=-1250.0,
                     drift=Fraction(25, 24)),
    ]
    cmd = build_command(_inputs(), streams, "out.mkv")
    assert "--sync" in cmd
    assert "1:-1250,25/24" in cmd


def test_a_measured_ratio_is_passed_as_a_decimal():
    streams = [OutputStream(input_index=1, track=_track("a"), delay_ms=12.4, drift=1.0043)]
    cmd = build_command(_inputs(), streams, "out.mkv")
    assert "0:12,1.0043" in cmd


def test_the_delay_is_always_a_whole_number_of_milliseconds():
    """mkvmerge rejects a fractional displacement: 'Invalid sync option specified'.

    Fitting a line through the anchor measurements yields a real-valued
    intercept, so this is the normal case once a speed ratio is involved.
    """
    for delay, expected in ((-3162.575, "0:-3163"), (12.4, "0:12"), (-0.4, "0:0")):
        streams = [OutputStream(input_index=1, track=_track("a"), delay_ms=delay)]
        cmd = build_command(_inputs(), streams, "out.mkv")
        assert expected in cmd
    # and the same when a stretch factor rides along
    streams = [OutputStream(input_index=1, track=_track("s"), delay_ms=-3162.575,
                            drift=Fraction(1000, 1001))]
    assert "1:-3163,1000/1001" in build_command(_inputs(), streams, "out.mkv")


def test_reference_tracks_are_never_retimed():
    streams = [OutputStream(input_index=0, track=_track("v"))]
    assert "--sync" not in build_command(_inputs(), streams, "out.mkv")


def test_a_delay_without_drift_keeps_the_plain_syntax():
    streams = [OutputStream(input_index=1, track=_track("a"), delay_ms=-1700.0)]
    cmd = build_command(_inputs(), streams, "out.mkv")
    assert "0:-1700" in cmd


def test_rendered_tracks_come_from_their_own_input_and_keep_their_language():
    """A resampled audio track is a separate one-track file, muxed in as input 2."""
    inputs = [*_inputs(), MuxInput("stretched.mka", track_ids={("a", 0): 0})]
    streams = [
        OutputStream(input_index=0, track=_track("v"), delay_ms=0.0),
        OutputStream(input_index=2, track=_track("a", index=3, language="ger"),
                     source_type_index=0, delay_ms=-1250.0, set_metadata=True),
    ]
    cmd = build_command(inputs, streams, "out.mkv")
    assert "stretched.mka" in cmd
    assert "0:-1250" in cmd  # the length is already right; only the delay is left
    assert "0:ger" in cmd
    assert "--track-order" in cmd
    assert cmd[cmd.index("--track-order") + 1] == "0:0,2:0"
