"""Drift model: fitting, ratio snapping and the mkvmerge correction it produces."""

import numpy as np
import pytest

from audiosync.drift import (
    DriftModel,
    OffsetSample,
    Ratio,
    fit_drift,
    probe_times,
    snap_to_known_ratio,
    summarize,
    stretch_envelope,
)
from audiosync.mux import Shift


def _samples(offset0, rate, times, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    return [
        OffsetSample(
            time=t,
            offset=offset0 + rate * t + (rng.normal(0, noise) if noise else 0.0),
            peak_ratio=3.0, score=0.5, radius=2.0,
        )
        for t in times
    ]


class TestModel:
    def test_constant_model_is_a_plain_delay(self):
        model = DriftModel.constant(-1.7)
        assert model.factor.is_unity
        assert model.displacement == pytest.approx(-1.7)
        assert model.offset_at(9999.0) == pytest.approx(-1.7)

    def test_factor_and_displacement_reproduce_the_offsets(self):
        # mkvmerge computes t_out = t_src * factor + displacement; the content
        # at reference time t must come out exactly at t.
        model = DriftModel(offset0=-1.5, rate=0.001)
        for t in (0.0, 600.0, 7200.0):
            t_src = model.source_time(t)
            assert t_src * model.factor.value + model.displacement == pytest.approx(t)
            assert t - t_src == pytest.approx(model.offset_at(t))

    def test_from_ratio_round_trip(self):
        model = DriftModel.from_ratio(Ratio(25, 24), offset0=2.0)
        assert model.rate == pytest.approx(1 - 24 / 25)
        assert model.offset_at(0.0) == pytest.approx(2.0)
        # 25/24 means the shifted file runs 4.17 % fast: an hour in, it is
        # 2.5 minutes ahead.
        assert model.offset_at(3600.0) == pytest.approx(2.0 + 3600 / 25, abs=1e-6)


class TestFit:
    def test_recovers_a_known_slope(self):
        model = fit_drift(_samples(-1.5, 0.001, np.arange(0, 3600, 400)))
        assert model is not None
        assert model.rate == pytest.approx(0.001, rel=1e-6)
        assert model.offset0 == pytest.approx(-1.5, abs=1e-6)

    def test_survives_noise_and_rejects_an_outlier(self):
        samples = _samples(0.4, -0.0005, np.arange(0, 3600, 300), noise=0.01, seed=3)
        samples[4].offset += 9.0  # one probe locked onto the wrong peak
        model = fit_drift(samples)
        assert model is not None
        assert model.rate == pytest.approx(-0.0005, abs=2e-5)
        assert not samples[4].used
        assert sum(s.used for s in samples) == len(samples) - 1

    def test_needs_a_long_enough_baseline(self):
        # everything crowded into 20 s says nothing about the whole runtime
        assert fit_drift(_samples(0.0, 0.001, [10.0, 20.0, 30.0])) is None
        assert fit_drift(_samples(0.0, 0.001, [10.0, 900.0])) is None


class TestSnapping:
    def test_snaps_a_pal_speed_up_to_an_exact_ratio(self):
        rate = 1 - 24 / 25
        model = fit_drift(_samples(1.0, rate * 1.0002, np.arange(0, 6000, 600), noise=0.02))
        snapped = snap_to_known_ratio(model, span_s=6000)
        assert snapped.ratio is not None
        assert (snapped.factor.num, snapped.factor.den) == (25.0, 24.0)
        assert snapped.factor.format() == "25/24"

    def test_leaves_an_unrelated_rate_alone(self):
        model = fit_drift(_samples(0.0, 3e-4, np.arange(0, 6000, 600), noise=0.005))
        snapped = snap_to_known_ratio(model, span_s=6000)
        assert snapped.ratio is None
        assert snapped.rate == pytest.approx(3e-4, abs=1e-5)

    def test_does_not_snap_when_the_measurements_disagree(self):
        # a real 0.1 % drift plus a bend the line cannot follow
        samples = _samples(0.0, 1e-3, np.arange(0, 6000, 600))
        for s in samples[6:]:
            s.offset += 4.0
        model = fit_drift(samples)
        snapped = snap_to_known_ratio(model, span_s=6000)
        assert snapped.ratio is None


class TestDriftVersusEdit:
    """A sloping offset is a speed difference; a stepping one is an edit."""

    def _analyze(self, samples, over_s=6000.0):
        model = fit_drift(samples)
        assert model is not None
        return summarize(model, span=(samples[0].time, samples[-1].time), over_s=over_s)

    def test_a_real_drift_is_corrected(self):
        analysis = self._analyze(
            _samples(-1.0, 1e-3, np.arange(0, 6000, 600), noise=0.01, seed=1)
        )
        assert analysis.drift_dominates
        assert analysis.significant
        assert analysis.linear
        assert analysis.drift_total == pytest.approx(6.0, abs=0.2)

    def test_a_step_is_not_turned_into_a_stretch(self):
        # in sync for the first half, 4 s out for the second: an inserted scene
        samples = _samples(-1.5, 0.0, np.arange(0, 6000, 600), noise=0.005, seed=2)
        for s in samples[5:]:
            s.offset -= 4.0
        analysis = self._analyze(samples)
        assert not analysis.drift_dominates
        assert not analysis.significant  # so a plain delay is applied instead
        assert not analysis.linear  # and the user is told why
        assert analysis.constant_offset == pytest.approx(-1.5, abs=0.1)

    def test_a_steady_file_is_left_alone(self):
        analysis = self._analyze(
            _samples(0.25, 0.0, np.arange(0, 6000, 600), noise=0.004, seed=4)
        )
        assert analysis.drift_dominates  # nothing for a slope to explain
        assert not analysis.significant
        assert analysis.constant_offset == pytest.approx(0.25, abs=0.01)

    def test_drift_wins_even_when_an_edit_rides_along(self):
        samples = _samples(0.0, 1e-3, np.arange(0, 6000, 600), noise=0.01, seed=5)
        for s in samples[7:]:
            s.offset += 1.0
        analysis = self._analyze(samples)
        assert analysis.drift_dominates
        assert analysis.significant


class TestSyncArguments:
    def test_plain_delay_is_whole_milliseconds(self):
        # mkvmerge rejects a fractional delay outright
        assert Shift(delay=-1.70049).sync_value() == "-1700"
        assert Shift(delay=0.0).sync_value() == "0"

    def test_drift_correction_carries_the_factor(self):
        model = DriftModel.from_ratio(Ratio(25, 24), offset0=-2.0)
        shift = Shift(delay=model.displacement, factor=model.factor)
        assert shift.sync_value() == "-2083,25/24"

    def test_free_ratios_are_formatted_as_a_fraction(self):
        assert Ratio.from_value(1.000923).format() == "1.000923/1"
        assert Ratio(1.0, 1.0).is_unity


class TestProbePlacement:
    def test_probes_span_the_overlap(self):
        starts = probe_times((10.0, 3610.0), probes=9, window_s=30.0)
        assert len(starts) == 9
        assert starts[0] == pytest.approx(10.0)
        assert starts[-1] + 30.0 == pytest.approx(3610.0)

    def test_short_files_get_no_probes(self):
        assert probe_times((0.0, 40.0), probes=9, window_s=30.0) == []


class TestStretchEnvelope:
    def test_time_scales_the_envelope(self):
        env = np.arange(100, dtype=np.float32)
        out = stretch_envelope(env, 2.0)
        assert len(out) == 199
        # sample j of the output is sample j/2 of the input
        assert out[50] == pytest.approx(25.0)
        assert stretch_envelope(env, 1.0) is env
