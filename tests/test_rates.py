"""Unit tests for frame-rate arithmetic (no ffmpeg needed)."""

from fractions import Fraction

import pytest

from audiosync.rates import (
    describe_drift,
    drift_per_hour,
    format_rate,
    format_ratio,
    is_plausible,
    parse_rate,
    snap_to_standard,
    speed_ratio,
    standard_ratios,
)


def test_pal_speedup_is_a_standard_ratio():
    assert Fraction(25, 24) in standard_ratios()
    assert Fraction(25 * 1001, 24000) in standard_ratios()  # 25 fps vs 23.976


def test_standard_ratios_exclude_frame_count_conversions():
    # 3:2 pulldown turns 24 into 30 fps without touching the running time, so
    # 30/24 must never be offered as a speed ratio.
    assert Fraction(30, 24) not in standard_ratios()
    assert all(is_plausible(float(r)) for r in standard_ratios())


def test_snap_recovers_the_exact_conversion():
    assert snap_to_standard(1.0416673) == Fraction(25, 24)
    assert snap_to_standard(1.0427085) == Fraction(25025, 24000)
    assert snap_to_standard(1.0009998) == Fraction(1001, 1000)


def test_snap_keeps_its_distance():
    # 25/24 and 25/23.976 are only 1e-3 apart; a measurement between them is
    # not evidence for either.
    assert snap_to_standard(1.0422) is None
    assert snap_to_standard(1.0416673, tolerance=1e-9) is None


def test_snap_to_unity_when_there_is_no_speed_change():
    assert snap_to_standard(1.00001) == 1


def test_speed_ratio_maps_other_time_onto_reference_time():
    # a 25 fps release of a 24 fps film is short: its timestamps grow by 25/24
    assert speed_ratio(Fraction(24), Fraction(25)) == Fraction(25, 24)
    assert speed_ratio(Fraction(25), Fraction(24)) == Fraction(24, 25)


def test_speed_ratio_ignores_pulldown_and_equal_rates():
    assert speed_ratio(Fraction(24000, 1001), Fraction(30000, 1001)) is None
    assert speed_ratio(Fraction(25), Fraction(25)) is None
    assert speed_ratio(None, Fraction(25)) is None


def test_parse_rate_understands_the_broadcast_shorthands():
    assert parse_rate("23.976") == Fraction(24000, 1001)
    assert parse_rate("29.97") == Fraction(30000, 1001)
    assert parse_rate("25") == Fraction(25)
    assert parse_rate("25/24") == Fraction(25, 24)
    assert parse_rate("24000/1001") == Fraction(24000, 1001)


def test_parse_rate_rejects_nonsense():
    for bad in ("", "fast", "-25", "0", "25/0"):
        with pytest.raises(ValueError):
            parse_rate(bad)


def test_formatting():
    assert format_rate(Fraction(24000, 1001)) == "23.976"
    assert format_rate(Fraction(25)) == "25"
    assert format_ratio(Fraction(25, 24)) == "25/24"
    assert format_ratio(1.0416667) == "1.041667"


def test_drift_per_hour_is_the_number_people_feel():
    # 4.1667 % of an hour is two and a half minutes
    assert drift_per_hour(Fraction(25, 24)) == pytest.approx(150.0)
    assert "150.0 s per hour" in describe_drift(Fraction(25, 24))
    assert "+300.0 s over the whole file" in describe_drift(Fraction(25, 24), 7200)
