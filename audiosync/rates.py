"""Frame rates, speed ratios and the arithmetic that connects them.

Two releases of the same film often run at different frame rates, and when the
conversion between them was a *speed change* rather than a frame-count change,
everything on the slower release is stretched by a constant factor: a 24 fps
film played out at 25 fps (the classic PAL speedup) finishes 4 % earlier, so a
fixed audio delay drifts apart by 2.5 minutes per hour.

This module knows the handful of ratios such conversions produce, so a measured
drift can be snapped to the exact rational number the release was made with --
an exact ratio leaves *zero* residual drift, however long the film is.

Note that not every frame-rate difference implies a speed change: 3:2 pulldown
turns 24 fps into 30 fps by repeating fields, and the running time does not
change at all.  Only ratios close to 1 are plausible speed changes, which is
what ``PLAUSIBLE_MIN``/``PLAUSIBLE_MAX`` express.
"""

from __future__ import annotations

from fractions import Fraction

# Frame rates that show up in real releases.  The /1001 variants are the NTSC
# "drop" rates (23.976, 29.97, 59.94, ...).
STANDARD_RATES: tuple[Fraction, ...] = (
    Fraction(24000, 1001),
    Fraction(24),
    Fraction(25),
    Fraction(30000, 1001),
    Fraction(30),
    Fraction(48000, 1001),
    Fraction(48),
    Fraction(50),
    Fraction(60000, 1001),
    Fraction(60),
)

# A speed conversion between two releases of the same material never changes
# the running time by more than ~5 %; anything further apart is a frame-count
# conversion (pulldown, frame doubling) that leaves the timing alone.
PLAUSIBLE_MIN = 0.88
PLAUSIBLE_MAX = 1.14

# Two standard ratios are never closer together than ~1e-3 (24/23.976 = 1.001
# vs. 1.0), so this is a safe radius for snapping a measurement to an exact one.
SNAP_TOLERANCE = 1.5e-4


def is_plausible(scale: float) -> bool:
    """True when a speed ratio is small enough to be a real speed conversion."""
    return PLAUSIBLE_MIN <= scale <= PLAUSIBLE_MAX


def standard_ratios() -> list[Fraction]:
    """Every plausible speed ratio between two standard frame rates, ascending."""
    seen: set[Fraction] = set()
    for fast in STANDARD_RATES:
        for slow in STANDARD_RATES:
            ratio = Fraction(fast, slow)
            if ratio != 1 and is_plausible(float(ratio)):
                seen.add(ratio)
    return sorted(seen)


def snap_to_standard(
    scale: float, tolerance: float = SNAP_TOLERANCE
) -> Fraction | None:
    """Return the exact standard ratio ``scale`` is measuring, if there is one.

    Snapping matters: ``25/24`` applied as a rational keeps the two tracks
    locked forever, while the measured 1.0416673 would still drift by a frame
    or two over a long film.
    """
    best: Fraction | None = None
    best_err = tolerance
    for ratio in (*standard_ratios(), Fraction(1)):
        err = abs(float(ratio) - scale)
        if err < best_err:
            best, best_err = ratio, err
    return best


def speed_ratio(fps_ref: Fraction | None, fps_other: Fraction | None) -> Fraction | None:
    """Speed ratio implied by two frame rates, or None when it implies no speed change.

    The ratio maps *other*-file time onto *reference*-file time: a 25 fps
    release of a 24 fps film is 4 % short, so its timestamps must be multiplied
    by 25/24 to land on the 24 fps timeline.
    """
    if not fps_ref or not fps_other:
        return None
    ratio = Fraction(fps_other) / Fraction(fps_ref)
    if ratio == 1 or not is_plausible(float(ratio)):
        return None
    return ratio


def parse_rate(text: str) -> Fraction:
    """Parse a frame rate or ratio: '25', '24000/1001', '23.976', '1.0427'."""
    text = text.strip()
    if not text:
        raise ValueError("empty frame rate")
    try:
        if "/" in text:
            num, _, den = text.partition("/")
            value = Fraction(num.strip()) / Fraction(den.strip())
        else:
            value = Fraction(text)
    except (ValueError, ZeroDivisionError) as exc:
        raise ValueError(f"cannot parse {text!r} as a number or N/D fraction") from exc
    if value <= 0:
        raise ValueError(f"{text!r} must be positive")
    # A decimal shorthand for a broadcast rate means the exact rate: nobody has
    # ever shot at exactly 23.976 fps.
    if "/" not in text:
        for rate in STANDARD_RATES:
            if rate.denominator != 1 and abs(float(rate) - float(value)) < 5e-3:
                return rate
    return value


def format_rate(rate: Fraction | float | None) -> str:
    """Human-readable frame rate: '23.976', '25', '29.97'."""
    if rate is None:
        return "?"
    value = float(rate)
    if abs(value - round(value)) < 1e-6:
        return str(round(value))
    return f"{value:.3f}".rstrip("0").rstrip(".")


def format_ratio(scale: Fraction | float) -> str:
    """Human-readable speed ratio: '25/24' for exact ones, else 7 significant digits."""
    if isinstance(scale, Fraction):
        return f"{scale.numerator}/{scale.denominator}"
    return f"{scale:.7g}"


def drift_per_hour(scale: Fraction | float) -> float:
    """Seconds of drift one hour of material accumulates at this ratio."""
    return (float(scale) - 1.0) * 3600.0


def describe_drift(scale: Fraction | float, duration: float | None = None) -> str:
    """Explain a ratio the way it is felt: seconds gained or lost over time."""
    per_hour = drift_per_hour(scale)
    text = f"{format_ratio(scale)} ({per_hour:+.1f} s per hour"
    if duration:
        text += f", {(float(scale) - 1.0) * duration:+.1f} s over the whole file"
    return text + ")"
