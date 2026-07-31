"""Time-varying offset: measure the drift between two files and model it.

A single delay only fixes files that are out of sync by a *constant* amount.
When the two releases run at slightly different speeds the error grows with
time -- perfectly aligned in the first minutes, seconds apart at the end.
Common causes:

* PAL speed-up: a 24 fps film released at 25 fps runs 4.17 % fast (25/24).
* NTSC pulldown: 24 fps vs 23.976 fps, a 0.1 % difference (1001/1000).
* Audio resampled or re-encoded with a slightly wrong clock: a few ppm, which
  is still a second or two across a feature film.

So instead of measuring one offset, this module measures the offset at
several points spread over the whole runtime and fits

    offset(t) = offset0 + rate * t          (t = time on the reference)

to those samples.  ``rate`` is what a constant-delay tool cannot express: the
seconds of error accumulated per second of playback.  The model converts to
the pair mkvmerge wants, ``--sync TID:d,o/p``, which retimes a track as
``t_out = t_src * factor + displacement`` -- one linear correction applied to
every track of the shifted file, audio and subtitles alike, while the stream
data is still copied bit-exact.

Measuring a probe far from the seed offset needs a wide search window, and a
wide window is exactly where a smeared correlation peak hurts.  Both problems
are handled the same way: probes are walked from the start of the file to its
end, each one predicted by the model fitted to everything measured so far, and
the "other" envelope is time-scaled by the model's factor before correlating,
which un-smears the peak.  A second pass then re-measures every probe against
the fitted model at millisecond resolution.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from typing import Callable

import numpy as np

from .analysis import AnalysisError, extract_envelope, find_offset

# Speed ratios that occur in real releases, as exact rationals.  When the
# measured drift matches one of these, snapping to it makes the correction
# exact for the whole runtime instead of merely fitted.
_KNOWN_RATIOS: tuple[tuple[Fraction, str], ...] = (
    (Fraction(1001, 1000), "23.976/24 fps pulldown"),
    (Fraction(1000, 1001), "24/23.976 fps pulldown"),
    (Fraction(25, 24), "PAL speed-up (24 -> 25 fps)"),
    (Fraction(24, 25), "PAL slow-down (25 -> 24 fps)"),
    (Fraction(1001, 960), "23.976 -> 25 fps"),
    (Fraction(960, 1001), "25 -> 23.976 fps"),
)

# A drift smaller than this over the whole analyzed span is not worth
# correcting -- it is within the noise of the measurement itself.
NEGLIGIBLE_DRIFT_S = 0.05


def _fmt_number(value: float) -> str:
    if value == int(value):
        return str(int(value))
    return f"{value:.10g}"


def hms(seconds: float) -> str:
    """Format a timeline position as h:mm:ss (used in the drift report)."""
    sign = "-" if seconds < 0 else ""
    total = int(round(abs(seconds)))
    return f"{sign}{total // 3600}:{total // 60 % 60:02d}:{total % 60:02d}"


@dataclass(frozen=True)
class Ratio:
    """A timestamp scaling factor, kept as ``o/p`` so mkvmerge can take it verbatim."""

    num: float
    den: float = 1.0
    name: str | None = None  # set when snapped to a known standard

    @property
    def value(self) -> float:
        return self.num / self.den

    @property
    def is_unity(self) -> bool:
        return self.num == self.den

    def format(self) -> str:
        return f"{_fmt_number(self.num)}/{_fmt_number(self.den)}"

    @classmethod
    def from_value(cls, value: float, name: str | None = None) -> "Ratio":
        return cls(num=value, den=1.0, name=name)

    @classmethod
    def from_fraction(cls, frac: Fraction, name: str | None = None) -> "Ratio":
        return cls(num=float(frac.numerator), den=float(frac.denominator), name=name)


@dataclass
class OffsetSample:
    """One offset measurement, anchored at ``time`` on the reference timeline."""

    time: float
    offset: float
    peak_ratio: float
    score: float
    radius: float  # how far the search was allowed to wander
    used: bool = True  # cleared when the fit rejects it as an outlier


@dataclass
class DriftModel:
    """``offset(t) = offset0 + rate * t`` on the reference timeline."""

    offset0: float
    rate: float = 0.0
    ratio: Ratio | None = None  # exact factor when snapped to a known standard
    samples: list[OffsetSample] = field(default_factory=list)

    @classmethod
    def constant(cls, offset: float) -> "DriftModel":
        return cls(offset0=offset, rate=0.0)

    @classmethod
    def from_ratio(cls, ratio: Ratio, offset0: float) -> "DriftModel":
        return cls(offset0=offset0, rate=1.0 - 1.0 / ratio.value, ratio=ratio)

    def offset_at(self, t: float) -> float:
        return self.offset0 + self.rate * t

    @property
    def factor(self) -> Ratio:
        """Timestamp multiplier for the shifted file (mkvmerge's ``o/p``)."""
        if self.ratio is not None:
            return self.ratio
        if self.rate == 0.0:
            return Ratio(1.0, 1.0)
        return Ratio.from_value(1.0 / (1.0 - self.rate))

    @property
    def displacement(self) -> float:
        """Delay in seconds applied *after* the stretch (mkvmerge's ``d``)."""
        return self.offset0 * self.factor.value

    @property
    def has_drift(self) -> bool:
        return self.rate != 0.0

    def source_time(self, t: float) -> float:
        """Time in the shifted file that lands at reference time ``t``."""
        return (t - self.displacement) / self.factor.value

    def drift_over(self, seconds: float) -> float:
        return self.rate * seconds

    def residuals(self) -> np.ndarray:
        used = [s for s in self.samples if s.used]
        if not used:
            return np.zeros(0)
        return np.array([s.offset - self.offset_at(s.time) for s in used])

    def describe_rate(self) -> str:
        """Human-readable drift rate, e.g. '+2.5 s per minute (file runs fast)'."""
        per_min = self.rate * 60.0
        if abs(per_min) >= 1.0:
            magnitude = f"{per_min:+.3f} s per minute"
        elif abs(per_min) >= 0.001:
            magnitude = f"{per_min * 1000:+.1f} ms per minute"
        else:
            magnitude = f"{self.rate * 3600 * 1000:+.1f} ms per hour"
        return f"{magnitude} ({self.rate * 1e6:+.0f} ppm)"


# ---------------------------------------------------------------------------
# Probing


def stretch_envelope(env: np.ndarray, factor: float) -> np.ndarray:
    """Resample an envelope so one sample again spans one hop *of the reference*.

    The shifted file's envelope is sampled in its own timeline; multiplying
    that timeline by ``factor`` is what puts it on the reference's, so a drift
    of several seconds across the probe window stops smearing the peak.
    """
    if factor == 1.0 or len(env) < 2:
        return env
    n_out = int((len(env) - 1) * factor) + 1
    if n_out < 2:
        return env
    return np.interp(np.arange(n_out) / factor, np.arange(len(env)), env).astype(np.float32)


@dataclass
class _Probe:
    ref_path: str
    ref_track: int
    other_path: str
    other_track: int
    sample_rate: int
    window_s: float
    hop_ms: float
    ref_duration: float | None = None
    other_duration: float | None = None

    def measure(
        self, start: float, radius: float, model: DriftModel
    ) -> OffsetSample | None:
        """Correlate one window of the reference against the shifted file.

        ``start`` is on the reference timeline; ``radius`` how far the true
        offset may sit from the model's prediction.  Returns None when the
        window cannot be decoded or the peak is too vague to trust.
        """
        hop_s = self.hop_ms / 1000.0
        factor = model.factor.value
        src_window = self.window_s / factor + 2 * radius

        # Near either end of a file a window runs out of material.  Slide the
        # whole probe instead of truncating it: a truncated search window can
        # no longer reach the aligned position -- there is nothing before a
        # file's first second to correlate against -- and the probe fails for
        # geometric reasons rather than musical ones.
        if self.ref_duration:
            start = min(start, self.ref_duration - self.window_s)
        src_start = model.source_time(start) - radius
        short_at_start = max(0.0, -src_start)
        short_at_end = (
            max(0.0, src_start + src_window - self.other_duration)
            if self.other_duration else 0.0
        )
        if short_at_start > 0 and short_at_end > 0:
            return None  # the file is shorter than one probe plus its search
        slide = short_at_start - short_at_end
        src_start += slide
        start += slide * factor
        if start < 0 or (self.ref_duration and start + self.window_s > self.ref_duration):
            return None

        try:
            env_ref = extract_envelope(
                self.ref_path, self.ref_track, self.sample_rate, self.hop_ms,
                duration=self.window_s, start=start,
            )
            env_other = extract_envelope(
                self.other_path, self.other_track, self.sample_rate, self.hop_ms,
                duration=src_window, start=src_start,
            )
        except AnalysisError:
            return None
        if len(env_ref) < 10 or len(env_other) < len(env_ref):
            return None

        env_other = stretch_envelope(env_other, factor)
        # After stretching, sample j of env_other sits at reference time
        # other_t0 + j * hop, so both envelopes now advance at the same rate.
        other_t0 = factor * src_start + model.displacement
        span = (len(env_other) - len(env_ref)) * hop_s
        try:
            res = find_offset(
                env_ref, env_other, hop_s,
                # Only non-positive lags keep the (shorter) reference window
                # fully inside the other one; anything else is a partial
                # overlap whose correlation is not comparable.
                lag_bounds=(-span, 0.0),
                guard_s=max(0.2, min(2.0, radius / 2.0)),
            )
        except AnalysisError:
            return None

        # res.offset is where the other window landed relative to the
        # reference window; folding in where the model said it would land
        # gives the correction to the model at this point in the file.
        correction = (start - other_t0) + res.offset
        offset = model.offset_at(start + self.window_s / 2.0) + correction
        # A peak sitting on the edge of the search means the real match is
        # probably outside it.  The window is not always centred on the
        # prediction -- near the start of a file there is nothing to decode
        # before t=0 -- so the edges are derived from the geometry rather than
        # assumed to be +-radius.
        hi_c = start - other_t0
        lo_c = hi_c - span
        margin = 0.1 * (hi_c - lo_c)
        if not lo_c + margin <= correction <= hi_c - margin:
            return None
        if res.peak_ratio < 1.05:
            return None
        return OffsetSample(
            time=start + self.window_s / 2.0,
            offset=offset,
            peak_ratio=res.peak_ratio,
            score=res.score,
            radius=radius,
        )


def probe_times(overlap: tuple[float, float], probes: int, window_s: float) -> list[float]:
    """Evenly spread window start times across the overlapping region."""
    lo, hi = overlap
    span = hi - lo
    if span < window_s * 1.5:
        return []
    n = max(2, min(probes, int(span // window_s)))
    usable = span - window_s
    return [lo + usable * i / (n - 1) for i in range(n)]


# ---------------------------------------------------------------------------
# Fitting


def _theil_sen(times: np.ndarray, offsets: np.ndarray, min_dt: float) -> tuple[float, float]:
    """Median-of-pairwise-slopes fit: unbothered by a few badly measured probes."""
    slopes = [
        (offsets[j] - offsets[i]) / (times[j] - times[i])
        for i in range(len(times))
        for j in range(i + 1, len(times))
        if times[j] - times[i] >= min_dt
    ]
    if not slopes:
        return float(np.median(offsets)), 0.0
    rate = float(np.median(slopes))
    return float(np.median(offsets - rate * times)), rate


def fit_drift(
    samples: list[OffsetSample],
    min_samples: int = 3,
    min_span_s: float = 60.0,
    tolerance_s: float = 0.05,
) -> DriftModel | None:
    """Robustly fit offset(t) to the measured samples, discarding outliers.

    Returns None when there is not enough evidence for a slope (too few
    probes, or all of them crowded into one part of the file).
    """
    if len(samples) < min_samples:
        return None
    times = np.array([s.time for s in samples])
    offsets = np.array([s.offset for s in samples])
    if times.max() - times.min() < min_span_s:
        return None

    offset0, rate = _theil_sen(times, offsets, min_dt=min_span_s / 4.0)

    # Second pass: least squares over the samples the robust fit agrees with.
    resid = offsets - (offset0 + rate * times)
    mad = float(np.median(np.abs(resid - np.median(resid)))) * 1.4826
    keep = np.abs(resid) <= max(3.0 * mad, tolerance_s)
    if keep.sum() >= min_samples and times[keep].max() - times[keep].min() >= min_span_s:
        rate, offset0 = np.polyfit(times[keep], offsets[keep], 1)
        offset0, rate = float(offset0), float(rate)
    else:
        keep = np.ones(len(samples), dtype=bool)

    for sample, ok in zip(samples, keep):
        sample.used = bool(ok)
    return DriftModel(offset0=offset0, rate=rate, samples=list(samples))


def frame_rate_ratio(
    ref_fps: Fraction | None, other_fps: Fraction | None
) -> tuple[Fraction, str] | None:
    """The speed ratio implied by two video frame rates, if they differ.

    A release at 25 fps carrying the same frames as a 23.976 fps one plays
    4.27 % faster, and its audio was sped up to match -- so the timestamps of
    the shifted file have to be multiplied by ``fps_other / fps_ref``.  This is
    only a hypothesis: plenty of files differ in frame rate while their audio
    still runs at the same speed, so it is offered to the fit as a candidate
    and kept only if the measurements back it up.
    """
    if not ref_fps or not other_fps or ref_fps == other_fps:
        return None
    ratio = Fraction(other_fps) / Fraction(ref_fps)
    return ratio, f"{float(other_fps):g} -> {float(ref_fps):g} fps"


def snap_to_known_ratio(
    model: DriftModel,
    span_s: float,
    tolerance_s: float = 0.05,
    extra: tuple[tuple[Fraction, str], ...] = (),
) -> DriftModel:
    """Replace a fitted rate with an exact standard ratio when one fits as well.

    A fitted slope is only as good as the probes behind it; if 25/24 explains
    the same measurements, using 25/24 is right for the whole runtime rather
    than for the part that was sampled.  ``extra`` holds candidates derived
    from the files themselves, such as their frame rates.
    """
    usable = [s for s in model.samples if s.used]
    if len(usable) < 3 or span_s <= 0:
        return model
    times = np.array([s.time for s in usable])
    offsets = np.array([s.offset for s in usable])
    free_err = float(np.abs(offsets - (model.offset0 + model.rate * times)).max())

    best: tuple[float, DriftModel] | None = None
    for frac, name in tuple(extra) + _KNOWN_RATIOS:
        ratio = Ratio.from_fraction(frac, name)
        rate = 1.0 - 1.0 / ratio.value
        # Ratios that disagree with the measured drift by more than the drift
        # itself are not candidates, whatever the residuals say.
        if abs(rate - model.rate) * span_s > max(0.5, abs(model.rate) * span_s * 0.25):
            continue
        offset0 = float(np.median(offsets - rate * times))
        err = float(np.abs(offsets - (offset0 + rate * times)).max())
        if err <= free_err + tolerance_s and (best is None or err < best[0]):
            snapped = DriftModel(
                offset0=offset0, rate=rate, ratio=ratio, samples=model.samples
            )
            best = (err, snapped)
    return best[1] if best else model


# ---------------------------------------------------------------------------
# Orchestration

ProgressFn = Callable[[str], None]


def dominant_offset(offsets: np.ndarray, tolerance_s: float = 0.2) -> float:
    """The offset that fits the most probes -- the fallback when there is no slope.

    Plain averaging is the wrong answer for a file with an edit in it: the mean
    of "in sync for half an hour, then 4 s out" is 2 s out, which matches
    neither half.  The largest cluster of agreeing probes does match one, and
    ties go to the earlier one, which is where the file is usually unedited.
    """
    if not len(offsets):
        return 0.0
    best: tuple[int, float] | None = None
    for candidate in offsets:
        cluster = offsets[np.abs(offsets - candidate) <= tolerance_s]
        if best is None or len(cluster) > best[0]:
            best = (len(cluster), float(np.median(cluster)))
    return best[1]


def summarize(model: DriftModel, span: tuple[float, float], over_s: float) -> DriftAnalysis:
    """Score a fitted model: how big the drift is, and whether it is really a drift."""
    resid = model.residuals()
    offsets = np.array([s.offset for s in model.samples if s.used])
    analysis = DriftAnalysis(
        model=model,
        samples=model.samples,
        span=span,
        drift_total=model.rate * over_s,
        residual_rms=float(np.sqrt((resid**2).mean())) if len(resid) else 0.0,
        residual_max=float(np.abs(resid).max()) if len(resid) else 0.0,
        constant_offset=dominant_offset(offsets) if len(offsets) else model.offset0,
        # The fairest opponent for the fitted line is the *best* constant, the
        # one centred in the measured offsets -- not the one actually applied,
        # which favours the majority of the file instead.
        constant_residual_max=(
            float(offsets.max() - offsets.min()) / 2.0 if len(offsets) else 0.0
        ),
        significant=False,
    )
    analysis.significant = (
        abs(analysis.drift_total) > NEGLIGIBLE_DRIFT_S and analysis.drift_dominates
    )
    return analysis


@dataclass
class DriftAnalysis:
    model: DriftModel
    samples: list[OffsetSample]
    span: tuple[float, float]  # region of the reference timeline that was probed
    drift_total: float  # offset change across that region
    residual_rms: float
    residual_max: float
    constant_offset: float  # the single delay to use if the drift is not corrected
    constant_residual_max: float  # worst error the *best* single delay could achieve
    significant: bool  # drift large enough, and linear enough, to correct

    @property
    def linear(self) -> bool:
        """Whether one straight line explains the measurements."""
        return self.residual_max <= max(0.12, 0.05 * abs(self.drift_total))

    @property
    def drift_dominates(self) -> bool:
        """Whether a sloping line really explains the offsets better than a flat one.

        Two releases that differ by an *edit* -- an extra scene, an ad break --
        also show a changing offset, but as a step, not a slope.  Fitting a
        line through a step invents a speed difference that is not there and
        would smear both halves, so a slope is only believed when it explains
        the measurements at least twice as well as a constant does.
        """
        if self.constant_residual_max <= NEGLIGIBLE_DRIFT_S:
            return True  # a flat line already fits: nothing for a slope to explain
        return self.residual_max * 2.0 <= self.constant_residual_max


def measure_profile(
    probe: _Probe,
    starts: list[float],
    seed: DriftModel,
    seed_time: float,
    max_drift_rate: float,
    min_radius: float,
    max_radius: float,
    progress: ProgressFn | None = None,
) -> tuple[list[OffsetSample], DriftModel]:
    """Walk the probes from the start of the file to the end, tracking the offset.

    Each probe is searched around the prediction of the model fitted to the
    probes already measured, so an accumulating drift is followed instead of
    being lost: only the *residual* since the last successful measurement has
    to fall inside the search window.
    """
    samples: list[OffsetSample] = []
    model = seed
    last_time = seed_time
    for start in starts:
        gap = abs(start + probe.window_s / 2.0 - last_time)
        if len(samples) >= 2:
            # The slope is known; only its own error accumulates from here.
            radius = min(max_radius, max(min_radius, 0.002 * gap))
        else:
            radius = min(max_radius, max(min_radius, max_drift_rate * gap))

        sample = probe.measure(start, radius, model)
        if (sample is None or sample.peak_ratio < 2.0) and radius < max_radius:
            # Either nothing matched or nothing matched *convincingly*: the true
            # offset may have jumped out of the search window entirely (an edit,
            # an ad break, a wrong slope), leaving only noise inside it.  Cast a
            # wider net and keep whichever peak is sharper.
            wide = probe.measure(start, min(max_radius, max(4 * radius, 30.0)), model)
            if wide is not None and (sample is None or wide.peak_ratio > sample.peak_ratio):
                sample = wide
        if progress is not None:
            if sample is None:
                progress(f"  {hms(start + probe.window_s / 2.0)}   no usable match")
            else:
                progress(
                    f"  {hms(sample.time)}   offset {sample.offset * 1000:+9.1f} ms"
                    f"   (peak ratio {sample.peak_ratio:.2f})"
                )
        if sample is None:
            continue
        samples.append(sample)
        last_time = sample.time
        fitted = fit_drift(samples, min_samples=2, min_span_s=30.0)
        model = fitted if fitted is not None else DriftModel.constant(sample.offset)
    return samples, model


def analyze_drift(
    ref_path: str,
    ref_track: int,
    other_path: str,
    other_track: int,
    coarse_offset: float,
    ref_duration: float | None,
    other_duration: float | None,
    seed_time: float = 300.0,
    probes: int = 9,
    window_s: float = 30.0,
    hop_ms: float = 10.0,
    sample_rate: int = 8000,
    max_drift_rate: float = 0.06,
    candidate_ratios: tuple[tuple[Fraction, str], ...] = (),
    progress: ProgressFn | None = None,
) -> DriftAnalysis | None:
    """Measure the offset across the whole file and fit a drift model.

    Returns None when the files are too short to probe, or when the
    measurements do not support a slope; the caller then falls back to the
    plain constant offset.
    """
    if not ref_duration or not other_duration:
        return None
    seed = DriftModel.constant(coarse_offset)
    lo = max(0.0, coarse_offset)
    hi = min(ref_duration, other_duration + coarse_offset)
    starts = probe_times((lo, hi), probes, window_s)
    if len(starts) < 3:
        return None

    probe = _Probe(
        ref_path=ref_path, ref_track=ref_track,
        other_path=other_path, other_track=other_track,
        sample_rate=sample_rate, window_s=window_s, hop_ms=hop_ms,
        ref_duration=ref_duration, other_duration=other_duration,
    )
    samples, tracked = measure_profile(
        probe, starts, seed, min(seed_time, hi),
        max_drift_rate=max_drift_rate,
        min_radius=2.0,
        max_radius=max(30.0, max_drift_rate * (hi - lo)),
        progress=progress,
    )
    model = fit_drift(samples)
    if model is None:
        return None

    # Second pass: now that the speed ratio is known the probes can be
    # stretch-compensated and re-measured at 1 ms resolution.
    if progress is not None:
        progress("  refining at 1 ms resolution...")
    fine = _Probe(
        ref_path=ref_path, ref_track=ref_track,
        other_path=other_path, other_track=other_track,
        sample_rate=sample_rate, window_s=min(window_s, 20.0), hop_ms=1.0,
        ref_duration=ref_duration, other_duration=other_duration,
    )
    refined = [s for s in (fine.measure(t, 3.0, model) for t in starts) if s is not None]
    fine_model = fit_drift(refined) if len(refined) >= 3 else None
    if fine_model is not None:
        model, samples = fine_model, refined

    span = (min(s.time for s in samples), max(s.time for s in samples))
    model = snap_to_known_ratio(model, span_s=hi - lo, extra=candidate_ratios)
    return summarize(model, span=span, over_s=hi - lo)
