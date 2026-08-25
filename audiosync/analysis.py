"""Offset detection between two audio tracks.

The audio of each file is decoded by ffmpeg to mono low-rate PCM and streamed
through a pipe; we reduce it on the fly to an RMS loudness envelope (default
100 values per second).  Nothing close to the size of the input file is ever
held in memory: a 3-hour movie collapses to a few megabytes of float32.

Envelope cross-correlation is robust across different-language dubs because
music, effects and the overall dynamics of the mix line up even when the
dialogue does not.

Two releases can also run at different *speeds* -- a 24 fps film played out at
25 fps is 4 % short -- and then no single delay can hold: the tracks drift
apart as the film goes on.  The relation between the two timelines is then
affine, ``t_ref = scale * t_other + offset``, and this module measures both
terms: :func:`search_scale` finds the speed ratio, :func:`measure_drift`
sharpens it by re-measuring the offset at anchor points spread over the whole
file and fitting a line through them.

:func:`compare_tracks` answers a different question -- not *when* two tracks
line up, but *how alike* they are once they do -- by working on the raw
waveform instead of the envelope, since the envelope's robustness across
different dubs is exactly what would hide the difference here.
"""

from __future__ import annotations

import subprocess
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from .rates import PLAUSIBLE_MAX, PLAUSIBLE_MIN, is_plausible, standard_ratios

_CHUNK = 1 << 20  # bytes read from the ffmpeg pipe at a time (1 MiB)


class AnalysisError(RuntimeError):
    pass


def _decode_command(
    path: str,
    audio_type_index: int,
    sample_rate: int,
    duration: float | None = None,
    start: float | None = None,
) -> list[str]:
    """ffmpeg invocation that decodes one audio track to mono s16le PCM on stdout."""
    cmd = ["ffmpeg", "-nostdin", "-v", "error"]
    if start is not None and start > 0:
        cmd += ["-ss", f"{start:.6f}"]
    if duration is not None and duration > 0:
        cmd += ["-t", f"{duration:.6f}"]
    cmd += [
        "-i", path,
        "-map", f"0:a:{audio_type_index}",
        "-vn", "-sn", "-dn",
        "-ac", "1",
        # first_pts=0 materializes container-level delays (e.g. an mkv audio
        # track whose timestamps start late) as actual leading silence, and
        # async fills timestamp gaps, so the decode reflects real timing.
        "-af", f"aresample={sample_rate}:async=1000:first_pts=0",
        "-f", "s16le",
        "-",
    ]
    return cmd


def extract_envelope(
    path: str,
    audio_type_index: int,
    sample_rate: int = 8000,
    hop_ms: float = 10.0,
    duration: float | None = None,
    start: float | None = None,
) -> np.ndarray:
    """Stream-decode one audio track and return its RMS envelope (one value per hop)."""
    hop = max(1, int(round(sample_rate * hop_ms / 1000.0)))
    cmd = _decode_command(path, audio_type_index, sample_rate, duration, start)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdout is not None

    pieces: list[np.ndarray] = []
    leftover = bytearray()
    hop_bytes = hop * 2  # s16le
    while True:
        data = proc.stdout.read(_CHUNK)
        if not data:
            break
        leftover.extend(data)
        n_hops = len(leftover) // hop_bytes
        if n_hops:
            usable = n_hops * hop_bytes
            x = np.frombuffer(bytes(leftover[:usable]), dtype="<i2").astype(np.float32)
            x /= 32768.0
            pieces.append(np.sqrt((x.reshape(n_hops, hop) ** 2).mean(axis=1)))
            del leftover[:usable]

    stderr = proc.stderr.read() if proc.stderr else b""
    proc.wait()
    if proc.returncode != 0:
        raise AnalysisError(
            f"ffmpeg failed decoding audio from {path!r}: "
            f"{stderr.decode(errors='replace').strip()}"
        )
    if not pieces:
        raise AnalysisError(f"no audio decoded from {path!r} (track a:{audio_type_index})")
    return np.concatenate(pieces)


def decode_waveform(
    path: str,
    audio_type_index: int,
    sample_rate: int,
    duration: float | None = None,
    start: float | None = None,
) -> np.ndarray:
    """Decode a short slice of one audio track to mono float32 PCM in [-1, 1].

    Unlike :func:`extract_envelope`, nothing is reduced here -- the whole
    slice is held in memory at once -- so this is meant for the short windows
    :func:`compare_tracks` uses (a few seconds each), not for scanning
    minutes or hours of audio.
    """
    cmd = _decode_command(path, audio_type_index, sample_rate, duration, start)
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0:
        raise AnalysisError(
            f"ffmpeg failed decoding audio from {path!r}: "
            f"{proc.stderr.decode(errors='replace').strip()}"
        )
    if not proc.stdout:
        raise AnalysisError(f"no audio decoded from {path!r} (track a:{audio_type_index})")
    x = np.frombuffer(proc.stdout, dtype="<i2").astype(np.float32)
    x /= 32768.0
    return x


def _normalize(env: np.ndarray) -> np.ndarray:
    """Log-compress and center an envelope so mix loudness differences matter less."""
    e = np.log1p(env * 1000.0)
    e -= e.mean()
    std = e.std()
    if std > 0:
        e /= std
    return e


def _fft_xcorr(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Full linear cross-correlation of ``a`` and ``b`` at every integer lag, via FFT.

    Returns ``(lags, values)`` with ``values[i] = sum_t a[t] * b[t - lags[i]]``:
    positive lags mean ``b`` has to be delayed to line up with ``a``.
    """
    n = len(a) + len(b) - 1
    nfft = 1 << (n - 1).bit_length()
    corr = np.fft.irfft(np.fft.rfft(a, nfft) * np.conj(np.fft.rfft(b, nfft)), nfft)
    # corr[k] = sum_t a[t] * b[t - k]  (circular): positive lags k live at the
    # front of the array, negative lags at the back.
    pos = corr[: len(a)]
    neg = corr[nfft - (len(b) - 1):]
    values = np.concatenate([neg, pos])
    lags = np.concatenate([np.arange(-(len(b) - 1), 0), np.arange(0, len(a))])
    return lags, values


@dataclass
class OffsetResult:
    offset: float  # seconds to delay the *other* file so it lines up with the reference
    score: float  # normalized correlation at the peak, roughly 0..1
    peak_ratio: float  # peak vs. best value >2 s away from it; higher = less ambiguous


def find_offset(
    env_ref: np.ndarray,
    env_other: np.ndarray,
    hop_s: float,
    max_lag_s: float | None = None,
) -> OffsetResult:
    """Cross-correlate two envelopes (FFT-based) and locate the best alignment.

    Returns the time in seconds by which the *other* stream must be delayed
    (positive) or advanced (negative) to match the reference.
    """
    a = _normalize(env_ref)
    b = _normalize(env_other)
    lags, values = _fft_xcorr(a, b)

    if max_lag_s is not None:
        max_lag = int(round(max_lag_s / hop_s))
        mask = np.abs(lags) <= max_lag
        if not mask.any():
            raise AnalysisError("max offset window too small for the given hop size")
        values = values[mask]
        lags = lags[mask]

    best = int(np.argmax(values))
    peak = values[best]
    lag = int(lags[best])

    # Peak sharpness: compare against the best correlation more than 2 s away.
    guard = int(round(2.0 / hop_s))
    away = np.abs(lags - lag) > guard
    runner_up = float(values[away].max()) if away.any() else 0.0
    peak_ratio = float(peak / runner_up) if runner_up > 0 else float("inf")

    # Rough normalized score; overlap length varies with the lag, so this is
    # an approximation, good enough as a confidence signal.
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    score = float(peak / denom) if denom > 0 else 0.0

    return OffsetResult(offset=lag * hop_s, score=score, peak_ratio=peak_ratio)


# ---------------------------------------------------------------------------
# Speed ratio (drift) detection
#
# Everything below models the two timelines as ``t_ref = scale * t_other +
# offset``.  ``scale == 1`` is the ordinary constant-delay case the rest of the
# tool assumes; anything else means the files run at different speeds.


def resample_envelope(env: np.ndarray, scale: float, out_len: int | None = None) -> np.ndarray:
    """Stretch an envelope in time by ``scale``, keeping the same hop grid.

    Output sample ``j`` is taken from input position ``j / scale``, so the
    result is what the track would have looked like had it been played
    ``scale`` times slower.  Linear interpolation is plenty here: the envelope
    is already a heavily smoothed version of the audio.
    """
    if scale == 1.0 and out_len is None:
        return env
    if len(env) == 0:
        return env
    if out_len is None:
        out_len = max(1, int(round(len(env) * scale)))
    positions = np.arange(out_len, dtype=np.float64) / scale
    return np.interp(positions, np.arange(len(env), dtype=np.float64), env).astype(np.float32)


def scale_candidates(
    priors: list[float],
    span_s: float,
    grid_step_s: float = 1.0,
    low: float = PLAUSIBLE_MIN,
    high: float = PLAUSIBLE_MAX,
) -> list[float]:
    """Speed ratios worth trying: the likely ones, plus a grid over the rest.

    The grid is spaced so that neighbouring candidates smear the correlation by
    at most ``grid_step_s`` seconds over the ``span_s`` of material being
    compared -- fine enough that the true ratio always falls inside the
    capture range of some candidate, coarse enough to stay cheap.
    """
    step = min(5e-3, max(1e-4, grid_step_s / max(span_s, 1.0)))
    grid = np.arange(low, high + step / 2, step)
    values = [1.0, *priors, *(float(r) for r in standard_ratios()), *grid.tolist()]
    unique: list[float] = []
    for value in sorted(values):
        if not is_plausible(value):
            continue
        if not unique or value - unique[-1] > step / 8:
            unique.append(value)
        elif abs(value - 1.0) < abs(unique[-1] - 1.0):
            unique[-1] = value  # prefer the exact prior over a nearby grid point
    return unique


@dataclass
class ScaleResult:
    scale: float
    offset: float  # seconds; t_ref = scale * t_other + offset
    score: float
    peak_ratio: float
    unity_score: float  # score of the plain constant-delay hypothesis, for comparison

    @property
    def improvement(self) -> float:
        """How much better than a constant delay this ratio explains the pair."""
        return self.score / self.unity_score if self.unity_score > 0 else float("inf")


def search_scale(
    env_ref: np.ndarray,
    env_other: np.ndarray,
    hop_s: float,
    candidates: list[float],
    max_lag_s: float | None = None,
) -> ScaleResult:
    """Correlate the two envelopes once per candidate speed ratio; keep the best.

    Stretching one envelope by a wrong ratio smears its peak, so the correct
    ratio stands out as the one with the sharpest, strongest match.
    """
    best: ScaleResult | None = None
    unity: float = 0.0
    for scale in candidates:
        stretched = resample_envelope(env_other, scale)
        if len(stretched) < 4:
            continue
        res = find_offset(env_ref, stretched, hop_s, max_lag_s=max_lag_s)
        if scale == 1.0:
            unity = res.score
        if best is None or res.score > best.score:
            best = ScaleResult(
                scale=scale, offset=res.offset, score=res.score,
                peak_ratio=res.peak_ratio, unity_score=0.0,
            )
    if best is None:
        raise AnalysisError("no usable speed ratio candidates")
    best.unity_score = unity
    return best


@dataclass
class Anchor:
    """One local offset measurement, at a point in the non-reference timeline."""

    other_time: float  # centre of the measured window, in the other file's timeline
    residual: float  # seconds the current model was wrong by here
    peak_ratio: float
    accepted: bool


@dataclass
class DriftResult:
    scale: float
    offset: float  # seconds; t_ref = scale * t_other + offset
    anchors: list[Anchor] = field(default_factory=list)
    residual_ms: float = 0.0  # RMS distance of the anchors from the fitted line
    scale_stderr: float = 0.0  # 1-sigma uncertainty of the slope
    span_s: float = 0.0  # distance between the outermost anchors

    @property
    def accepted_anchors(self) -> list[Anchor]:
        return [a for a in self.anchors if a.accepted]

    def drift_over(self, duration: float) -> float:
        """Seconds the tracks would drift apart over ``duration`` if left uncorrected."""
        return (self.scale - 1.0) * duration

    def is_significant(self, duration: float, min_drift_s: float) -> bool:
        """True when the measured ratio is both big enough to hear and solid enough to trust."""
        drift = abs(self.drift_over(duration))
        if drift < min_drift_s:
            return False
        # Demand the slope be several sigma away from "no drift at all".
        return abs(self.scale - 1.0) > max(3.0 * self.scale_stderr, 1e-7)


def _fit_line(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float, float]:
    """Least-squares ``y = slope * x + intercept``; also returns RMS residual and slope stderr."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n = len(x)
    x_mean, y_mean = x.mean(), y.mean()
    dx = x - x_mean
    sxx = float((dx * dx).sum())
    if sxx <= 0:
        return 0.0, float(y_mean), 0.0, float("inf")
    slope = float((dx * (y - y_mean)).sum() / sxx)
    intercept = float(y_mean - slope * x_mean)
    residuals = y - (slope * x + intercept)
    rms = float(np.sqrt((residuals**2).mean()))
    if n > 2:
        sigma = float(np.sqrt((residuals**2).sum() / (n - 2)))
        stderr = sigma / np.sqrt(sxx)
    else:
        # Two points fit a line exactly; fall back on the resolution of a single
        # measurement (a few ms) spread over the baseline.
        stderr = 0.005 / np.sqrt(sxx) if sxx > 0 else float("inf")
    return slope, intercept, rms, float(stderr)


def _anchor_positions(
    lo_t: float, hi_t: float, window_s: float, margin_s: float, count: int
) -> list[float]:
    """Reference-timeline start times for ``count`` evenly spread measurement windows."""
    usable = (hi_t - margin_s) - (lo_t + margin_s) - window_s
    if usable < 0:
        return []
    first = lo_t + margin_s
    if count <= 1:
        return [first + usable / 2.0]
    return [first + usable * k / (count - 1) for k in range(count)]


def measure_drift(
    ref_path: str,
    ref_track: int,
    other_path: str,
    other_track: int,
    scale: float,
    offset: float,
    ref_duration: float | None,
    other_duration: float | None,
    *,
    anchors: int = 5,
    window_s: float = 30.0,
    search_s: float = 5.0,
    sample_rate: int = 8000,
    min_span_s: float = 30.0,
    min_peak_ratio: float = 1.15,
    progress: Callable[[int, int, int], None] | None = None,
) -> DriftResult | None:
    """Sharpen ``scale``/``offset`` by re-measuring the offset across the whole file.

    A single correlation over the first minutes can only ever give the *local*
    delay there.  Measuring it again near the end and fitting a line through
    the measurements is what separates "the dub starts 2 s late" from "the dub
    runs 4 % fast", and it pins the ratio down far more precisely than a
    correlation of stretched envelopes can.

    Two passes: the first with a wide search window and coarse resolution to
    catch a badly wrong starting estimate, the second with the estimate from
    the first pass folded in, which makes every window line up almost perfectly
    and lets it measure to the millisecond.

    Returns None when the files are too short (or too little of them overlaps)
    to say anything about drift, in which case the caller should stay with a
    plain constant delay.
    """
    if ref_duration is None or other_duration is None:
        return None

    result: DriftResult | None = None
    passes = (
        # (window search margin, envelope hop in ms)
        (search_s, 10.0),
        (max(0.5, min(search_s, 1.0)), 1.0),
    )
    for pass_index, (margin, hop_ms) in enumerate(passes):
        hop_s = hop_ms / 1000.0
        lo_t = max(0.0, offset)
        hi_t = min(ref_duration, scale * other_duration + offset)
        starts = _anchor_positions(lo_t, hi_t, window_s, margin, anchors)
        if len(starts) < 2 or (starts[-1] - starts[0]) < min_span_s:
            return result

        measured: list[Anchor] = []
        for index, t_start in enumerate(starts):
            if progress is not None:
                progress(pass_index, index, len(starts))
            u_start = (t_start - offset) / scale
            u_window = window_s / scale
            try:
                raw = extract_envelope(
                    other_path, other_track, sample_rate, hop_ms,
                    duration=u_window, start=u_start,
                )
                env_ref = extract_envelope(
                    ref_path, ref_track, sample_rate, hop_ms,
                    duration=window_s + 2 * margin, start=t_start - margin,
                )
            except AnalysisError:
                continue
            env_other = resample_envelope(raw, scale, out_len=int(round(window_s / hop_s)))
            if len(env_other) < 4 or len(env_ref) < len(env_other):
                continue
            try:
                res = find_offset(env_ref, env_other, hop_s, max_lag_s=2 * margin)
            except AnalysisError:
                continue
            # env_ref starts `margin` before the window the stretched envelope
            # covers, so a perfect model would put the peak exactly at `margin`.
            residual = res.offset - margin
            accepted = (
                abs(residual) <= margin * 0.98 and res.peak_ratio >= min_peak_ratio
            )
            measured.append(
                Anchor(
                    other_time=u_start + u_window / 2.0,
                    residual=residual,
                    peak_ratio=res.peak_ratio,
                    accepted=accepted,
                )
            )

        good = [a for a in measured if a.accepted]
        if len(good) < 2:
            return result
        span = good[-1].other_time - good[0].other_time
        if span < min_span_s:
            return result

        slope, intercept, rms, stderr = _fit_line(
            np.array([a.other_time for a in good]),
            np.array([a.residual for a in good]),
        )
        scale = scale + slope
        offset = offset + intercept
        if not is_plausible(scale):
            return result
        result = DriftResult(
            scale=scale,
            offset=offset,
            anchors=measured,
            residual_ms=rms * 1000.0,
            scale_stderr=stderr,
            span_s=span,
        )
    return result


def refine_offset(
    ref_path: str,
    ref_track: int,
    other_path: str,
    other_track: int,
    coarse_offset: float,
    ref_duration: float | None,
    other_duration: float | None,
    sample_rate: int = 8000,
    window_s: float = 60.0,
) -> float | None:
    """Second pass at 1 ms resolution over a short window centered in the overlap.

    Returns the refined offset in seconds, or None if refinement was not
    possible or disagreed with the coarse estimate (in which case the coarse
    value should be kept).
    """
    fine_hop_ms = 1.0
    max_residual_s = 0.05  # only trust refinements within +-50 ms of the coarse peak

    ref_end = ref_duration if ref_duration else window_s * 4
    other_end = (other_duration if other_duration else window_s * 4) + coarse_offset
    ov_start = max(0.0, coarse_offset)
    ov_end = min(ref_end, other_end)
    if ov_end - ov_start < 5.0:
        return None
    window = min(window_s, ov_end - ov_start)
    t0 = ov_start + (ov_end - ov_start - window) / 2.0

    try:
        env_ref = extract_envelope(
            ref_path, ref_track, sample_rate, fine_hop_ms, duration=window, start=t0
        )
        env_other = extract_envelope(
            other_path, other_track, sample_rate, fine_hop_ms,
            duration=window, start=t0 - coarse_offset,
        )
    except AnalysisError:
        return None

    try:
        res = find_offset(env_ref, env_other, fine_hop_ms / 1000.0, max_lag_s=max_residual_s)
    except AnalysisError:
        return None
    if abs(res.offset) > max_residual_s or res.peak_ratio < 1.05:
        return None
    return coarse_offset + res.offset


# ---------------------------------------------------------------------------
# Fine-grained similarity ("compare"): telling apart two same-language tracks
# that are actually different recordings.
#
# Envelope cross-correlation (above) is deliberately robust across different
# dubs of the same film -- music, effects and mix dynamics line up even when
# the dialogue does not -- which is exactly wrong for this question. Here we
# work on the raw waveform instead of the RMS envelope (no log-compression:
# that is precisely what flattens the dialogue-level detail this needs), in
# several short windows spread across the file, and aggregate. Two encodes of
# the *same* dub correlate highly almost everywhere; two different dubs only
# correlate during shared music/SFX passages, not during dialogue.


def _zscore(x: np.ndarray) -> np.ndarray:
    """Center and unit-scale raw samples -- no log compression, unlike ``_normalize``."""
    x = x.astype(np.float64) - x.mean()
    std = x.std()
    if std > 0:
        x /= std
    return x


def raw_correlation(window_ref: np.ndarray, window_other: np.ndarray, max_lag: int) -> float:
    """Best normalized cross-correlation between two raw-waveform windows, within ``max_lag`` samples.

    By Cauchy-Schwarz this is always in [-1, 1] regardless of window length or
    overlap, so it can be aggregated across windows directly.
    """
    if len(window_ref) == 0 or len(window_other) == 0:
        return 0.0
    a, b = _zscore(window_ref), _zscore(window_other)
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    lags, values = _fft_xcorr(a, b)
    mask = np.abs(lags) <= max_lag
    if not mask.any():
        return 0.0
    return float(values[mask].max()) / (na * nb)


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x.astype(np.float64) ** 2))) if len(x) else 0.0


@dataclass
class WindowScore:
    """One comparison window's result."""

    ref_time: float  # window start, in the reference file's timeline
    correlation: float = 0.0  # raw_correlation() result, in [-1, 1]
    used: bool = False  # False when the window was too quiet or failed to decode


@dataclass
class CompareResult:
    similarity: float  # 0..1, aggregated across usable windows
    offset: float  # seconds; positive = the other file's track lags the reference's
    windows: list[WindowScore] = field(default_factory=list)

    @property
    def usable_windows(self) -> list[WindowScore]:
        return [w for w in self.windows if w.used]


def compare_tracks(
    ref_path: str,
    ref_track: int,
    other_path: str,
    other_track: int,
    offset: float,
    ref_duration: float | None,
    other_duration: float | None,
    *,
    scan_s: float | None = None,
    sample_rate: int = 32000,
    window_s: float = 3.0,
    windows: int = 9,
    jitter_ms: float = 30.0,
    min_rms: float = 1e-4,
    progress: Callable[[int, int], None] | None = None,
) -> CompareResult:
    """Measure how alike two already-aligned tracks actually sound.

    ``offset`` is the delay (seconds, same convention as :func:`find_offset`'s
    result) that already lines up ``other_path`` with ``ref_path``; this only
    measures how well they then match, in ``windows`` short clips spread
    across the overlap. Each window is compared at a small range of lags
    (``jitter_ms``) around zero to absorb the residual imprecision of the
    alignment step, not to re-search for a different offset.

    ``scan_s`` bounds how much of the overlap the windows are spread across
    (``None`` or ``<= 0`` means the whole overlap), mirroring ``sync``'s
    ``--scan-seconds``.
    """
    lo_t = max(0.0, offset)
    hi_candidates: list[float] = []
    if ref_duration is not None and other_duration is not None:
        hi_candidates.append(min(ref_duration, other_duration + offset))
    if scan_s is not None and scan_s > 0:
        hi_candidates.append(lo_t + scan_s)
    hi_t = min(hi_candidates) if hi_candidates else lo_t + window_s * windows

    if hi_t <= lo_t:
        return CompareResult(similarity=0.0, offset=offset, windows=[])

    margin = jitter_ms / 1000.0
    starts = _anchor_positions(lo_t, hi_t, window_s, margin, windows)
    if not starts:
        # Overlap too short for the requested window/margin/count; fall back
        # to a single window sized to whatever overlap there is.
        starts = [lo_t]
        window_s = max(0.1, min(window_s, hi_t - lo_t))

    max_lag = max(1, int(round(margin * sample_rate)))
    scored: list[WindowScore] = []
    for index, t_start in enumerate(starts):
        if progress is not None:
            progress(index, len(starts))
        try:
            ref_wave = decode_waveform(
                ref_path, ref_track, sample_rate,
                duration=window_s + 2 * margin, start=t_start - margin,
            )
            other_wave = decode_waveform(
                other_path, other_track, sample_rate,
                duration=window_s, start=t_start - offset,
            )
        except AnalysisError:
            scored.append(WindowScore(t_start, used=False))
            continue
        if (
            len(other_wave) < sample_rate * window_s * 0.5
            or _rms(ref_wave) < min_rms
            or _rms(other_wave) < min_rms
        ):
            scored.append(WindowScore(t_start, used=False))
            continue
        corr = raw_correlation(ref_wave, other_wave, max_lag)
        scored.append(WindowScore(t_start, correlation=corr, used=True))

    usable = [w for w in scored if w.used]
    if not usable:
        return CompareResult(similarity=0.0, offset=offset, windows=scored)
    similarity = float(np.median([max(0.0, w.correlation) for w in usable]))
    return CompareResult(similarity=similarity, offset=offset, windows=scored)
