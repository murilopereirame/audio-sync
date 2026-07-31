"""Offset detection between two audio tracks.

The audio of each file is decoded by ffmpeg to mono low-rate PCM and streamed
through a pipe; we reduce it on the fly to an RMS loudness envelope (default
100 values per second).  Nothing close to the size of the input file is ever
held in memory: a 3-hour movie collapses to a few megabytes of float32.

Envelope cross-correlation is robust across different-language dubs because
music, effects and the overall dynamics of the mix line up even when the
dialogue does not.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass

import numpy as np

_CHUNK = 1 << 20  # bytes read from the ffmpeg pipe at a time (1 MiB)


class AnalysisError(RuntimeError):
    pass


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
        # hard compensation fills timestamp gaps with silence instead of
        # stretching the audio to hide them, so the envelope reflects the
        # track's real timeline -- including a track that was retimed with a
        # drift factor, whose packets no longer sit back to back.
        "-af", f"aresample={sample_rate}:async=1:min_hard_comp=0.01:first_pts=0",
        "-f", "s16le",
        "-",
    ]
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


def _normalize(env: np.ndarray) -> np.ndarray:
    """Log-compress and center an envelope so mix loudness differences matter less."""
    e = np.log1p(env * 1000.0)
    e -= e.mean()
    std = e.std()
    if std > 0:
        e /= std
    return e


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
    lag_bounds: tuple[float, float] | None = None,
    guard_s: float = 2.0,
) -> OffsetResult:
    """Cross-correlate two envelopes (FFT-based) and locate the best alignment.

    Returns the time in seconds by which the *other* stream must be delayed
    (positive) or advanced (negative) to match the reference.

    The search can be restricted either symmetrically (``max_lag_s``) or to an
    arbitrary window (``lag_bounds``, used by the drift probes: their "other"
    envelope is deliberately longer than the reference one, so only negative
    lags keep the two fully overlapped).  ``guard_s`` is how far from the peak
    the runner-up used for ``peak_ratio`` has to sit.
    """
    a = _normalize(env_ref)
    b = _normalize(env_other)
    n = len(a) + len(b) - 1
    nfft = 1 << (n - 1).bit_length()
    corr = np.fft.irfft(np.fft.rfft(a, nfft) * np.conj(np.fft.rfft(b, nfft)), nfft)
    # corr[k] = sum_t a[t] * b[t - k]  (circular): positive lags k live at the
    # front of the array, negative lags at the back.
    pos = corr[: len(a)]
    neg = corr[nfft - (len(b) - 1):]
    values = np.concatenate([neg, pos])
    lags = np.concatenate([np.arange(-(len(b) - 1), 0), np.arange(0, len(a))])

    if lag_bounds is None and max_lag_s is not None:
        lag_bounds = (-max_lag_s, max_lag_s)
    if lag_bounds is not None:
        lo = int(np.floor(lag_bounds[0] / hop_s))
        hi = int(np.ceil(lag_bounds[1] / hop_s))
        mask = (lags >= lo) & (lags <= hi)
        if not mask.any():
            raise AnalysisError("max offset window too small for the given hop size")
        values = values[mask]
        lags = lags[mask]

    best = int(np.argmax(values))
    peak = values[best]
    lag = int(lags[best])

    # Peak sharpness: compare against the best correlation further than guard_s away.
    guard = max(1, int(round(guard_s / hop_s)))
    away = np.abs(lags - lag) > guard
    runner_up = float(values[away].max()) if away.any() else 0.0
    peak_ratio = float(peak / runner_up) if runner_up > 0 else float("inf")

    # Rough normalized score; overlap length varies with the lag, so this is
    # an approximation, good enough as a confidence signal.
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    score = float(peak / denom) if denom > 0 else 0.0

    return OffsetResult(offset=lag * hop_s, score=score, peak_ratio=peak_ratio)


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
