"""Build small test fixtures: two videos of the "same content" with a known offset.

File A and file B share a background track (a non-repeating sequence of noise
bursts, so the envelope correlation has a single sharp peak) but carry
different foreground tones, mimicking two different-language dubs.  File B's
audio is the shared track delayed by OFFSET_S.
"""

from __future__ import annotations

import shutil
import subprocess
import wave
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

SR = 8000
DUR_S = 25.0
OFFSET_S = 1.7  # file B lags file A by this much
DUAL_ENG_OFFSET_S = 0.9  # lag of the original-language track in the `media_dual` fixture

# `media_drift` fixture: file B runs 1 % fast and starts 1.5 s into the content,
# so it is roughly in sync at the beginning and ~3 s out by the end.
DRIFT_DUR_S = 300.0
DRIFT_RATIO = 1.01  # reference seconds per second of file B
DRIFT_DELAY_S = 1.5  # content of B at t=0 is the content of A at this time

# `media_fps` fixture: 25 fps reference vs a 24000/1001 fps file B, i.e. the
# same frames at a different rate, so B runs 4.27 % long.
FPS_RATIO = Fraction(24000, 1001) / Fraction(25)

# `media_edit` fixture: B carries an extra scene, so its offset steps rather
# than slopes -- a different problem that must not be "fixed" with a stretch.
EDIT_AT_S = 150.0
EDIT_EXTRA_S = 4.0

_HAVE_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None
_HAVE_MKVMERGE = shutil.which("mkvmerge") is not None

requires_ffmpeg = pytest.mark.skipif(not _HAVE_FFMPEG, reason="ffmpeg/ffprobe not installed")
requires_mkvmerge = pytest.mark.skipif(
    not (_HAVE_FFMPEG and _HAVE_MKVMERGE),
    reason="ffmpeg/ffprobe and mkvmerge (MKVToolNix) required",
)


def _shared_background(rng: np.random.Generator, n: int) -> np.ndarray:
    """Random, non-periodic noise bursts -> unambiguous correlation peak."""
    sig = np.zeros(n, dtype=np.float64)
    t = 0
    while t < n:
        gap = int(rng.uniform(0.05, 0.5) * SR)
        burst = int(rng.uniform(0.05, 0.4) * SR)
        amp = rng.uniform(0.1, 0.6)
        end = min(n, t + gap + burst)
        start = min(n, t + gap)
        sig[start:end] = amp * rng.standard_normal(end - start)
        t = end
    return sig


def _write_wav(path: Path, samples: np.ndarray) -> None:
    pcm = np.clip(samples, -1.0, 1.0)
    pcm = (pcm * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())


def _write_srt(path: Path, label: str) -> None:
    path.write_text(
        "1\n00:00:01,000 --> 00:00:03,000\n"
        f"{label} line one\n\n"
        "2\n00:00:10,000 --> 00:00:12,000\n"
        f"{label} line two\n"
    )


def _mux(
    video_out: Path,
    audio: list[tuple[Path, str]],
    srt: Path,
    sub_lang: str,
    duration: float = DUR_S,
    fps: str = "10",
) -> None:
    """Mux a dummy video, one or more audio tracks (wav, language) and one subtitle track."""
    cmd = [
        "ffmpeg", "-nostdin", "-v", "error", "-y",
        "-f", "lavfi", "-i", f"testsrc2=duration={duration}:size=160x120:rate={fps}",
    ]
    for wav, _ in audio:
        cmd += ["-i", str(wav)]
    cmd += ["-i", str(srt), "-map", "0:v"]
    for i in range(len(audio)):
        cmd += ["-map", f"{i + 1}:a"]
    cmd += [
        "-map", f"{len(audio) + 1}:s",
        "-c:v", "mpeg4", "-q:v", "10",
        "-c:a", "flac",
        "-c:s", "srt",
    ]
    for i, (_, lang) in enumerate(audio):
        cmd += [f"-metadata:s:a:{i}", f"language={lang}"]
    cmd += ["-metadata:s:s:0", f"language={sub_lang}", str(video_out)]
    subprocess.run(cmd, check=True)


def _delay(signal: np.ndarray, seconds: float) -> np.ndarray:
    d = int(seconds * SR)
    return np.concatenate([np.zeros(d), signal[: len(signal) - d]])


@pytest.fixture(scope="session")
def media(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    if not _HAVE_FFMPEG:
        pytest.skip("ffmpeg/ffprobe not installed")
    root = tmp_path_factory.mktemp("media")
    n = int(DUR_S * SR)
    rng = np.random.default_rng(42)
    shared = _shared_background(rng, n)
    t = np.arange(n) / SR

    # file A: shared background + 440 Hz "dub"
    audio_a = shared + 0.08 * np.sin(2 * np.pi * 440 * t)

    # file B: shared background delayed by OFFSET_S + 660 Hz "dub"
    audio_b = _delay(shared, OFFSET_S) + 0.08 * np.sin(2 * np.pi * 660 * t)

    wav_a, wav_b = root / "a.wav", root / "b.wav"
    _write_wav(wav_a, audio_a)
    _write_wav(wav_b, audio_b)
    srt_a, srt_b = root / "a.srt", root / "b.srt"
    _write_srt(srt_a, "english")
    _write_srt(srt_b, "german")

    file_a, file_b = root / "fileA.mkv", root / "fileB.mkv"
    _mux(file_a, [(wav_a, "eng")], srt_a, "eng")
    _mux(file_b, [(wav_b, "ger")], srt_b, "ger")
    return {"a": file_a, "b": file_b, "root": root}


def _long_pair(
    root: Path,
    ratio: float,
    delay: float,
    name: str,
    fps: tuple[str, str] = ("10", "10"),
) -> dict[str, Path]:
    """A pair of long files where B's content follows B(t) = A(ratio * t + delay).

    ``ratio`` 1.0 is the ordinary case (a constant offset); anything else makes
    the two files slide apart as they play.
    """
    n = int(DRIFT_DUR_S * SR)
    rng = np.random.default_rng(7)
    shared = _shared_background(rng, n)
    audio_a = shared + 0.08 * np.sin(2 * np.pi * 440 * np.arange(n) / SR)

    n_b = int((DRIFT_DUR_S - delay) / ratio * SR)
    src = (ratio * np.arange(n_b) / SR + delay) * SR
    audio_b = np.interp(src, np.arange(n), shared)
    audio_b += 0.08 * np.sin(2 * np.pi * 660 * np.arange(n_b) / SR)  # a different "dub"

    wav_a, wav_b = root / "a.wav", root / "b.wav"
    _write_wav(wav_a, audio_a)
    _write_wav(wav_b, audio_b)
    srt_a, srt_b = root / "a.srt", root / "b.srt"
    _write_srt(srt_a, "english")
    _write_srt(srt_b, "german")

    file_a, file_b = root / f"{name}A.mkv", root / f"{name}B.mkv"
    _mux(file_a, [(wav_a, "eng")], srt_a, "eng", duration=DRIFT_DUR_S, fps=fps[0])
    _mux(file_b, [(wav_b, "ger")], srt_b, "ger", duration=n_b / SR, fps=fps[1])
    return {"a": file_a, "b": file_b, "root": root}


@pytest.fixture(scope="session")
def media_drift(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """Two releases of the same content that run at different speeds.

    File B carries the same audio as file A, but resampled: one second of B is
    DRIFT_RATIO seconds of A, and B starts DRIFT_DELAY_S into the content.  A
    single delay can therefore line up the start or the end of B, never both.
    """
    if not _HAVE_FFMPEG:
        pytest.skip("ffmpeg/ffprobe not installed")
    return _long_pair(
        tmp_path_factory.mktemp("media_drift"), DRIFT_RATIO, DRIFT_DELAY_S, "drift"
    )


@pytest.fixture(scope="session")
def media_steady(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """Same length as `media_drift`, but B is only shifted -- no speed difference."""
    if not _HAVE_FFMPEG:
        pytest.skip("ffmpeg/ffprobe not installed")
    return _long_pair(
        tmp_path_factory.mktemp("media_steady"), 1.0, DRIFT_DELAY_S, "steady"
    )


@pytest.fixture(scope="session")
def media_edit(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """Same speed, but file B has EDIT_EXTRA_S of extra content spliced in halfway.

    The offset therefore *steps* instead of sloping: everything after the
    splice is shifted at once.  A speed correction must not be invented here.
    """
    if not _HAVE_FFMPEG:
        pytest.skip("ffmpeg/ffprobe not installed")
    root = tmp_path_factory.mktemp("media_edit")
    n = int(DRIFT_DUR_S * SR)
    rng = np.random.default_rng(7)
    shared = _shared_background(rng, n)
    audio_a = shared + 0.08 * np.sin(2 * np.pi * 440 * np.arange(n) / SR)

    cut = int(EDIT_AT_S * SR)
    extra = rng.standard_normal(int(EDIT_EXTRA_S * SR)) * 0.2  # an inserted scene
    lead = np.zeros(int(DRIFT_DELAY_S * SR))
    audio_b = np.concatenate([lead, shared[:cut], extra, shared[cut:]])
    audio_b += 0.08 * np.sin(2 * np.pi * 660 * np.arange(len(audio_b)) / SR)

    wav_a, wav_b = root / "a.wav", root / "b.wav"
    _write_wav(wav_a, audio_a)
    _write_wav(wav_b, audio_b)
    srt_a, srt_b = root / "a.srt", root / "b.srt"
    _write_srt(srt_a, "english")
    _write_srt(srt_b, "german")

    file_a, file_b = root / "editA.mkv", root / "editB.mkv"
    _mux(file_a, [(wav_a, "eng")], srt_a, "eng", duration=DRIFT_DUR_S)
    _mux(file_b, [(wav_b, "ger")], srt_b, "ger", duration=len(audio_b) / SR)
    return {"a": file_a, "b": file_b, "root": root}


@pytest.fixture(scope="session")
def media_fps(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """A frame rate divergence: 25 fps against 24000/1001 fps, audio sped up to match.

    This is the PAL/NTSC case -- the same frames shown at different rates, so
    file B's whole runtime (audio included) is FPS_RATIO times the reference's.
    """
    if not _HAVE_FFMPEG:
        pytest.skip("ffmpeg/ffprobe not installed")
    return _long_pair(
        tmp_path_factory.mktemp("media_fps"), float(FPS_RATIO), DRIFT_DELAY_S, "fps",
        fps=("25", "24000/1001"),
    )


@pytest.fixture(scope="session")
def media_dual(media, tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """File A (eng) plus a dub release carrying both its dub and the original language.

    File B's tracks are deliberately given *different* offsets relative to A:
    a:0 (ger) lags by OFFSET_S, a:1 (eng, the retained original) by
    DUAL_ENG_OFFSET_S.  Which track is correlated therefore decides the
    measured offset, which is what the correlation-track options control.
    """
    root = tmp_path_factory.mktemp("media_dual")
    n = int(DUR_S * SR)
    rng = np.random.default_rng(42)  # same background as the `media` fixture's file A
    shared = _shared_background(rng, n)
    t = np.arange(n) / SR

    ger = _delay(shared, OFFSET_S) + 0.08 * np.sin(2 * np.pi * 660 * t)
    eng = _delay(shared + 0.08 * np.sin(2 * np.pi * 440 * t), DUAL_ENG_OFFSET_S)

    wav_ger, wav_eng = root / "b_ger.wav", root / "b_eng.wav"
    _write_wav(wav_ger, ger)
    _write_wav(wav_eng, eng)
    srt = root / "b.srt"
    _write_srt(srt, "german")

    file_b = root / "fileB_dual.mkv"
    _mux(file_b, [(wav_ger, "ger"), (wav_eng, "eng")], srt, "ger")
    return {"a": media["a"], "b": file_b, "root": root}
