"""Build small test fixtures: two videos of the "same content" with a known offset.

File A and file B share a background track (a non-repeating sequence of noise
bursts, so the envelope correlation has a single sharp peak) but carry
different foreground tones, mimicking two different-language dubs.  File B's
audio is the shared track delayed by OFFSET_S.

The `media_drift` fixture goes further and mimics a PAL speedup: file B holds
the same material *played faster*, at 25 fps against file A's 24, so no single
delay can keep them together.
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

# --- the different-frame-rate ("PAL speedup") fixture ---
DRIFT_DUR_S = 120.0
DRIFT_RATIO = Fraction(25, 24)  # reference time = RATIO * file B time
DRIFT_DELAY_S = 1.2  # file B's content also starts this late, in B's own timeline
DRIFT_OFFSET_S = -float(DRIFT_RATIO) * DRIFT_DELAY_S  # what `sync` should measure
DRIFT_SUB_TIMES = (8.0, 60.0, 112.0)  # subtitle cues, in file A's timeline

# --- the `compare` fixtures: two same-language tracks that are either the
# same dub twice, or two genuinely different dubs ---
COMPARE_DUR_S = 30.0
COMPARE_OFFSET_S = 0.5  # file B lags file A by this much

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


def _write_srt_at(path: Path, times: list[float], label: str) -> None:
    """An .srt with a two-second cue starting at each of `times`."""

    def stamp(value: float) -> str:
        hours, rest = divmod(value, 3600)
        minutes, seconds = divmod(rest, 60)
        return f"{int(hours):02d}:{int(minutes):02d}:{seconds:06.3f}".replace(".", ",")

    blocks = [
        f"{i}\n{stamp(t)} --> {stamp(t + 2.0)}\n{label} line {i}\n"
        for i, t in enumerate(times, start=1)
    ]
    path.write_text("\n".join(blocks))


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


@pytest.fixture(scope="session")
def media_drift(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """Two releases of the same material running at different speeds.

    File A is 24 fps and holds the material at its natural speed.  File B is
    the same material issued at 25 fps -- every event happens 4 % earlier than
    on A -- and starts DRIFT_DELAY_S late on top of that.  Its subtitles follow
    its own timeline, exactly as a real PAL release's would.

    A constant delay cannot align these two: whatever value lines up the
    opening lines up nothing else.
    """
    if not _HAVE_FFMPEG:
        pytest.skip("ffmpeg/ffprobe not installed")
    root = tmp_path_factory.mktemp("media_drift")
    n = int(DRIFT_DUR_S * SR)
    rng = np.random.default_rng(2024)
    shared = _shared_background(rng, n)
    t = np.arange(n) / SR

    # Content at file B's time u is file A's content at (u - delay) * ratio.
    source_times = (t - DRIFT_DELAY_S) * float(DRIFT_RATIO)
    sped_up = np.interp(source_times, t, shared, left=0.0, right=0.0)

    audio_a = shared + 0.08 * np.sin(2 * np.pi * 440 * t)
    audio_b = sped_up + 0.08 * np.sin(2 * np.pi * 660 * t)

    wav_a, wav_b = root / "a.wav", root / "b.wav"
    _write_wav(wav_a, audio_a)
    _write_wav(wav_b, audio_b)

    srt_a, srt_b = root / "a.srt", root / "b.srt"
    _write_srt_at(srt_a, list(DRIFT_SUB_TIMES), "english")
    _write_srt_at(
        srt_b,
        [time / float(DRIFT_RATIO) + DRIFT_DELAY_S for time in DRIFT_SUB_TIMES],
        "german",
    )

    file_a, file_b = root / "fileA_24.mkv", root / "fileB_25.mkv"
    _mux(file_a, [(wav_a, "eng")], srt_a, "eng", duration=DRIFT_DUR_S, fps="24")
    _mux(file_b, [(wav_b, "ger")], srt_b, "ger", duration=DRIFT_DUR_S, fps="25")
    return {"a": file_a, "b": file_b, "root": root}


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


def _compare_media(
    tmp_path_factory: pytest.TempPathFactory, name: str, same_dub: bool
) -> dict[str, Path]:
    """Two 'por' tracks: a shared, bursty background (music/SFX stand-in,
    driving the envelope alignment the same way `media`'s does) plus a
    continuous white-noise foreground (dialogue stand-in) that is identical
    on both sides when `same_dub`, independent otherwise.

    The dialogue analogue is deliberately *continuous* rather than bursty: a
    flat RMS envelope barely perturbs the envelope-based alignment (matching
    `sync`'s premise that dialogue doesn't move the loudness contour much),
    while still carrying real, tell-apart-able raw-waveform content for
    `compare` to work with.
    """
    root = tmp_path_factory.mktemp(name)
    n = int(COMPARE_DUR_S * SR)
    rng = np.random.default_rng(123)
    bed = _shared_background(rng, n)

    dialogue_a = 0.2 * np.random.default_rng(501).standard_normal(n)
    dialogue_b = dialogue_a if same_dub else 0.2 * np.random.default_rng(502).standard_normal(n)

    audio_a = bed + dialogue_a
    audio_b = _delay(bed, COMPARE_OFFSET_S) + _delay(dialogue_b, COMPARE_OFFSET_S)

    wav_a, wav_b = root / "a.wav", root / "b.wav"
    _write_wav(wav_a, audio_a)
    _write_wav(wav_b, audio_b)
    srt_a, srt_b = root / "a.srt", root / "b.srt"
    _write_srt(srt_a, "a")
    _write_srt(srt_b, "b")

    file_a, file_b = root / "fileA.mkv", root / "fileB.mkv"
    _mux(file_a, [(wav_a, "por")], srt_a, "por", duration=COMPARE_DUR_S)
    _mux(file_b, [(wav_b, "por")], srt_b, "por", duration=COMPARE_DUR_S)
    return {"a": file_a, "b": file_b, "root": root}


@pytest.fixture(scope="session")
def media_compare_same_dub(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """Two releases carrying the *same* dub: identical dialogue, just delayed."""
    if not _HAVE_FFMPEG:
        pytest.skip("ffmpeg/ffprobe not installed")
    return _compare_media(tmp_path_factory, "media_compare_same", same_dub=True)


@pytest.fixture(scope="session")
def media_compare_different_dubs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """Two genuinely different dubs: independent dialogue over a shared, quiet bed."""
    if not _HAVE_FFMPEG:
        pytest.skip("ffmpeg/ffprobe not installed")
    return _compare_media(tmp_path_factory, "media_compare_diff", same_dub=False)
