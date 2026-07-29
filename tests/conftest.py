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
from pathlib import Path

import numpy as np
import pytest

SR = 8000
DUR_S = 25.0
OFFSET_S = 1.7  # file B lags file A by this much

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


def _mux(video_out: Path, audio_wav: Path, srt: Path, lang: str) -> None:
    cmd = [
        "ffmpeg", "-nostdin", "-v", "error", "-y",
        "-f", "lavfi", "-i", f"testsrc2=duration={DUR_S}:size=160x120:rate=10",
        "-i", str(audio_wav),
        "-i", str(srt),
        "-map", "0:v", "-map", "1:a", "-map", "2:s",
        "-c:v", "mpeg4", "-q:v", "10",
        "-c:a", "flac",
        "-c:s", "srt",
        "-metadata:s:a:0", f"language={lang}",
        "-metadata:s:s:0", f"language={lang}",
        str(video_out),
    ]
    subprocess.run(cmd, check=True)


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
    d = int(OFFSET_S * SR)
    delayed = np.concatenate([np.zeros(d), shared[: n - d]])
    audio_b = delayed + 0.08 * np.sin(2 * np.pi * 660 * t)

    wav_a, wav_b = root / "a.wav", root / "b.wav"
    _write_wav(wav_a, audio_a)
    _write_wav(wav_b, audio_b)
    srt_a, srt_b = root / "a.srt", root / "b.srt"
    _write_srt(srt_a, "english")
    _write_srt(srt_b, "german")

    file_a, file_b = root / "fileA.mkv", root / "fileB.mkv"
    _mux(file_a, wav_a, srt_a, "eng")
    _mux(file_b, wav_b, srt_b, "ger")
    return {"a": file_a, "b": file_b, "root": root}
