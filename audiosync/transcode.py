"""FFmpeg passes that physically resample tracks, used only when timestamps aren't enough.

Shifting a track is free: the muxer just rewrites its timestamps.  *Stretching*
one is not.  mkvmerge can scale timestamps too (``--sync TID:delay,num/den``),
and for subtitles that is a complete and lossless answer -- a subtitle event is
nothing but a timestamp pair.  For audio it is only half an answer: the
timestamps say "this block lasts 33.4 ms" while the block still contains
exactly 32 ms of samples, so the player has to paper over the difference
forever.  Fine for a few ms per hour, audible at PAL-speedup scale.

So for anything but a marginal ratio the audio is decoded, resampled to the new
length and re-encoded here, which is the only way to keep it sample-accurate.
Two ways to do it:

``resample``
    Play the samples at a different rate, exactly like the speed conversion
    that caused the drift.  Pitch moves with the speed -- which is what you
    want when undoing a PAL speedup, since it puts the dub back to the pitch it
    was recorded at.
``tempo``
    Time-stretch (WSOLA) and leave the pitch alone, for when the dub's pitch is
    already correct and only its length is off.

Video is left alone: the reference file defines the timeline, so its video is
copied untouched, and video taken from the *other* file is retimed by the muxer
without re-encoding.  ``--video-fps`` re-encodes anyway, for players that
insist on a constant, standard frame rate.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from fractions import Fraction

from .probe import Track
from .rates import format_rate

# How the non-reference audio is conformed to the reference timeline.
AUDIO_MODES = ("auto", "resample", "tempo", "timestamps")

# Below this ratio deviation, scaling timestamps is indistinguishable from
# resampling (under 0.2 s per hour), so `auto` leaves the audio untouched.
TIMESTAMP_ONLY_LIMIT = 5e-5

_DEFAULT_SAMPLE_RATE = 48000

# Codec names people know, mapped to the encoder ffmpeg actually wants.  Its
# built-in `opus` and `vorbis` encoders are experimental and refuse to run
# without -strict -2; the libraries are what every build ships.
_ENCODER_ALIASES = {
    "opus": "libopus",
    "vorbis": "libvorbis",
    "mp3": "libmp3lame",
}


class TranscodeError(RuntimeError):
    pass


@dataclass
class AudioStretch:
    """Everything needed to render one audio track at a different length."""

    source: str
    track: Track
    scale: float
    mode: str  # 'resample' or 'tempo'
    codec: str = "flac"
    bitrate: str | None = None

    @property
    def sample_rate(self) -> int:
        return self.track.sample_rate or _DEFAULT_SAMPLE_RATE

    @property
    def encoder(self) -> str:
        return _ENCODER_ALIASES.get(self.codec.lower(), self.codec)


def audio_filters(scale: float, mode: str, sample_rate: int) -> list[str]:
    """The ffmpeg filter chain that makes a track ``scale`` times longer.

    The leading ``aresample`` is the same one the analysis decodes through, so
    a container-level delay on the source track is turned into real leading
    silence here as well and the measured offset stays valid.
    """
    # first_pts=0 materializes container delay; async fills timestamp gaps.
    chain = ["aresample=async=1000:first_pts=0"]
    if scale == 1.0:
        return chain

    if mode == "tempo":
        # atempo takes the speed factor: longer output means playing slower.
        chain.append(f"atempo={1.0 / scale:.12g}")
        return chain

    # `resample`: reinterpret the samples at a lower rate, then land back on the
    # original rate.  asetrate only accepts an integer rate, and rounding it
    # would leave a few ms of drift per hour, so whatever the rounding costs is
    # paid back with a (near-unity) atempo.
    reinterpreted = int(round(sample_rate / scale))
    if reinterpreted < 1:
        raise TranscodeError(f"speed ratio {scale} is too extreme to resample")
    chain.append(f"asetrate={reinterpreted}")
    chain.append(f"aresample={sample_rate}")
    residual = (sample_rate / reinterpreted) / scale
    if abs(residual - 1.0) > 1e-9:
        chain.append(f"atempo={residual:.12g}")
    return chain


def build_audio_command(stretch: AudioStretch, out_path: str) -> list[str]:
    """ffmpeg command rendering one stretched audio track into its own file."""
    cmd = [
        "ffmpeg", "-nostdin", "-v", "warning", "-stats", "-y",
        "-i", stretch.source,
        "-map", f"0:a:{stretch.track.type_index}",
        "-vn", "-sn", "-dn",
        "-af", ",".join(audio_filters(stretch.scale, stretch.mode, stretch.sample_rate)),
        "-c:a", stretch.encoder,
    ]
    if stretch.bitrate:
        cmd += ["-b:a", stretch.bitrate]
    if stretch.track.language:
        cmd += ["-metadata:s:a:0", f"language={stretch.track.language}"]
    if stretch.track.title:
        cmd += ["-metadata:s:a:0", f"title={stretch.track.title}"]
    cmd.append(out_path)
    return cmd


@dataclass
class VideoConform:
    """A video track that has to be re-encoded to a fixed frame rate."""

    source: str
    track: Track
    fps: Fraction
    scale: float = 1.0  # speed ratio baked in while encoding (non-reference video)
    encoder: str = "libx264"
    crf: str | None = "18"
    preset: str | None = "medium"


def build_video_command(conform: VideoConform, out_path: str) -> list[str]:
    """ffmpeg command re-encoding one video track at a constant frame rate."""
    cmd = [
        "ffmpeg", "-nostdin", "-v", "warning", "-stats", "-y",
        "-i", conform.source,
        "-map", f"0:v:{conform.track.type_index}",
        "-an", "-sn", "-dn",
    ]
    if conform.scale != 1.0:
        cmd += ["-vf", f"setpts=PTS*{conform.scale:.12g}"]
    cmd += [
        "-r", f"{conform.fps.numerator}/{conform.fps.denominator}",
        "-fps_mode:v", "cfr",
        "-c:v", conform.encoder,
    ]
    if conform.crf:
        cmd += ["-crf", str(conform.crf)]
    if conform.preset:
        cmd += ["-preset", str(conform.preset)]
    if conform.track.language:
        cmd += ["-metadata:s:v:0", f"language={conform.track.language}"]
    cmd.append(out_path)
    return cmd


def describe_audio(stretch: AudioStretch) -> str:
    verb = "slowed" if stretch.scale > 1 else "sped up"
    how = ("resampled, pitch follows" if stretch.mode == "resample"
           else "time-stretched, pitch kept")
    return (
        f"{verb} by {abs(stretch.scale - 1.0) * 100:.4f}% ({how}, "
        f"re-encoded to {stretch.encoder})"
    )


def describe_video(conform: VideoConform) -> str:
    return f"re-encoded to {format_rate(conform.fps)} fps constant ({conform.encoder})"


def run(cmd: list[str], what: str) -> None:
    """Run an ffmpeg pass, letting its progress through to the terminal."""
    try:
        proc = subprocess.run(cmd)
    except FileNotFoundError:
        raise TranscodeError("ffmpeg not found; install FFmpeg and make sure it is on PATH")
    if proc.returncode != 0:
        raise TranscodeError(f"ffmpeg failed while {what} (exit status {proc.returncode})")


class Workspace:
    """Scratch directory for the intermediate files, removed on the way out.

    The stretched tracks can be large -- a lossless render of a 5.1 track for a
    long film runs to a couple of gigabytes -- so the location is worth being
    able to choose, and worth being able to keep when something looks wrong.
    """

    def __init__(self, directory: str | None = None, keep: bool = False):
        self._requested = directory
        self.keep = keep
        self.path: str | None = None

    def __enter__(self) -> Workspace:
        if self._requested:
            os.makedirs(self._requested, exist_ok=True)
        self.path = tempfile.mkdtemp(prefix="audiosync-", dir=self._requested or None)
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        if not self.path:
            return
        if exc_type is not None and os.listdir(self.path):
            # Something failed after tracks were rendered.  Re-encoding a
            # feature-length audio track costs minutes; throwing the result
            # away on the way out would make every retry pay for it again.
            print(f"note: the re-encoded tracks were kept in {self.path}",
                  file=sys.stderr)
            return
        if not self.keep:
            shutil.rmtree(self.path, ignore_errors=True)

    def file(self, name: str) -> str:
        if self.path is None:
            raise TranscodeError("workspace used outside of its context")
        return os.path.join(self.path, name)
