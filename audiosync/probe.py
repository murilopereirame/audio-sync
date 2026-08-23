"""ffprobe wrappers: discover streams and durations without decoding anything."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, field
from fractions import Fraction

from .rates import format_rate

# ffprobe codec_type -> ffmpeg stream specifier letter
_TYPE_LETTER = {
    "video": "v",
    "audio": "a",
    "subtitle": "s",
    "attachment": "t",
    "data": "d",
}


class ProbeError(RuntimeError):
    pass


def _frame_rate(stream: dict) -> Fraction | None:
    """Frame rate of a video stream, preferring the averaged one.

    ``avg_frame_rate`` is frames/duration and therefore describes how fast the
    material actually plays; ``r_frame_rate`` is the smallest rate that can
    express every timestamp, which for telecined or variable-rate video is a
    multiple of the real one.  Both are '0/0' for streams that have neither.
    """
    for key in ("avg_frame_rate", "r_frame_rate"):
        text = stream.get(key) or ""
        try:
            num, _, den = text.partition("/")
            rate = Fraction(int(num), int(den or 1))
        except (ValueError, ZeroDivisionError):
            continue
        if rate > 0:
            return rate
    return None


@dataclass
class Track:
    index: int  # absolute stream index in the file
    type: str  # 'v', 'a', 's', 't', 'd'
    type_index: int  # index among streams of the same type (ffmpeg a:N style)
    codec: str = ""
    language: str = ""
    title: str = ""
    channels: int | None = None
    sample_rate: int | None = None
    frame_rate: Fraction | None = None  # video only

    @property
    def selector(self) -> str:
        return f"{self.type}:{self.type_index}"

    def describe(self) -> str:
        bits = [self.codec or "?"]
        if self.language:
            bits.append(self.language)
        if self.channels:
            bits.append(f"{self.channels}ch")
        if self.frame_rate:
            bits.append(f"{format_rate(self.frame_rate)}fps")
        if self.title:
            bits.append(repr(self.title))
        return " ".join(bits)


@dataclass
class MediaInfo:
    path: str
    duration: float | None
    tracks: list[Track] = field(default_factory=list)

    def of_type(self, type_letter: str) -> list[Track]:
        return [t for t in self.tracks if t.type == type_letter]

    @property
    def audio(self) -> list[Track]:
        return self.of_type("a")

    @property
    def video(self) -> list[Track]:
        return self.of_type("v")

    @property
    def subtitles(self) -> list[Track]:
        return self.of_type("s")

    @property
    def frame_rate(self) -> Fraction | None:
        """Frame rate of the first video track, if the file has one."""
        for track in self.video:
            if track.frame_rate:
                return track.frame_rate
        return None


def probe(path: str) -> MediaInfo:
    """Read stream layout and duration of a media file via ffprobe."""
    cmd = [
        "ffprobe",
        "-v", "error",
        "-print_format", "json",
        "-show_streams",
        "-show_format",
        path,
    ]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, check=True)
    except FileNotFoundError:
        raise ProbeError("ffprobe not found; install FFmpeg and make sure it is on PATH")
    except subprocess.CalledProcessError as exc:
        raise ProbeError(f"ffprobe failed for {path!r}: {exc.stderr.strip()}")

    data = json.loads(out.stdout)
    info = MediaInfo(path=path, duration=None)

    fmt = data.get("format", {})
    if fmt.get("duration"):
        try:
            info.duration = float(fmt["duration"])
        except ValueError:
            pass

    per_type_counts: dict[str, int] = {}
    for stream in data.get("streams", []):
        letter = _TYPE_LETTER.get(stream.get("codec_type", ""), "d")
        type_index = per_type_counts.get(letter, 0)
        per_type_counts[letter] = type_index + 1
        tags = stream.get("tags", {}) or {}
        track = Track(
            index=stream["index"],
            type=letter,
            type_index=type_index,
            codec=stream.get("codec_name", ""),
            language=tags.get("language", "") or tags.get("LANGUAGE", ""),
            title=tags.get("title", ""),
            channels=stream.get("channels"),
            sample_rate=int(stream["sample_rate"]) if stream.get("sample_rate") else None,
            frame_rate=_frame_rate(stream) if letter == "v" else None,
        )
        info.tracks.append(track)
    return info


def resolve_audio_track(info: MediaInfo, spec: str | None) -> Track:
    """Resolve an audio track spec: per-type index ('0', '1', ...) or language code ('eng')."""
    audio = info.audio
    if not audio:
        raise ProbeError(f"{info.path!r} has no audio tracks")
    if spec is None or spec == "":
        return audio[0]
    if spec.isdigit():
        idx = int(spec)
        if idx >= len(audio):
            raise ProbeError(
                f"{info.path!r} has {len(audio)} audio track(s); a:{idx} does not exist"
            )
        return audio[idx]
    matches = [t for t in audio if t.language.lower() == spec.lower()]
    if not matches:
        available = ", ".join(t.language or "und" for t in audio)
        raise ProbeError(
            f"no audio track with language {spec!r} in {info.path!r} (available: {available})"
        )
    return matches[0]
