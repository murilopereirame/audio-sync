"""Build and run the final ffmpeg mux command.

All streams are stream-copied (no re-encoding); the non-reference input gets
an -itsoffset so every track taken from it — audio and subtitles alike — is
shifted by the measured amount.  ffmpeg streams packets through, so memory
use stays flat regardless of file size.
"""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass

from .probe import Track

_MOV_LIKE = {".mp4", ".m4v", ".mov"}


class MuxError(RuntimeError):
    pass


@dataclass
class OutputStream:
    input_index: int  # 0 = reference file, 1 = the other file
    track: Track

    @property
    def map_arg(self) -> str:
        return f"{self.input_index}:{self.track.selector}"


def build_command(
    ref_path: str,
    other_path: str,
    offset: float,
    streams: list[OutputStream],
    out_path: str,
    include_ref_attachments: bool = True,
) -> list[str]:
    ext = os.path.splitext(out_path)[1].lower()
    cmd = [
        "ffmpeg", "-nostdin", "-y", "-v", "warning", "-stats",
        "-i", ref_path,
        "-itsoffset", f"{offset:.6f}",
        "-i", other_path,
    ]
    for s in streams:
        cmd += ["-map", s.map_arg]
    if include_ref_attachments and ext == ".mkv":
        cmd += ["-map", "0:t?"]  # carry fonts etc. from the reference file
    cmd += ["-c", "copy"]
    if ext in _MOV_LIKE and any(s.track.type == "s" for s in streams):
        cmd += ["-c:s", "mov_text"]  # mp4 cannot store srt/ass as-is
    cmd += ["-avoid_negative_ts", "make_zero", out_path]
    return cmd


def run(cmd: list[str]) -> None:
    try:
        proc = subprocess.run(cmd)
    except FileNotFoundError:
        raise MuxError("ffmpeg not found; install FFmpeg and make sure it is on PATH")
    if proc.returncode != 0:
        raise MuxError(f"ffmpeg exited with status {proc.returncode}")
