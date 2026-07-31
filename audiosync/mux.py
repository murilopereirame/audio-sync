"""Build and run the final mkvmerge (MKVToolNix) mux command.

The offset is measured elsewhere (see ``analysis.py`` and ``drift.py``); this
module only assembles the muxer command.  Merging is done with ``mkvmerge``
rather than ffmpeg because ffmpeg's ``-itsoffset`` + stream-copy path can
corrupt tracks taken from the shifted input (timestamps and codec priming get
mangled).  mkvmerge instead applies a clean per-track correction with
``--sync`` while remuxing, so every track — audio and subtitles alike — from
the non-reference file comes through intact.

``--sync TID:d,o/p`` retimes a track as ``t_out = t_src * (o/p) + d ms``: the
delay ``d`` fixes a constant offset, the factor ``o/p`` fixes a *drift*, i.e.
two files that run at slightly different speeds and therefore slide apart the
longer they play.  Both are applied while copying the stream data untouched,
so a 4 % PAL speed-up costs nothing but a remux.  Note that mkvmerge only
accepts a whole number of milliseconds for ``d``.

Only the tracks that were selected are copied; the reference file keeps its
attachments (fonts, cover art, chapters), while attachments/chapters from the
other file are dropped to avoid duplicates.  mkvmerge streams packets through,
so memory use stays flat regardless of file size.
"""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass, field

from .drift import Ratio
from .probe import Track

# mkvmerge only writes Matroska containers.
_MATROSKA_EXT = {".mkv", ".mka", ".mks", ".webm"}

# mkvmerge identification "type" -> ffmpeg-style stream specifier letter.
_MKV_TYPE_LETTER = {"video": "v", "audio": "a", "subtitles": "s"}


class MuxError(RuntimeError):
    pass


@dataclass
class OutputStream:
    input_index: int  # 0 = reference file, 1 = the other file
    track: Track

    @property
    def map_arg(self) -> str:
        return f"{self.input_index}:{self.track.selector}"


@dataclass
class Shift:
    """The correction applied to every track of the non-reference file.

    ``t_out = t_src * factor + delay`` — ``delay`` in seconds, ``factor`` a
    timestamp stretch that compensates a speed difference between the files.
    """

    delay: float = 0.0
    factor: Ratio = field(default_factory=lambda: Ratio(1.0, 1.0))

    def sync_value(self) -> str:
        """The right-hand side of ``--sync TID:``."""
        ms = _fmt_ms(self.delay * 1000.0)
        return ms if self.factor.is_unity else f"{ms},{self.factor.format()}"


def _identify(path: str) -> dict[tuple[str, int], int]:
    """Map (type_letter, type_index) -> mkvmerge track id for one file.

    mkvmerge assigns track ids in file order, the same order ffprobe reports
    streams, so counting per type reproduces ffmpeg's ``a:N`` / ``s:N`` indices.
    """
    cmd = ["mkvmerge", "-J", path]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, check=True)
    except FileNotFoundError:
        raise MuxError(
            "mkvmerge not found; install MKVToolNix and make sure it is on PATH"
        )
    except subprocess.CalledProcessError as exc:
        raise MuxError(f"mkvmerge could not identify {path!r}: {exc.stderr.strip()}")

    data = json.loads(out.stdout)
    mapping: dict[tuple[str, int], int] = {}
    per_type: dict[str, int] = {}
    for tr in data.get("tracks", []):
        letter = _MKV_TYPE_LETTER.get(tr.get("type", ""), "d")
        idx = per_type.get(letter, 0)
        per_type[letter] = idx + 1
        mapping[(letter, idx)] = tr["id"]
    return mapping


def _fmt_ms(ms: float) -> str:
    """Format a delay for --sync; mkvmerge only accepts whole milliseconds there."""
    return str(int(round(ms)))


def _file_options(
    input_index: int,
    kept: list[int],
    kept_by_type: dict[str, list[int]],
    shift: Shift,
    keep_attachments: bool,
) -> list[str]:
    """Per-file mkvmerge options: which tracks to keep and how to shift them."""
    opts: list[str] = []
    for letter, keep_flag, drop_flag in (
        ("v", "--video-tracks", "--no-video"),
        ("a", "--audio-tracks", "--no-audio"),
        ("s", "--subtitle-tracks", "--no-subtitles"),
    ):
        ids = kept_by_type.get(letter, [])
        if ids:
            opts += [keep_flag, ",".join(str(i) for i in ids)]
        else:
            opts += [drop_flag]

    if keep_attachments:
        # Keep the reference file's fonts/cover art; drop its data tracks only.
        opts += ["--no-buttons"]
    else:
        # Non-reference file: bring nothing but the selected tracks across.
        opts += ["--no-attachments", "--no-chapters", "--no-global-tags", "--no-buttons"]

    if input_index != 0:
        value = shift.sync_value()
        for tid in kept:
            opts += ["--sync", f"{tid}:{value}"]
    return opts


def build_command(
    ref_path: str,
    other_path: str,
    shift: Shift | float,
    streams: list[OutputStream],
    out_path: str,
    include_ref_attachments: bool = True,
) -> list[str]:
    ext = os.path.splitext(out_path)[1].lower()
    if ext not in _MATROSKA_EXT:
        raise MuxError(
            f"mkvmerge only writes Matroska containers; output {out_path!r} has "
            f"extension {ext or '(none)'}. Use a .mkv output file."
        )

    if not isinstance(shift, Shift):  # a plain offset in seconds still works
        shift = Shift(delay=shift)
    id_maps = {0: _identify(ref_path), 1: _identify(other_path)}
    paths = {0: ref_path, 1: other_path}

    # Resolve each selected stream to its mkvmerge track id, preserving order.
    resolved: list[tuple[int, int, Track]] = []  # (input_index, mkv_id, track)
    for s in streams:
        key = (s.track.type, s.track.type_index)
        try:
            mkv_id = id_maps[s.input_index][key]
        except KeyError:
            raise MuxError(
                f"mkvmerge did not report a {s.track.type!r} track #{s.track.type_index} "
                f"in {paths[s.input_index]!r}"
            )
        resolved.append((s.input_index, mkv_id, s.track))

    cmd = ["mkvmerge", "-o", out_path]
    for input_index in (0, 1):
        entries = [r for r in resolved if r[0] == input_index]
        if not entries:
            continue
        kept = [mkv_id for _, mkv_id, _ in entries]
        kept_by_type: dict[str, list[int]] = {}
        for _, mkv_id, track in entries:
            kept_by_type.setdefault(track.type, []).append(mkv_id)
        keep_attachments = input_index == 0 and include_ref_attachments
        cmd += _file_options(input_index, kept, kept_by_type, shift, keep_attachments)
        cmd.append(paths[input_index])

    # Force the output track order to match the requested selection order.
    order = ",".join(f"{input_index}:{mkv_id}" for input_index, mkv_id, _ in resolved)
    cmd += ["--track-order", order]
    return cmd


def run(cmd: list[str]) -> None:
    try:
        proc = subprocess.run(cmd)
    except FileNotFoundError:
        raise MuxError(
            "mkvmerge not found; install MKVToolNix and make sure it is on PATH"
        )
    # mkvmerge exit codes: 0 = success, 1 = warnings (output still written),
    # 2 = error.
    if proc.returncode >= 2:
        raise MuxError(f"mkvmerge exited with status {proc.returncode}")
