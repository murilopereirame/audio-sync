"""Build and run the final mkvmerge (MKVToolNix) mux command.

The offset is measured elsewhere (see ``analysis.py``); this module only
assembles the muxer command.  Merging is done with ``mkvmerge`` rather than
ffmpeg because ffmpeg's ``-itsoffset`` + stream-copy path can corrupt tracks
taken from the shifted input (timestamps and codec priming get mangled).
mkvmerge instead applies a clean per-track delay with ``--sync`` while
remuxing, so every track — audio and subtitles alike — from the non-reference
file comes through intact and shifted by the measured amount.

``--sync`` does double duty: ``--sync TID:delay,num/den`` rewrites each
timestamp as ``t * num/den + delay``, which is exactly the affine relation
between two releases running at different speeds.  Subtitles are conformed
this way outright — their start *and* duration scale, and nothing is lost.
Audio usually arrives here already resampled to the right length (see
``transcode.py``), as an extra input file, and then only needs the delay.

Only the tracks that were selected are copied; the reference file keeps its
attachments (fonts, cover art, chapters), while attachments/chapters from the
other file are dropped to avoid duplicates.  mkvmerge streams packets through,
so memory use stays flat regardless of file size.
"""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass
from fractions import Fraction

from .probe import Track

# mkvmerge only writes Matroska containers.
_MATROSKA_EXT = {".mkv", ".mka", ".mks", ".webm"}

# mkvmerge identification "type" -> ffmpeg-style stream specifier letter.
_MKV_TYPE_LETTER = {"video": "v", "audio": "a", "subtitles": "s"}


class MuxError(RuntimeError):
    pass


@dataclass
class MuxInput:
    """One source file handed to mkvmerge."""

    path: str
    keep_attachments: bool = False  # fonts, cover art, chapters and global tags
    # Track ids, when the file's layout is known without asking mkvmerge.  The
    # files this tool renders itself hold exactly one track, and they do not
    # exist yet while the command is being built (or at all, on a dry run).
    track_ids: dict[tuple[str, int], int] | None = None


@dataclass
class OutputStream:
    """One track of the output: where it comes from and how it is retimed."""

    input_index: int  # index into the MuxInput list
    track: Track  # the original track: type, language, title
    source_type_index: int | None = None  # position inside its input, when it differs
    delay_ms: float = 0.0
    drift: Fraction | float | None = None  # timestamp stretch factor; None/1 = none
    set_metadata: bool = False  # re-declare language/title (for re-encoded tracks)

    @property
    def source_key(self) -> tuple[str, int]:
        index = self.track.type_index if self.source_type_index is None else self.source_type_index
        return self.track.type, index

    @property
    def map_arg(self) -> str:
        letter, index = self.source_key
        return f"{self.input_index}:{letter}:{index}"

    @property
    def is_retimed(self) -> bool:
        return bool(self.delay_ms) or _drift_factor(self.drift) != 1.0


def _drift_factor(drift: Fraction | float | None) -> float:
    return 1.0 if drift is None else float(drift)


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
    """Format a delay for --sync, which takes a whole number of milliseconds.

    mkvmerge rejects a fractional displacement outright ("Invalid sync option"),
    and nothing is lost by rounding: Matroska's default timestamp scale is
    1 ms, so that is the finest delay the container can express anyway.  The
    stretch factor beside it is a different matter — that one takes floats.
    """
    return str(int(round(ms)))


def _fmt_drift(drift: Fraction | float) -> str:
    """Format a stretch factor as mkvmerge's 'o/p'.

    Exact ratios stay exact: a release converted with 25/24 is conformed with
    25/24, not with 1.0416667, and never accumulates a rounding error.
    """
    if isinstance(drift, Fraction):
        return f"{drift.numerator}/{drift.denominator}"
    return f"{drift:.12g}"


def _sync_arg(track_id: int, delay_ms: float, drift: Fraction | float | None) -> str:
    factor = _drift_factor(drift)
    if factor == 1.0:
        return f"{track_id}:{_fmt_ms(delay_ms)}"
    return f"{track_id}:{_fmt_ms(delay_ms)},{_fmt_drift(drift)}"


def _file_options(
    entries: list[tuple[int, OutputStream]],
    keep_attachments: bool,
) -> list[str]:
    """Per-file mkvmerge options: which tracks to keep and how to retime them."""
    kept_by_type: dict[str, list[int]] = {}
    for track_id, stream in entries:
        kept_by_type.setdefault(stream.track.type, []).append(track_id)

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
        # Keep this file's fonts/cover art; drop its data tracks only.
        opts += ["--no-buttons"]
    else:
        # Bring nothing but the selected tracks across.
        opts += ["--no-attachments", "--no-chapters", "--no-global-tags", "--no-buttons"]

    for track_id, stream in entries:
        if stream.is_retimed:
            opts += ["--sync", _sync_arg(track_id, stream.delay_ms, stream.drift)]
        if stream.set_metadata:
            if stream.track.language:
                opts += ["--language", f"{track_id}:{stream.track.language}"]
            if stream.track.title:
                opts += ["--track-name", f"{track_id}:{stream.track.title}"]
    return opts


def build_command(
    inputs: list[MuxInput],
    streams: list[OutputStream],
    out_path: str,
) -> list[str]:
    """Assemble the mkvmerge call that writes ``out_path``.

    ``streams`` is in output order; mkvmerge is told that order explicitly, so
    it survives the regrouping the command line needs (all options for one
    input file have to sit together, before that file's name).
    """
    ext = os.path.splitext(out_path)[1].lower()
    if ext not in _MATROSKA_EXT:
        raise MuxError(
            f"mkvmerge only writes Matroska containers; output {out_path!r} has "
            f"extension {ext or '(none)'}. Use a .mkv output file."
        )
    if not streams:
        raise MuxError("no tracks selected for the output")

    id_maps = {
        index: item.track_ids if item.track_ids is not None else _identify(item.path)
        for index, item in enumerate(inputs)
    }

    # Resolve each selected stream to its mkvmerge track id, preserving order.
    resolved: list[tuple[int, OutputStream]] = []  # (mkv_id, stream)
    for stream in streams:
        letter, type_index = stream.source_key
        try:
            mkv_id = id_maps[stream.input_index][(letter, type_index)]
        except KeyError:
            raise MuxError(
                f"mkvmerge did not report a {letter!r} track #{type_index} "
                f"in {inputs[stream.input_index].path!r}"
            )
        resolved.append((mkv_id, stream))

    cmd = ["mkvmerge", "-o", out_path]
    for index, item in enumerate(inputs):
        entries = [(mkv_id, s) for mkv_id, s in resolved if s.input_index == index]
        if not entries:
            continue
        cmd += _file_options(entries, item.keep_attachments)
        cmd.append(item.path)

    order = ",".join(f"{s.input_index}:{mkv_id}" for mkv_id, s in resolved)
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
