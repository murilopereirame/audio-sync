"""Command line interface for audio-sync."""

from __future__ import annotations

import argparse
import shlex
import sys
from dataclasses import dataclass

from . import __version__
from .analysis import AnalysisError, extract_envelope, find_offset, refine_offset
from .mux import MuxError, OutputStream, build_command, run
from .probe import MediaInfo, ProbeError, Track, probe, resolve_audio_track

_TYPE_NAMES = {"v": "video", "a": "audio", "s": "subtitle", "t": "attachment", "d": "data"}

# Language tags that carry no information about what is actually spoken.
_UNKNOWN_LANGUAGES = {"und", "unknown", "zxx", "mis", "mul"}


def _print_tracks(info: MediaInfo) -> None:
    print(f"{info.path}")
    if info.duration:
        print(f"  duration: {info.duration:.3f} s")
    for t in info.tracks:
        name = _TYPE_NAMES.get(t.type, t.type)
        print(f"  [{t.selector}] {name:<10} {t.describe()}")


def cmd_tracks(args: argparse.Namespace) -> int:
    infos = [probe(path) for path in args.files]
    for info in infos:
        _print_tracks(info)
    if len(infos) == 2:
        shared = shared_audio_languages(infos[0], infos[1])
        if shared:
            langs = ", ".join(shared)
            print(f"\nAudio languages present in both files: {langs}")
            print(f"  sync ... --sync-track {shared[0]}  correlates those two tracks "
                  "(same language on both sides gives the most reliable offset)")
    return 0


# ---------------------------------------------------------------------------
# Track selection


def _parse_spec(item: str) -> tuple[str, str, str | None]:
    """Parse 'FILE:TYPE[:SEL]' where FILE is a/b, TYPE is v/a/s, SEL an index or language."""
    parts = item.strip().lower().split(":")
    if len(parts) not in (2, 3) or parts[0] not in ("a", "b") or parts[1] not in ("v", "a", "s"):
        raise SystemExit(
            f"error: bad track spec {item!r}; expected FILE:TYPE[:SEL], "
            "e.g. 'b:a:0', 'a:s', 'b:a:jpn' (FILE is a/b, TYPE is v/a/s)"
        )
    return parts[0], parts[1], parts[2] if len(parts) == 3 else None


def _resolve_spec(item: str, infos: dict[str, MediaInfo]) -> list[tuple[str, Track]]:
    file_key, type_letter, sel = _parse_spec(item)
    tracks = infos[file_key].of_type(type_letter)
    if sel is None:
        matched = tracks
    elif sel.isdigit():
        idx = int(sel)
        matched = [t for t in tracks if t.type_index == idx]
    else:
        matched = [t for t in tracks if t.language.lower() == sel]
    if not matched:
        raise SystemExit(
            f"error: track spec {item!r} matched nothing in file "
            f"{file_key.upper()} ({infos[file_key].path})"
        )
    return [(file_key, t) for t in matched]


def _select_tracks(
    args: argparse.Namespace, infos: dict[str, MediaInfo], ref_key: str
) -> list[tuple[str, Track]]:
    """Return the (file_key, track) pairs to include, in output order."""
    other_key = "b" if ref_key == "a" else "a"

    # Defaults: video from the reference file, all audio and subtitles from both.
    defaults: list[tuple[str, Track]] = []
    defaults += [(ref_key, t) for t in infos[ref_key].video]
    for key in (ref_key, other_key):
        defaults += [(key, t) for t in infos[key].audio]
    for key in (ref_key, other_key):
        defaults += [(key, t) for t in infos[key].subtitles]

    if args.keep:
        selected: list[tuple[str, Track]] = []
        for item in args.keep.split(","):
            for pair in _resolve_spec(item, infos):
                if pair not in selected:
                    selected.append(pair)
        # keep output tidy: video, then audio, then subtitles
        order = {"v": 0, "a": 1, "s": 2}
        selected.sort(key=lambda p: order.get(p[1].type, 3))
        return selected

    if args.discard:
        dropped: list[tuple[str, Track]] = []
        for item in args.discard.split(","):
            dropped += _resolve_spec(item, infos)
        return [p for p in defaults if p not in dropped]

    return defaults


# ---------------------------------------------------------------------------
# Correlation tracks
#
# The offset is measured between one audio track of each file.  Cross-language
# correlation works, but when both files happen to carry the *same* language --
# e.g. a foreign release that kept the original audio alongside its dub -- that
# pair lines up on dialogue too, not just on music and effects, so the peak is
# far sharper.  Hence: a selector per file, and automatic pairing by language.


def _language_of(track: Track) -> str | None:
    """The track's language tag, or None when it is missing or meaningless."""
    lang = track.language.strip().lower()
    return lang if lang and lang not in _UNKNOWN_LANGUAGES else None


def shared_audio_languages(first: MediaInfo, second: MediaInfo) -> list[str]:
    """Audio languages present in both files, in the first file's track order."""
    second_langs = {lang for lang in map(_language_of, second.audio) if lang}
    shared: list[str] = []
    for track in first.audio:
        lang = _language_of(track)
        if lang and lang in second_langs and lang not in shared:
            shared.append(lang)
    return shared


@dataclass
class CorrelationPair:
    tracks: dict[str, Track]  # keyed by file: 'a' and 'b'
    matched_language: str | None = None  # language auto-matched across the files


def choose_correlation_tracks(
    infos: dict[str, MediaInfo], ref_key: str, selectors: dict[str, str | None]
) -> CorrelationPair:
    """Pick the audio track of each file to correlate.

    An explicit selector always wins.  Whatever is left unspecified is matched
    by language against the other side when possible (both sides unspecified:
    the first language the two files have in common, in reference-file order),
    and otherwise falls back to that file's first audio track.
    """
    other_key = "b" if ref_key == "a" else "a"
    chosen: dict[str, Track | None] = {
        key: (resolve_audio_track(infos[key], selectors[key]) if selectors[key] else None)
        for key in ("a", "b")
    }
    matched: str | None = None

    if chosen["a"] is None and chosen["b"] is None:
        shared = shared_audio_languages(infos[ref_key], infos[other_key])
        if shared:
            matched = shared[0]
            chosen = {key: resolve_audio_track(infos[key], matched) for key in ("a", "b")}
    else:
        # One side was given: take the same language on the other side if it exists.
        for key, mate in (("a", "b"), ("b", "a")):
            if chosen[key] is not None or chosen[mate] is None:
                continue
            lang = _language_of(chosen[mate])
            if lang and any(_language_of(t) == lang for t in infos[key].audio):
                matched = lang
                chosen[key] = resolve_audio_track(infos[key], lang)

    for key in ("a", "b"):
        if chosen[key] is None:
            chosen[key] = resolve_audio_track(infos[key], None)  # first audio track
    return CorrelationPair(tracks={"a": chosen["a"], "b": chosen["b"]}, matched_language=matched)


def _correlation_selectors(args: argparse.Namespace, ref_key: str) -> dict[str, str | None]:
    """Fold --track-a/--track-b, --sync-track and the legacy options into one selector per file."""
    selectors: dict[str, str | None] = {"a": args.track_a, "b": args.track_b}
    origin = {key: f"--track-{key}" for key in ("a", "b") if selectors[key] is not None}
    other_key = "b" if ref_key == "a" else "a"

    for key, value, option in (
        (ref_key, args.ref_track, "--ref-track"),
        (other_key, args.other_track, "--other-track"),
    ):
        if value is None:
            continue
        if key in origin:
            raise SystemExit(
                f"error: {option} and {origin[key]} both set the correlation track of file "
                f"{key.upper()}; use only one"
            )
        print(f"note: {option} is a deprecated alias for --track-{key}", file=sys.stderr)
        selectors[key] = value
        origin[key] = option

    if args.sync_track is not None:
        for key in ("a", "b"):
            if key in origin:
                raise SystemExit(
                    "error: --sync-track sets the correlation track of both files; it cannot "
                    f"be combined with {origin[key]}"
                )
        selectors = {"a": args.sync_track, "b": args.sync_track}
    return selectors


# ---------------------------------------------------------------------------
# sync command


def cmd_sync(args: argparse.Namespace) -> int:
    if args.keep and args.discard:
        raise SystemExit("error: --keep and --discard are mutually exclusive")

    infos = {"a": probe(args.file_a), "b": probe(args.file_b)}
    ref_key = args.reference
    other_key = "b" if ref_key == "a" else "a"
    ref, other = infos[ref_key], infos[other_key]

    pair = choose_correlation_tracks(infos, ref_key, _correlation_selectors(args, ref_key))
    ref_track, other_track = pair.tracks[ref_key], pair.tracks[other_key]

    print(f"Reference: file {ref_key.upper()} = {ref.path}  (audio {ref_track.selector},"
          f" {ref_track.describe()})")
    print(f"Other:     file {other_key.upper()} = {other.path}  (audio {other_track.selector},"
          f" {other_track.describe()})")

    corr_lang = _language_of(ref_track)
    if pair.matched_language:
        print(f"Correlating the {pair.matched_language!r} audio of both files "
              "(auto-matched; same-language tracks give the sharpest peak).")
    elif corr_lang and corr_lang == _language_of(other_track):
        print(f"Correlating the {corr_lang!r} audio of both files.")

    # ---- determine offset ------------------------------------------------
    if args.offset_ms is not None:
        offset = args.offset_ms / 1000.0
        print(f"Using manual offset: {args.offset_ms:+.1f} ms")
    else:
        scan = args.scan_seconds if args.scan_seconds > 0 else None
        scan_note = f"first {scan:.0f} s" if scan else "entire file"
        hop_s = args.hop_ms / 1000.0
        print(f"Analyzing loudness envelopes ({scan_note}, {args.hop_ms:g} ms resolution)...")
        env_ref = extract_envelope(
            ref.path, ref_track.type_index, args.sample_rate, args.hop_ms, duration=scan
        )
        env_other = extract_envelope(
            other.path, other_track.type_index, args.sample_rate, args.hop_ms, duration=scan
        )
        result = find_offset(env_ref, env_other, hop_s, max_lag_s=args.max_offset)
        offset = result.offset
        print(f"Coarse offset: {offset * 1000:+.1f} ms "
              f"(score {result.score:.2f}, peak ratio {result.peak_ratio:.2f})")
        if result.score < 0.25 or result.peak_ratio < 1.2:
            print("warning: correlation peak is weak; the detected offset may be wrong. "
                  "Consider a longer --scan-seconds, different tracks, or --offset-ms.",
                  file=sys.stderr)
            unused = [
                lang for lang in shared_audio_languages(ref, other)
                if lang != _language_of(ref_track) or lang != _language_of(other_track)
            ]
            if unused:
                print(f"hint: both files carry {unused[0]!r} audio; "
                      f"--sync-track {unused[0]} correlates that pair, which usually "
                      "matches much more sharply.", file=sys.stderr)

        if not args.no_refine:
            refined = refine_offset(
                ref.path, ref_track.type_index,
                other.path, other_track.type_index,
                offset, ref.duration, other.duration,
                sample_rate=args.sample_rate,
            )
            if refined is not None:
                print(f"Refined offset: {refined * 1000:+.1f} ms (1 ms resolution pass)")
                offset = refined
            else:
                print("Refinement inconclusive; keeping the coarse offset.")

    direction = "delayed" if offset >= 0 else "advanced"
    print(f"\nAll tracks taken from file {other_key.upper()} will be {direction} "
          f"by {abs(offset) * 1000:.1f} ms.\n")

    # ---- select tracks and mux ------------------------------------------
    selection = _select_tracks(args, infos, ref_key)
    streams = [
        OutputStream(input_index=0 if key == ref_key else 1, track=track)
        for key, track in selection
    ]
    if not streams:
        raise SystemExit("error: no tracks selected for the output")

    print("Output layout:")
    for i, (key, t) in enumerate(selection):
        shift = f"{offset * 1000:+.1f} ms" if key == other_key else "reference"
        print(f"  #{i}: {_TYPE_NAMES.get(t.type, t.type):<8} from {key.upper()} "
              f"[{t.selector}] {t.describe():<30} ({shift})")

    cmd = build_command(ref.path, other.path, offset, streams, args.output)
    print(f"\nmkvmerge command:\n  {shlex.join(cmd)}\n")
    if args.dry_run:
        print("Dry run: not writing the output file.")
        return 0
    run(cmd)
    print(f"Done: {args.output}")
    return 0


# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="audio-sync",
        description="Synchronize audio and subtitle tracks between two versions of the "
                    "same video by cross-correlating their audio.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_tracks = sub.add_parser("tracks", help="list the tracks of one or more media files")
    p_tracks.add_argument("files", nargs="+", help="media file(s) to inspect")
    p_tracks.set_defaults(func=cmd_tracks)

    p_sync = sub.add_parser(
        "sync",
        help="measure the offset between two files and mux a synced output",
        description="Given file A and file B, measure how far file B's audio is shifted "
                    "relative to file A (or the other way around with --reference b), "
                    "then mux the selected tracks of both files into one output with "
                    "the non-reference tracks shifted to match. The offset is measured "
                    "between one audio track per file (--track-a / --track-b); when both "
                    "files share an audio language, that pair is used automatically.",
    )
    p_sync.add_argument("file_a", help="file A")
    p_sync.add_argument("file_b", help="file B")
    p_sync.add_argument("-r", "--reference", choices=("a", "b"), default="a",
                        help="which file is the timing reference (default: a)")
    p_sync.add_argument("--track-a", metavar="SEL", default=None,
                        help="audio track of file A used for correlation: per-type index "
                             "('0', '1') or language code ('eng')")
    p_sync.add_argument("--track-b", metavar="SEL", default=None,
                        help="audio track of file B used for correlation")
    p_sync.add_argument("--sync-track", metavar="SEL", default=None,
                        help="correlation track for BOTH files, e.g. 'eng' when the dub "
                             "release also carries the original language; shorthand for "
                             "--track-a SEL --track-b SEL")
    p_sync.add_argument("--ref-track", metavar="SEL", default=None,
                        help="deprecated alias for the correlation track of the reference "
                             "file (--track-a, or --track-b with '--reference b')")
    p_sync.add_argument("--other-track", metavar="SEL", default=None,
                        help="deprecated alias for the correlation track of the "
                             "non-reference file")
    p_sync.add_argument("-o", "--output", default="output.mkv",
                        help="output file name (default: output.mkv)")
    p_sync.add_argument("--keep", metavar="SPECS",
                        help="comma-separated tracks to include, e.g. 'a:v:0,a:a:0,b:a:jpn,b:s'. "
                             "Spec is FILE:TYPE[:SEL]; omitting SEL takes all of that type. "
                             "Replaces the default selection entirely.")
    p_sync.add_argument("--discard", metavar="SPECS",
                        help="comma-separated tracks to drop from the default selection "
                             "(video from reference + all audio and subtitles from both files)")
    p_sync.add_argument("--offset-ms", type=float, default=None, metavar="MS",
                        help="skip analysis and shift the other file by this many "
                             "milliseconds (positive = delay)")
    p_sync.add_argument("--scan-seconds", type=float, default=600.0, metavar="S",
                        help="how much of each file to analyze for the offset; 0 = whole "
                             "file (default: 600). Only this much audio is decoded, so "
                             "large files stay cheap to scan.")
    p_sync.add_argument("--max-offset", type=float, default=None, metavar="S",
                        help="limit the offset search to +/- this many seconds")
    p_sync.add_argument("--sample-rate", type=int, default=8000,
                        help="analysis decode rate in Hz (default: 8000)")
    p_sync.add_argument("--hop-ms", type=float, default=10.0,
                        help="envelope resolution for the coarse pass in ms (default: 10)")
    p_sync.add_argument("--no-refine", action="store_true",
                        help="skip the 1 ms-resolution refinement pass")
    p_sync.add_argument("--dry-run", action="store_true",
                        help="analyze and print the ffmpeg command without writing output")
    p_sync.set_defaults(func=cmd_sync)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (ProbeError, AnalysisError, MuxError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
