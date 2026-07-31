"""Command line interface for audio-sync."""

from __future__ import annotations

import argparse
import shlex
import sys
from dataclasses import dataclass
from fractions import Fraction

from . import __version__
from .analysis import AnalysisError, extract_envelope, find_offset, refine_offset
from .drift import DriftModel, Ratio, analyze_drift, frame_rate_ratio, hms
from .mux import MuxError, OutputStream, Shift, build_command, run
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
        candidate = frame_rate_ratio(infos[0].frame_rate, infos[1].frame_rate)
        if candidate:
            ratio, _ = candidate
            print(f"\nThe files have different frame rates "
                  f"({float(infos[0].frame_rate):g} vs {float(infos[1].frame_rate):g} fps). "
                  "If their audio was sped up to match, the tracks will slide apart as "
                  f"they play; `sync` measures that and corrects it "
                  f"(expected ratio {ratio.numerator}/{ratio.denominator}).")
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
# Offset and drift measurement


def _fps_candidate(ref: MediaInfo, other: MediaInfo) -> tuple[Fraction, str] | None:
    """The speed ratio the two files' frame rates imply, when they differ."""
    return frame_rate_ratio(ref.frame_rate, other.frame_rate)


def _report_frame_rates(ref: MediaInfo, other: MediaInfo, other_key: str) -> None:
    candidate = _fps_candidate(ref, other)
    if candidate is None:
        return
    ratio, _ = candidate
    fast_slow = "fast" if float(ratio) > 1.0 else "slow"
    print(f"Frame rates differ: reference {float(ref.frame_rate):g} fps vs "
          f"{float(other.frame_rate):g} fps in file {other_key.upper()} — if the two "
          "releases are the same frames at different speeds, file "
          f"{other_key.upper()} runs {abs(float(ratio) - 1) * 100:.3f}% too {fast_slow} "
          f"and needs the ratio {ratio.numerator}/{ratio.denominator}. The measurement "
          "below decides whether its audio was really sped up to match.")


def _parse_ratio(text: str, ref: MediaInfo, other: MediaInfo) -> Ratio:
    """Parse a manual speed ratio: '25/24', '1.0427', '1001/1000' or 'fps'."""
    if text.strip().lower() == "fps":
        candidate = _fps_candidate(ref, other)
        if candidate is None:
            raise SystemExit(
                "error: --speed-ratio fps needs a video track with a frame rate in "
                "both files, and the two rates have to differ"
            )
        ratio, name = candidate
        return Ratio.from_fraction(ratio, name)
    try:
        num, _, den = text.partition("/")
        ratio = Ratio(float(num), float(den) if den else 1.0)
        value = ratio.value
    except (ValueError, ZeroDivisionError):
        raise SystemExit(f"error: bad --speed-ratio {text!r}; expected e.g. '25/24' or '1.0427'")
    if not 0.5 <= value <= 2.0:
        raise SystemExit(
            f"error: --speed-ratio {text!r} = {value:.4f} is outside the plausible range "
            "(0.5 .. 2.0)"
        )
    return ratio


def _coarse_offset(
    args: argparse.Namespace, ref: MediaInfo, other: MediaInfo,
    ref_track: Track, other_track: Track,
) -> float:
    """First, whole-window correlation: where the two files sit on average."""
    scan = args.scan_seconds if args.scan_seconds > 0 else None
    scan_note = f"first {scan:.0f} s" if scan else "entire file"
    print(f"Analyzing loudness envelopes ({scan_note}, {args.hop_ms:g} ms resolution)...")
    env_ref = extract_envelope(
        ref.path, ref_track.type_index, args.sample_rate, args.hop_ms, duration=scan
    )
    env_other = extract_envelope(
        other.path, other_track.type_index, args.sample_rate, args.hop_ms, duration=scan
    )
    result = find_offset(env_ref, env_other, args.hop_ms / 1000.0, max_lag_s=args.max_offset)
    print(f"Coarse offset: {result.offset * 1000:+.1f} ms "
          f"(score {result.score:.2f}, peak ratio {result.peak_ratio:.2f})")
    if result.score < 0.25 or result.peak_ratio < 1.2:
        print("warning: correlation peak is weak; the detected offset may be wrong. "
              "Consider a longer --scan-seconds, different tracks, or --offset-ms.",
              file=sys.stderr)
        if args.drift != "off":
            print("note: a weak peak here is expected when the two files run at "
                  "different speeds — the offset moves inside the scanned window and "
                  "smears the correlation. The drift analysis re-measures it in short "
                  "windows, which is not affected.", file=sys.stderr)
        unused = [
            lang for lang in shared_audio_languages(ref, other)
            if lang != _language_of(ref_track) or lang != _language_of(other_track)
        ]
        if unused:
            print(f"hint: both files carry {unused[0]!r} audio; "
                  f"--sync-track {unused[0]} correlates that pair, which usually "
                  "matches much more sharply.", file=sys.stderr)
    return result.offset


def _report_drift(analysis, other_key: str) -> None:
    model = analysis.model
    used = sum(1 for s in analysis.samples if s.used)
    lo, hi = analysis.span
    print(f"Probes used: {used}/{len(analysis.samples)}; "
          f"residuals {analysis.residual_rms * 1000:.0f} ms rms, "
          f"{analysis.residual_max * 1000:.0f} ms max")

    if not analysis.significant and analysis.drift_dominates:
        print(f"No significant drift: the offset moves only "
              f"{analysis.drift_total * 1000:+.0f} ms across the file, so a single "
              "delay keeps it in sync throughout.")
        return
    if not analysis.significant:
        print(f"The offset changes across the file (spread "
              f"{analysis.constant_residual_max * 2000:.0f} ms) but not along a "
              "straight line, so this is not a speed difference: the two releases "
              "most likely differ by an edit — an extra scene, an ad break, a "
              "different intro — which shifts everything after it at once.")
        print(f"  Applying the best single delay ({analysis.constant_offset * 1000:+.0f} "
              "ms) instead; stretching the timeline here would only smear both sides. "
              "The per-probe offsets above show where the jump is, if you want to cut "
              "the file there.")
        return

    ratio = model.factor
    named = f", {ratio.name}" if ratio.name else ""
    fast_slow = "fast" if ratio.value > 1.0 else "slow"
    print(f"Drift detected: {model.describe_rate()} — file {other_key.upper()} plays "
          f"{abs(ratio.value - 1.0) * 100:.3f}% too {fast_slow}.")
    print(f"  speed ratio {ratio.format()}{named}; its timestamps get multiplied by it, "
          "so the correction holds for the whole runtime.")
    print(f"  offset at {hms(lo)}: {model.offset_at(lo) * 1000:+.0f} ms   ->   "
          f"at {hms(hi)}: {model.offset_at(hi) * 1000:+.0f} ms")
    if not analysis.linear:
        print("warning: the measured offsets do not follow one straight line "
              f"(worst probe is {analysis.residual_max * 1000:.0f} ms off it). The two "
              "releases probably differ by an edit — an extra scene, an ad break, a "
              "different intro — which shifts everything after it by a fixed amount. "
              "The linear correction below still removes the trend, but not the jump; "
              "the per-probe offsets above show where it happens.", file=sys.stderr)


def _determine_model(
    args: argparse.Namespace, ref: MediaInfo, other: MediaInfo,
    ref_track: Track, other_track: Track, other_key: str,
) -> DriftModel:
    """Work out how the non-reference file has to be retimed."""
    _report_frame_rates(ref, other, other_key)
    if args.offset_ms is not None:
        offset = args.offset_ms / 1000.0
        print(f"Using manual offset: {args.offset_ms:+.1f} ms")
        if args.speed_ratio is None:
            print("  (manual offset skips the analysis entirely; add --speed-ratio to "
                  "also correct a speed difference)")
            return DriftModel.constant(offset)
        ratio = _parse_ratio(args.speed_ratio, ref, other)
        print(f"Using manual speed ratio: {ratio.format()} "
              f"({(ratio.value - 1.0) * 100:+.3f}%)")
        return DriftModel.from_ratio(ratio, offset)

    offset = _coarse_offset(args, ref, other, ref_track, other_track)

    if args.speed_ratio is not None:
        ratio = _parse_ratio(args.speed_ratio, ref, other)
        print(f"Using manual speed ratio: {ratio.format()} "
              f"({(ratio.value - 1.0) * 100:+.3f}%)")
        return DriftModel.from_ratio(ratio, offset)

    shortest = min(ref.duration or 0.0, other.duration or 0.0)
    too_short = shortest < max(90.0, args.drift_window * 3)
    if args.drift != "off" and too_short:
        print("Files are too short for a drift analysis "
              f"(need at least {max(90.0, args.drift_window * 3):.0f} s); "
              "measuring a single offset.")
    elif args.drift != "off":
        scan = args.scan_seconds if args.scan_seconds > 0 else (ref.duration or 600.0)
        fps_candidate = _fps_candidate(ref, other)
        print(f"\nTracking the offset across the file "
              f"({args.drift_probes} probes x {args.drift_window:g} s)...")
        analysis = analyze_drift(
            ref.path, ref_track.type_index,
            other.path, other_track.type_index,
            coarse_offset=offset,
            ref_duration=ref.duration, other_duration=other.duration,
            seed_time=scan / 2.0,
            probes=args.drift_probes,
            window_s=args.drift_window,
            hop_ms=args.hop_ms,
            sample_rate=args.sample_rate,
            max_drift_rate=args.max_drift / 100.0,
            candidate_ratios=(fps_candidate,) if fps_candidate else (),
            progress=print,
        )
        if analysis is not None:
            _report_drift(analysis, other_key)
            if analysis.significant:
                return analysis.model
            # Measured across the whole file, the probes give a better constant
            # than a single window's peak — no need to refine it.
            return DriftModel.constant(analysis.constant_offset)
        print("Drift analysis could not be completed (file too short, or too few "
              "probes matched); falling back to a single constant offset.", file=sys.stderr)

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
    return DriftModel.constant(offset)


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

    # ---- determine offset (and drift) ------------------------------------
    model = _determine_model(args, ref, other, ref_track, other_track, other_key)
    shift = Shift(delay=model.displacement, factor=model.factor)

    end = ref.duration or (max(s.time for s in model.samples) if model.samples else 0.0)
    start_ms, end_ms = model.offset_at(0.0) * 1000.0, model.offset_at(end) * 1000.0
    if model.has_drift:
        summary = f"{start_ms:+.0f} ms at 0:00:00 -> {end_ms:+.0f} ms at {hms(end)}"
        print(f"\nEvery track taken from file {other_key.upper()} will be retimed by "
              f"t x {model.factor.format()} {shift.delay * 1000:+.0f} ms, so the shift "
              f"follows the drift: {summary}.\n")
    else:
        direction = "delayed" if model.offset0 >= 0 else "advanced"
        print(f"\nAll tracks taken from file {other_key.upper()} will be {direction} "
              f"by {abs(model.offset0) * 1000:.1f} ms.\n")

    # ---- select tracks and mux ------------------------------------------
    selection = _select_tracks(args, infos, ref_key)
    streams = [
        OutputStream(input_index=0 if key == ref_key else 1, track=track)
        for key, track in selection
    ]
    if not streams:
        raise SystemExit("error: no tracks selected for the output")

    if model.has_drift:
        moved = f"{start_ms:+.0f} .. {end_ms:+.0f} ms"
    else:
        moved = f"{start_ms:+.1f} ms"
    print("Output layout:")
    for i, (key, t) in enumerate(selection):
        note = moved if key == other_key else "reference"
        print(f"  #{i}: {_TYPE_NAMES.get(t.type, t.type):<8} from {key.upper()} "
              f"[{t.selector}] {t.describe():<30} ({note})")

    cmd = build_command(ref.path, other.path, shift, streams, args.output)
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
    p_sync.add_argument("--drift", choices=("auto", "off"), default="auto",
                        help="measure the offset at several points across the whole "
                             "file and correct a progressive drift (tracks that start "
                             "in sync and slide apart). 'off' measures a single offset "
                             "(default: auto)")
    p_sync.add_argument("--drift-probes", type=int, default=9, metavar="N",
                        help="how many points across the file the drift analysis "
                             "measures (default: 9)")
    p_sync.add_argument("--drift-window", type=float, default=30.0, metavar="S",
                        help="length of each drift probe in seconds (default: 30)")
    p_sync.add_argument("--max-drift", type=float, default=6.0, metavar="PCT",
                        help="largest speed difference the drift search considers, in "
                             "percent (default: 6, which covers the 4.17%% PAL speed-up)")
    p_sync.add_argument("--speed-ratio", metavar="R", default=None,
                        help="skip the drift analysis and stretch the other file's "
                             "timestamps by this ratio, e.g. '25/24' for a PAL "
                             "speed-up, '1001/1000' for NTSC pulldown, or 'fps' to "
                             "derive it from the two files' frame rates")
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
