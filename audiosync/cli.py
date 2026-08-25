"""Command line interface for audio-sync."""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np

from . import __version__
from .analysis import (
    AnalysisError,
    CompareResult,
    DriftResult,
    compare_tracks,
    extract_envelope,
    find_offset,
    measure_drift,
    refine_offset,
    scale_candidates,
    search_scale,
)
from .mux import MuxError, MuxInput, OutputStream, build_command, run
from .probe import MediaInfo, ProbeError, Track, probe, resolve_audio_track
from .rates import (
    describe_drift,
    format_rate,
    format_ratio,
    is_plausible,
    parse_rate,
    snap_to_standard,
    speed_ratio,
    standard_ratios,
)
from .transcode import (
    TIMESTAMP_ONLY_LIMIT,
    AudioStretch,
    TranscodeError,
    VideoConform,
    Workspace,
    build_audio_command,
    build_video_command,
    describe_audio,
    describe_video,
)
from .transcode import run as run_ffmpeg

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
# Timing: constant delay, and the speed ratio when the files run at different rates
#
# Two releases of the same film are related by ``t_ref = scale * t_other +
# offset``.  Most of the time scale is 1 and a delay is the whole story; when
# the releases were made at different frame rates by *speeding the film up*
# (24 -> 25 fps, the PAL conversion), scale is not 1 and no delay can hold --
# the tracks drift apart for as long as the film runs.


@dataclass
class Timing:
    """The affine relation from the non-reference timeline to the reference one."""

    offset: float  # seconds
    scale: float | Fraction = 1.0
    drift: DriftResult | None = None  # the measurement behind a non-unity scale
    exact: bool = False  # scale snapped to a standard frame-rate ratio
    notes: list[str] = field(default_factory=list)

    @property
    def factor(self) -> float:
        return float(self.scale)

    @property
    def has_drift(self) -> bool:
        return self.factor != 1.0


def _frame_rates(
    args: argparse.Namespace, infos: dict[str, MediaInfo]
) -> dict[str, Fraction | None]:
    """Frame rate of each file, with the command line overriding the metadata."""
    rates: dict[str, Fraction | None] = {}
    for key in ("a", "b"):
        override = getattr(args, f"fps_{key}", None)
        rates[key] = parse_rate(override) if override else infos[key].frame_rate
    return rates


def _speed_priors(
    rates: dict[str, Fraction | None],
    infos: dict[str, MediaInfo],
    ref_key: str,
    other_key: str,
) -> list[float]:
    """Speed ratios worth trying first, from what the files say about themselves."""
    priors: list[float] = []
    from_fps = speed_ratio(rates[ref_key], rates[other_key])
    if from_fps is not None:
        priors.append(float(from_fps))

    # If both files cover the same material, their runtimes are in exactly the
    # ratio we are looking for.  They often *don't* (different logos, credits),
    # so this is a hint to try, not an answer -- hence a few neighbours too.
    ref_duration, other_duration = infos[ref_key].duration, infos[other_key].duration
    if ref_duration and other_duration:
        from_duration = ref_duration / other_duration
        if is_plausible(from_duration):
            priors += [from_duration * (1 + k * 0.0025) for k in (-2, -1, 0, 1, 2)]
    return [p for p in priors if is_plausible(p)]


def _measure_scale(
    args: argparse.Namespace,
    env_ref: np.ndarray,
    env_other: np.ndarray,
    hop_s: float,
    priors: list[float],
    span_s: float,
    unity_offset: float,
) -> tuple[float, float]:
    """Find the speed ratio that best explains the two envelopes, and its offset.

    A first sweep over the likely ratios (and, with ``--drift on``, a grid over
    everything plausible) locates the neighbourhood; a second, ten times finer
    sweep around the winner tightens it, which is what keeps the anchor pass
    that follows from having to search a wide window.
    """
    if args.drift == "on":
        # Sweep everything plausible, for ratios no standard rate explains.
        candidates = scale_candidates(priors, span_s)
    else:
        candidates = sorted({1.0, *priors, *(float(r) for r in standard_ratios())})
    coarse = search_scale(env_ref, env_other, hop_s, candidates, max_lag_s=args.max_offset)

    step = max(1e-5, 1.0 / max(span_s, 1.0))
    fine = [coarse.scale + k * step / 10.0 for k in range(-10, 11)]
    best = search_scale(
        env_ref, env_other, hop_s, [c for c in fine if is_plausible(c)],
        max_lag_s=args.max_offset,
    )
    if coarse.score > best.score:
        best = coarse

    # A stretched envelope that explains the pair no better than a plain delay
    # is not evidence of anything; stay at 1.0 and let the anchor pass decide.
    if best.scale != 1.0 and best.score < coarse.unity_score * 1.02:
        return 1.0, unity_offset
    return best.scale, best.offset


def _measure_timing(
    args: argparse.Namespace,
    infos: dict[str, MediaInfo],
    ref_key: str,
    other_key: str,
    ref_track: Track,
    other_track: Track,
) -> Timing:
    """Work out the delay -- and, when the files run at different speeds, the ratio."""
    ref, other = infos[ref_key], infos[other_key]
    manual_ratio = Fraction(parse_rate(args.speed_ratio)) if args.speed_ratio else None

    if args.offset_ms is not None:
        offset = args.offset_ms / 1000.0
        timing = Timing(offset=offset, scale=manual_ratio or 1.0, exact=manual_ratio is not None)
        timing.notes.append(f"Using manual offset: {args.offset_ms:+.1f} ms")
        if manual_ratio is not None:
            timing.notes.append(f"Using manual speed ratio: {describe_drift(manual_ratio)}")
        return timing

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
    span_s = min(len(env_ref), len(env_other)) * hop_s

    baseline = find_offset(env_ref, env_other, hop_s, max_lag_s=args.max_offset)
    print(f"Coarse offset: {baseline.offset * 1000:+.1f} ms "
          f"(score {baseline.score:.2f}, peak ratio {baseline.peak_ratio:.2f})")
    # A speed difference smears the correlation and makes this peak look bad, so
    # the warning waits until we know whether that is what happened.
    weak = baseline.score < 0.25 or baseline.peak_ratio < 1.2

    if manual_ratio is not None:
        # The ratio is known; only the delay that goes with it still has to be found.
        scale = float(manual_ratio)
        offset = search_scale(env_ref, env_other, hop_s, [scale],
                              max_lag_s=args.max_offset).offset
        print(f"Using manual speed ratio: {describe_drift(manual_ratio)}")
    elif args.drift == "off":
        _warn_on_weak_match(weak, ref, other, ref_track, other_track)
        return _refined_constant_delay(args, ref, other, ref_track, other_track, baseline.offset)
    else:
        priors = _speed_priors(_frame_rates(args, infos), infos, ref_key, other_key)
        scale, offset = _measure_scale(
            args, env_ref, env_other, hop_s, priors, span_s, baseline.offset
        )
        if scale != 1.0:
            print(f"Speed ratio from the envelope search: {format_ratio(scale)}")

    drift = _run_anchor_pass(args, ref, other, ref_track, other_track, scale, offset, manual_ratio)
    if drift is None:
        if manual_ratio is not None:
            return Timing(offset=offset, scale=manual_ratio, exact=True)
        if scale != 1.0:
            # The ratio search found something the anchors could not confirm.
            print("note: could not verify a speed difference across the file; "
                  "falling back to a constant delay.", file=sys.stderr)
        _warn_on_weak_match(weak, ref, other, ref_track, other_track)
        return _refined_constant_delay(args, ref, other, ref_track, other_track, baseline.offset)

    timing = _finish_drift(args, infos, ref_key, other_key, ref, other, ref_track,
                           other_track, drift, baseline.offset, manual_ratio)
    if not timing.has_drift:
        _warn_on_weak_match(weak, ref, other, ref_track, other_track)
    elif weak:
        print("(The coarse peak above looked weak because the two files run at "
              "different speeds; measured across the file, they match well.)")
    return timing


def _run_anchor_pass(
    args: argparse.Namespace,
    ref: MediaInfo,
    other: MediaInfo,
    ref_track: Track,
    other_track: Track,
    scale: float,
    offset: float,
    manual_ratio: Fraction | None,
) -> DriftResult | None:
    """Measure the local offset at points across the whole file and fit a line."""
    if ref.duration is None or other.duration is None:
        return None
    search_s = args.drift_search
    if search_s is None:
        # However far the coarse ratio could still be off, times the runtime,
        # is how far the last anchor may sit from where we predict it.
        scanned = max(1.0, args.scan_seconds or 600.0)
        uncertainty = 0.0 if manual_ratio is not None else 2.0 / scanned
        search_s = min(120.0, max(4.0, uncertainty * other.duration))

    def progress(pass_index: int, index: int, total: int) -> None:
        if index == 0:
            resolution = "10 ms" if pass_index == 0 else "1 ms"
            print(f"Checking the offset at {total} points across the file "
                  f"({resolution} resolution)...")

    return measure_drift(
        ref.path, ref_track.type_index, other.path, other_track.type_index,
        scale, offset, ref.duration, other.duration,
        anchors=args.drift_anchors, window_s=args.drift_window, search_s=search_s,
        sample_rate=args.sample_rate, progress=progress,
    )


def _finish_drift(
    args: argparse.Namespace,
    infos: dict[str, MediaInfo],
    ref_key: str,
    other_key: str,
    ref: MediaInfo,
    other: MediaInfo,
    ref_track: Track,
    other_track: Track,
    drift: DriftResult,
    baseline_offset: float,
    manual_ratio: Fraction | None,
) -> Timing:
    """Turn a drift measurement into the timing to apply, snapping it when it is standard."""
    overlap = _overlap_seconds(ref, other, drift.scale, drift.offset)
    accepted = len(drift.accepted_anchors)
    print(f"Anchors: {accepted}/{len(drift.anchors)} usable over "
          f"{drift.span_s / 60:.1f} min, fit residual {drift.residual_ms:.1f} ms")
    if drift.residual_ms > 50.0:
        # The anchors do not sit on one straight line.  A speed difference is
        # perfectly linear, so something else is going on -- most often the two
        # releases are cut differently (a scene or an ad break missing).
        print("warning: the measurements across the file do not fall on a straight "
              "line, so the two releases may be cut differently rather than running "
              "at different speeds. Check the result, and use --offset-ms or "
              "--speed-ratio if it is wrong.", file=sys.stderr)

    if manual_ratio is not None:
        # The user fixed the ratio; the anchors only sharpened the delay.
        return Timing(offset=drift.offset, scale=manual_ratio, drift=drift, exact=True)

    if not drift.is_significant(overlap, args.drift_min_ms / 1000.0):
        total = drift.drift_over(overlap)
        print(f"Speed difference is negligible ({total * 1000:+.0f} ms over the whole "
              "file); treating it as a constant delay.")
        return _refined_constant_delay(args, ref, other, ref_track, other_track, baseline_offset)

    scale: float | Fraction = drift.scale
    exact = False
    snapped = snap_to_standard(drift.scale)
    if snapped is not None and snapped != 1:
        rates = _frame_rates(args, infos)
        scale, exact = snapped, True
        print(f"Speed ratio {drift.scale:.7f} matches the standard "
              f"{format_ratio(snapped)} conversion "
              f"({format_rate(rates[other_key] or 0) if rates[other_key] else '?'} fps vs "
              f"{format_rate(rates[ref_key] or 0) if rates[ref_key] else '?'} fps); "
              "using the exact ratio.")

    timing = Timing(offset=drift.offset, scale=scale, drift=drift, exact=exact)
    timing.notes.append(
        f"Speed ratio: {describe_drift(scale, overlap)}"
        + ("" if exact else f", measured to +/-{drift.scale_stderr * 3600 * 3:.2f} s per hour")
    )
    return timing


def _overlap_seconds(
    ref: MediaInfo, other: MediaInfo, scale: float, offset: float
) -> float:
    """How much material the two files actually share, on the reference timeline."""
    if ref.duration is None or other.duration is None:
        return ref.duration or other.duration or 0.0
    end = min(ref.duration, scale * other.duration + offset)
    return max(0.0, end - max(0.0, offset))


def _refined_constant_delay(
    args: argparse.Namespace,
    ref: MediaInfo,
    other: MediaInfo,
    ref_track: Track,
    other_track: Track,
    offset: float,
) -> Timing:
    """The classic single-delay path: one 1 ms-resolution pass around the coarse peak."""
    if args.no_refine:
        return Timing(offset=offset)
    refined = refine_offset(
        ref.path, ref_track.type_index, other.path, other_track.type_index,
        offset, ref.duration, other.duration, sample_rate=args.sample_rate,
    )
    if refined is None:
        print("Refinement inconclusive; keeping the coarse offset.")
        return Timing(offset=offset)
    print(f"Refined offset: {refined * 1000:+.1f} ms (1 ms resolution pass)")
    return Timing(offset=refined)


def _warn_on_weak_match(
    weak: bool, ref: MediaInfo, other: MediaInfo, ref_track: Track, other_track: Track
) -> None:
    if not weak:
        return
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


# ---------------------------------------------------------------------------
# Conforming the selected tracks to the reference timeline


@dataclass
class ConformPlan:
    inputs: list[MuxInput]
    streams: list[OutputStream]
    jobs: list[tuple[list[str], str]] = field(default_factory=list)  # (ffmpeg cmd, description)
    notes: list[str] = field(default_factory=list)  # one per stream, in order


def _audio_mode(requested: str, scale: float) -> str:
    """How a non-reference audio track should be conformed."""
    if requested != "auto":
        return requested
    if abs(scale - 1.0) <= TIMESTAMP_ONLY_LIMIT:
        return "timestamps"
    return "resample"


def plan_conform(
    args: argparse.Namespace,
    selection: list[tuple[str, Track]],
    infos: dict[str, MediaInfo],
    ref_key: str,
    timing: Timing,
    workspace: Workspace,
) -> ConformPlan:
    """Decide, per selected track, how it reaches the reference timeline.

    Reference tracks are already there.  The others need the delay, and when
    the files run at different speeds they need the ratio too: subtitles and
    video get it from the muxer as scaled timestamps (lossless), audio gets
    genuinely resampled unless asked otherwise.
    """
    other_key = "b" if ref_key == "a" else "a"
    inputs = [MuxInput(infos[ref_key].path, keep_attachments=True),
              MuxInput(infos[other_key].path)]
    input_of = {ref_key: 0, other_key: 1}
    delay_ms = timing.offset * 1000.0
    scale = timing.scale if timing.has_drift else None
    target_fps = parse_rate(args.video_fps) if args.video_fps else None

    plan = ConformPlan(inputs=inputs, streams=[])
    for key, track in selection:
        shifted = key != ref_key
        stream = OutputStream(
            input_index=input_of[key],
            track=track,
            delay_ms=delay_ms if shifted else 0.0,
            drift=scale if shifted else None,
        )
        note = "reference" if not shifted else f"{delay_ms:+.1f} ms"

        if track.type == "v" and target_fps is not None:
            conform = VideoConform(
                source=infos[key].path, track=track, fps=target_fps,
                scale=timing.factor if shifted else 1.0,
                encoder=args.video_encoder, crf=args.video_crf, preset=args.video_preset,
            )
            out = workspace.file(f"{key}-video-{track.type_index}.mkv")
            plan.jobs.append((build_video_command(conform, out), describe_video(conform)))
            inputs.append(MuxInput(out, track_ids={("v", 0): 0}))
            stream = OutputStream(
                input_index=len(inputs) - 1, track=track, source_type_index=0,
                delay_ms=delay_ms if shifted else 0.0, set_metadata=True,
            )
            note = f"{note}, {describe_video(conform)}"

        elif track.type == "a" and shifted and scale is not None:
            mode = _audio_mode(args.stretch_mode, timing.factor)
            if mode == "timestamps":
                note = f"{note}, timestamps scaled by {format_ratio(scale)}"
                if abs(timing.factor - 1.0) > 20 * TIMESTAMP_ONLY_LIMIT:
                    print(f"warning: audio track {track.selector} of file {key.upper()} is "
                          f"being stretched by rewriting timestamps only, so its blocks "
                          f"will claim a duration {abs(timing.factor - 1.0) * 100:.2f}% "
                          "away from the samples they hold; players have to paper over "
                          "the difference. Drop --stretch-mode timestamps to resample it "
                          "properly.", file=sys.stderr)
            else:
                stretch = AudioStretch(
                    source=infos[key].path, track=track, scale=timing.factor, mode=mode,
                    codec=args.stretch_codec, bitrate=args.stretch_bitrate,
                )
                out = workspace.file(f"{key}-audio-{track.type_index}.mka")
                plan.jobs.append((build_audio_command(stretch, out), describe_audio(stretch)))
                inputs.append(MuxInput(out, track_ids={("a", 0): 0}))
                stream = OutputStream(
                    input_index=len(inputs) - 1, track=track, source_type_index=0,
                    delay_ms=delay_ms, set_metadata=True,
                )
                note = f"{note}, {describe_audio(stretch)}"

        elif shifted and scale is not None:
            note = f"{note}, timestamps scaled by {format_ratio(scale)}"

        plan.streams.append(stream)
        plan.notes.append(note)
    return plan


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

    _report_frame_rates(args, infos, ref_key, other_key)

    # ---- determine the timing --------------------------------------------
    timing = _measure_timing(args, infos, ref_key, other_key, ref_track, other_track)
    for note in timing.notes:
        print(note)

    direction = "delayed" if timing.offset >= 0 else "advanced"
    print(f"\nAll tracks taken from file {other_key.upper()} will be {direction} "
          f"by {abs(timing.offset) * 1000:.1f} ms.")
    if timing.has_drift:
        print(f"They will also be stretched by {format_ratio(timing.scale)} to run at "
              f"file {ref_key.upper()}'s speed.")
    print()

    # ---- select tracks, conform them, and mux ----------------------------
    selection = _select_tracks(args, infos, ref_key)
    if not selection:
        raise SystemExit("error: no tracks selected for the output")

    with Workspace(args.temp_dir, keep=args.keep_temp) as workspace:
        plan = plan_conform(args, selection, infos, ref_key, timing, workspace)

        print("Output layout:")
        for i, ((key, t), note) in enumerate(zip(selection, plan.notes)):
            print(f"  #{i}: {_TYPE_NAMES.get(t.type, t.type):<8} from {key.upper()} "
                  f"[{t.selector}] {t.describe():<30} ({note})")

        if plan.jobs:
            print(f"\n{len(plan.jobs)} track(s) have to be re-encoded to change their length:")
            for cmd, what in plan.jobs:
                print(f"  {what}\n    {shlex.join(cmd)}")

        mux_cmd = build_command(plan.inputs, plan.streams, args.output)
        print(f"\nmkvmerge command:\n  {shlex.join(mux_cmd)}\n")
        if args.dry_run:
            print("Dry run: not writing the output file.")
            return 0

        for index, (cmd, what) in enumerate(plan.jobs, start=1):
            print(f"[{index}/{len(plan.jobs)}] {what}")
            run_ffmpeg(cmd, what)
        run(mux_cmd)
    print(f"Done: {args.output}")
    return 0


def _report_frame_rates(
    args: argparse.Namespace, infos: dict[str, MediaInfo], ref_key: str, other_key: str
) -> None:
    """Say up front when the two files run at different frame rates."""
    rates = _frame_rates(args, infos)
    if not rates[ref_key] or not rates[other_key] or rates[ref_key] == rates[other_key]:
        return
    ratio = speed_ratio(rates[ref_key], rates[other_key])
    line = (f"Frame rates differ: file {ref_key.upper()} is "
            f"{format_rate(rates[ref_key])} fps, file {other_key.upper()} is "
            f"{format_rate(rates[other_key])} fps")
    if ratio is None:
        # e.g. 23.976 vs 29.97: a pulldown, which does not change the runtime.
        print(f"{line} — too far apart to be a speed change, so the runtimes "
              "should still match.")
    else:
        print(f"{line} ({describe_drift(ratio)} if the conversion was a speed change).")


# ---------------------------------------------------------------------------
# compare command
#
# Answers a narrower question than sync: given two audio tracks ffprobe can't
# tell apart (same language, no distinguishing region or title), are they the
# *same recording* or two different dubs? Reuses sync's envelope-based offset
# detection to align them, then measures fine-grained waveform similarity at
# that alignment -- see analysis.compare_tracks for why that has to be a
# different metric than the envelope correlation sync uses.


def _compare_offset(
    args: argparse.Namespace, info_a: MediaInfo, info_b: MediaInfo, track_a: Track, track_b: Track
) -> tuple[float, bool]:
    """The constant delay between the two tracks, and whether the match looked weak."""
    if args.offset_ms is not None:
        offset = args.offset_ms / 1000.0
        print(f"Using manual offset: {args.offset_ms:+.1f} ms")
        return offset, False

    scan = args.scan_seconds if args.scan_seconds > 0 else None
    scan_note = f"first {scan:.0f} s" if scan else "entire file"
    print(f"Aligning tracks (loudness envelope, {scan_note})...")
    env_a = extract_envelope(info_a.path, track_a.type_index, args.sample_rate, 10.0, duration=scan)
    env_b = extract_envelope(info_b.path, track_b.type_index, args.sample_rate, 10.0, duration=scan)
    baseline = find_offset(env_a, env_b, 0.01, max_lag_s=args.max_offset)
    print(f"Coarse offset: {baseline.offset * 1000:+.1f} ms "
          f"(score {baseline.score:.2f}, peak ratio {baseline.peak_ratio:.2f})")
    weak = baseline.score < 0.25 or baseline.peak_ratio < 1.2

    refined = refine_offset(
        info_a.path, track_a.type_index, info_b.path, track_b.type_index,
        baseline.offset, info_a.duration, info_b.duration, sample_rate=args.sample_rate,
    )
    if refined is None:
        print("Refinement inconclusive; keeping the coarse offset.")
        return baseline.offset, weak
    print(f"Refined offset: {refined * 1000:+.1f} ms (1 ms resolution pass)")
    return refined, weak


def cmd_compare(args: argparse.Namespace) -> int:
    info_a, info_b = probe(args.file_a), probe(args.file_b)
    track_a = resolve_audio_track(info_a, args.track_a)
    track_b = resolve_audio_track(info_b, args.track_b)

    print(f"File A: {info_a.path}  (audio {track_a.selector}, {track_a.describe()})")
    print(f"File B: {info_b.path}  (audio {track_b.selector}, {track_b.describe()})")

    offset, weak = _compare_offset(args, info_a, info_b, track_a, track_b)
    direction = "delayed" if offset >= 0 else "advanced"
    print(f"File B's track is {direction} by {abs(offset) * 1000:.1f} ms relative to file A's.")
    if weak:
        print("warning: the alignment above looked weak; the similarity score below "
              "may not be meaningful. Consider --offset-ms if you already know it.",
              file=sys.stderr)

    scan = args.scan_seconds if args.scan_seconds > 0 else None
    print(f"\nComparing raw waveform similarity in {args.windows} window(s) of "
          f"{args.window_seconds:g} s each, at {args.sample_rate} Hz...")
    result: CompareResult = compare_tracks(
        info_a.path, track_a.type_index, info_b.path, track_b.type_index, offset,
        info_a.duration, info_b.duration,
        scan_s=scan, sample_rate=args.sample_rate,
        window_s=args.window_seconds, windows=args.windows,
    )
    used = result.usable_windows
    print(f"Windows usable: {len(used)}/{len(result.windows)}")
    if used:
        scores = ", ".join(f"{w.correlation:.2f}" for w in used)
        print(f"Per-window correlation: {scores}")
    if not used:
        print("error: no usable comparison window (tracks may not overlap, or are silent "
              "wherever they were sampled)", file=sys.stderr)
        return 1
    if len(used) < 2:
        print("warning: only one usable window; the similarity score is not very solid.",
              file=sys.stderr)

    print(f"\nSimilarity: {result.similarity:.2f}")

    if args.json:
        payload = {
            "similarity": round(result.similarity, 4),
            "offset_ms": offset * 1000.0,
            "windows_used": len(used),
            "windows_total": len(result.windows),
            "sample_rate": args.sample_rate,
            "track_a": track_a.selector,
            "track_b": track_b.selector,
        }
        print(json.dumps(payload))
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
                    "files share an audio language, that pair is used automatically. "
                    "If the two releases also run at different speeds (different frame "
                    "rates), the ratio is detected and undone as well, so the tracks "
                    "stay together to the end of the film.",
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

    drift = p_sync.add_argument_group(
        "speed / frame rate",
        "For releases that run at different speeds (a 24 fps film issued at 25 fps "
        "is 4% short), a single delay cannot hold: the tracks drift apart as the "
        "film goes on. These options control detecting that ratio and undoing it.",
    )
    drift.add_argument("--drift", choices=("auto", "on", "off"), default="auto",
                       help="detect a speed difference between the files: 'auto' "
                            "checks the frame rates, runtimes and the standard "
                            "conversions, 'on' also sweeps every plausible ratio, "
                            "'off' assumes a constant delay (default: auto)")
    drift.add_argument("--speed-ratio", metavar="RATIO", default=None,
                       help="skip ratio detection and stretch the other file's tracks "
                            "by this factor, e.g. '25/24' for a PAL speedup")
    drift.add_argument("--fps-a", metavar="FPS", default=None,
                       help="frame rate of file A, when its metadata is wrong or missing")
    drift.add_argument("--fps-b", metavar="FPS", default=None,
                       help="frame rate of file B, when its metadata is wrong or missing")
    drift.add_argument("--drift-min-ms", type=float, default=100.0, metavar="MS",
                       help="ignore a measured speed difference that adds up to less "
                            "than this over the whole file (default: 100)")
    drift.add_argument("--drift-anchors", type=int, default=5, metavar="N",
                       help="how many points across the file the offset is re-measured "
                            "at to fit the ratio (default: 5)")
    drift.add_argument("--drift-window", type=float, default=30.0, metavar="S",
                       help="length of each of those measurement windows in seconds "
                            "(default: 30)")
    drift.add_argument("--drift-search", type=float, default=None, metavar="S",
                       help="how far around the predicted position each measurement may "
                            "look, in seconds (default: derived from the estimate)")
    drift.add_argument("--stretch-mode", choices=("auto", "resample", "tempo", "timestamps"),
                       default="auto",
                       help="how audio is conformed when a speed ratio applies: "
                            "'resample' re-encodes it at the new speed and lets the "
                            "pitch follow (undoing a PAL speedup restores the original "
                            "pitch), 'tempo' time-stretches and keeps the pitch, "
                            "'timestamps' only rewrites timestamps and never re-encodes, "
                            "'auto' picks resample unless the ratio is negligible "
                            "(default: auto). Subtitles always use timestamps.")
    drift.add_argument("--stretch-codec", default="flac", metavar="CODEC",
                       help="codec for re-encoded audio (default: flac, i.e. no further "
                            "quality loss; 'opus'/'ac3'/'eac3' are much smaller)")
    drift.add_argument("--stretch-bitrate", default=None, metavar="RATE",
                       help="bitrate for a lossy --stretch-codec, e.g. '448k'")
    drift.add_argument("--video-fps", default=None, metavar="FPS",
                       help="re-encode the output video to this constant frame rate. "
                            "Not needed for sync — the video is copied and retimed "
                            "losslessly — but some players insist on a standard rate.")
    drift.add_argument("--video-encoder", default="libx264", metavar="ENC",
                       help="encoder for --video-fps (default: libx264)")
    drift.add_argument("--video-crf", default="18", metavar="CRF",
                       help="quality for --video-fps (default: 18)")
    drift.add_argument("--video-preset", default="medium", metavar="PRESET",
                       help="encoder preset for --video-fps (default: medium)")
    drift.add_argument("--temp-dir", default=None, metavar="DIR",
                       help="where re-encoded tracks are written before muxing "
                            "(default: the system temp directory)")
    drift.add_argument("--keep-temp", action="store_true",
                       help="do not delete the re-encoded tracks afterwards")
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

    p_compare = sub.add_parser(
        "compare",
        help="measure how similar two same-language audio tracks actually are",
        description="Given two audio tracks that ffprobe cannot tell apart (same "
                    "language tag, no distinguishing region or title), measure whether "
                    "they are the same recording or two different dubs. sync's offset "
                    "correlation is deliberately robust across different dubs of the "
                    "same film -- music and effects line up even when the dialogue "
                    "does not -- which makes it useless for this question; compare "
                    "aligns the tracks the same way sync does, then looks at the raw "
                    "waveform in several short windows and reports how alike they "
                    "actually are.",
    )
    p_compare.add_argument("file_a", help="file A")
    p_compare.add_argument("file_b", help="file B")
    p_compare.add_argument("--track-a", metavar="SEL", required=True,
                           help="audio track of file A to compare: per-type index "
                                "('0', '1') or language code ('eng')")
    p_compare.add_argument("--track-b", metavar="SEL", required=True,
                           help="audio track of file B to compare")
    p_compare.add_argument("--offset-ms", type=float, default=None, metavar="MS",
                           help="skip offset detection and shift file B's track by this "
                                "many milliseconds before comparing (positive = delay), "
                                "same sign convention as `sync --offset-ms`")
    p_compare.add_argument("--scan-seconds", type=float, default=120.0, metavar="S",
                           help="how much of each file the comparison windows are "
                                "spread across; 0 = whole file (default: 120)")
    p_compare.add_argument("--sample-rate", type=int, default=32000, metavar="HZ",
                           help="analysis decode rate in Hz (default: 32000 -- higher "
                                "than sync's 8000, since this needs the dialogue detail "
                                "an envelope comparison throws away)")
    p_compare.add_argument("--max-offset", type=float, default=None, metavar="S",
                           help="limit the offset search to +/- this many seconds")
    p_compare.add_argument("--window-seconds", type=float, default=3.0, metavar="S",
                           help="length of each comparison window (default: 3)")
    p_compare.add_argument("--windows", type=int, default=9, metavar="N",
                           help="how many windows spread across the overlap are "
                                "compared and aggregated (default: 9)")
    p_compare.add_argument("--json", action="store_true",
                           help="also print a single-line JSON object with the result")
    p_compare.set_defaults(func=cmd_compare)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (ProbeError, AnalysisError, MuxError, TranscodeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
