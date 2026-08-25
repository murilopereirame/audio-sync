"""End-to-end tests against real ffmpeg-generated media."""

import json
import re
import subprocess
from pathlib import Path

import pytest

from audiosync.analysis import extract_envelope, find_offset
from audiosync.cli import main
from audiosync.probe import probe
from tests.conftest import (
    COMPARE_OFFSET_S,
    DRIFT_DUR_S,
    DRIFT_OFFSET_S,
    DRIFT_SUB_TIMES,
    DUAL_ENG_OFFSET_S,
    OFFSET_S,
    requires_ffmpeg,
    requires_mkvmerge,
)


def _measure(capsys, argv: list[str]) -> tuple[float, str]:
    """Run a dry-run sync and return the offset that would be applied, plus the output.

    A dry run still builds the mkvmerge command, so mkvmerge has to be present.
    """
    assert main(["sync", *argv, "--dry-run", "--scan-seconds", "0"]) == 0
    out = capsys.readouterr().out
    m = re.search(r"will be (delayed|advanced) by ([\d.]+) ms", out)
    assert m, out
    ms = float(m.group(2)) * (1 if m.group(1) == "delayed" else -1)
    return ms / 1000.0, out


@requires_ffmpeg
def test_tracks_command(media, capsys):
    assert main(["tracks", str(media["a"])]) == 0
    out = capsys.readouterr().out
    assert "video" in out and "audio" in out and "subtitle" in out
    assert "eng" in out


@requires_ffmpeg
def test_detects_known_offset(media):
    env_a = extract_envelope(str(media["a"]), 0)
    env_b = extract_envelope(str(media["b"]), 0)
    res = find_offset(env_a, env_b, 0.01)
    # B lags A by OFFSET_S, so B must be advanced: negative offset
    assert res.offset == pytest.approx(-OFFSET_S, abs=0.02)
    assert res.peak_ratio > 1.5


@requires_mkvmerge
def test_sync_end_to_end(media, tmp_path: Path):
    out = tmp_path / "synced.mkv"
    rc = main([
        "sync", str(media["a"]), str(media["b"]),
        "-o", str(out), "--scan-seconds", "0",
    ])
    assert rc == 0
    assert out.exists()

    info = probe(str(out))
    assert [t.type for t in info.tracks] == ["v", "a", "a", "s", "s"]
    langs = [t.language for t in info.audio]
    assert langs == ["eng", "ger"]

    # the two audio tracks in the output must now be aligned
    env_ref = extract_envelope(str(out), 0)
    env_other = extract_envelope(str(out), 1)
    res = find_offset(env_ref, env_other, 0.01)
    assert abs(res.offset) <= 0.02


@requires_mkvmerge
def test_reference_b(media, tmp_path: Path):
    out = tmp_path / "synced_refb.mkv"
    rc = main([
        "sync", str(media["a"]), str(media["b"]),
        "--reference", "b", "-o", str(out), "--scan-seconds", "0",
    ])
    assert rc == 0
    info = probe(str(out))
    # video now comes from B; first audio is B's (ger)
    assert [t.language for t in info.audio] == ["ger", "eng"]
    env_ref = extract_envelope(str(out), 0)
    env_other = extract_envelope(str(out), 1)
    assert abs(find_offset(env_ref, env_other, 0.01).offset) <= 0.02


@requires_mkvmerge
def test_keep_selection(media, tmp_path: Path):
    out = tmp_path / "kept.mkv"
    rc = main([
        "sync", str(media["a"]), str(media["b"]),
        "--keep", "a:v:0,a:a:0,b:s",
        "--offset-ms", str(-OFFSET_S * 1000),
        "-o", str(out),
    ])
    assert rc == 0
    info = probe(str(out))
    assert [t.type for t in info.tracks] == ["v", "a", "s"]
    assert info.subtitles[0].language == "ger"


@requires_mkvmerge
def test_discard_selection(media, tmp_path: Path):
    out = tmp_path / "discarded.mkv"
    rc = main([
        "sync", str(media["a"]), str(media["b"]),
        "--discard", "b:s,a:a:0",
        "--offset-ms", str(-OFFSET_S * 1000),
        "-o", str(out),
    ])
    assert rc == 0
    info = probe(str(out))
    assert [t.type for t in info.tracks] == ["v", "a", "s"]
    assert info.audio[0].language == "ger"
    assert info.subtitles[0].language == "eng"


@requires_mkvmerge
def test_language_track_selection(media, tmp_path: Path):
    out = tmp_path / "bylang.mkv"
    rc = main([
        "sync", str(media["a"]), str(media["b"]),
        "--ref-track", "eng", "--other-track", "ger",
        "--keep", "a:v,a:a:eng,b:a:ger",
        "-o", str(out), "--scan-seconds", "0",
    ])
    assert rc == 0
    info = probe(str(out))
    assert [t.language for t in info.audio] == ["eng", "ger"]


@requires_mkvmerge
def test_shared_language_track_is_used_automatically(media_dual, capsys):
    # B carries both its dub (a:0 ger) and the original audio (a:1 eng); the eng
    # pair must be picked on its own, which is the offset that gets measured.
    offset, out = _measure(capsys, [str(media_dual["a"]), str(media_dual["b"])])
    assert offset == pytest.approx(-DUAL_ENG_OFFSET_S, abs=0.02)
    assert "auto-matched" in out
    assert "[a:1] flac eng" in out


@requires_mkvmerge
def test_sync_track_selects_the_pair_explicitly(media_dual, capsys):
    offset, _ = _measure(
        capsys, [str(media_dual["a"]), str(media_dual["b"]), "--sync-track", "eng"]
    )
    assert offset == pytest.approx(-DUAL_ENG_OFFSET_S, abs=0.02)


@requires_mkvmerge
def test_per_file_tracks_override_the_language_match(media_dual, capsys):
    # forcing B's dub track measures the dub's offset instead
    offset, _ = _measure(
        capsys,
        [str(media_dual["a"]), str(media_dual["b"]), "--track-a", "0", "--track-b", "0"],
    )
    assert offset == pytest.approx(-OFFSET_S, abs=0.02)


@requires_mkvmerge
def test_track_options_are_anchored_to_the_file_not_the_role(media_dual, capsys):
    # --reference b swaps which file is shifted, but --track-b still means file B
    offset, out = _measure(
        capsys,
        [str(media_dual["a"]), str(media_dual["b"]),
         "--reference", "b", "--track-a", "eng", "--track-b", "ger"],
    )
    assert "file A" in out and "[a:0] flac eng" in out
    assert offset == pytest.approx(OFFSET_S, abs=0.02)


@requires_mkvmerge
def test_one_sided_selector_matches_the_other_file(media_dual, capsys):
    offset, out = _measure(
        capsys, [str(media_dual["a"]), str(media_dual["b"]), "--track-b", "eng"]
    )
    assert offset == pytest.approx(-DUAL_ENG_OFFSET_S, abs=0.02)
    assert "auto-matched" in out


@requires_mkvmerge
def test_legacy_options_still_work(media_dual, capsys):
    offset, _ = _measure(
        capsys,
        [str(media_dual["a"]), str(media_dual["b"]),
         "--ref-track", "eng", "--other-track", "ger"],
    )
    assert offset == pytest.approx(-OFFSET_S, abs=0.02)


@requires_ffmpeg
def test_tracks_command_reports_shared_languages(media_dual, capsys):
    assert main(["tracks", str(media_dual["a"]), str(media_dual["b"])]) == 0
    out = capsys.readouterr().out
    assert "Audio languages present in both files: eng" in out
    assert "--sync-track eng" in out


@requires_mkvmerge
def test_dual_language_sync_end_to_end(media_dual, tmp_path: Path):
    out = tmp_path / "dual.mkv"
    rc = main([
        "sync", str(media_dual["a"]), str(media_dual["b"]),
        "--sync-track", "eng", "--keep", "a:v,a:a:eng,b:a:ger",
        "-o", str(out), "--scan-seconds", "0",
    ])
    assert rc == 0
    info = probe(str(out))
    assert [t.language for t in info.audio] == ["eng", "ger"]
    # B was shifted by the eng-vs-eng offset, so B's *dub* now sits where the
    # ger track's own lag (OFFSET_S) minus that shift puts it.
    env_ref = extract_envelope(str(out), 0)
    env_other = extract_envelope(str(out), 1)
    res = find_offset(env_ref, env_other, 0.01)
    assert res.offset == pytest.approx(-(OFFSET_S - DUAL_ENG_OFFSET_S), abs=0.03)


# ---------------------------------------------------------------------------
# Different frame rates: the two files run at different speeds


# Keep the anchor windows short so they fit in a two-minute fixture; on a real
# film the defaults (5 anchors of 30 s) have hours to spread out over.
_DRIFT_ARGS = ["--drift-anchors", "3", "--drift-window", "10"]


def _alignment_at(path: Path, start: float, duration: float = 20.0) -> float:
    """Offset between the output's first two audio tracks around `start`."""
    env_ref = extract_envelope(str(path), 0, 8000, 1.0, duration=duration, start=start)
    env_other = extract_envelope(str(path), 1, 8000, 1.0, duration=duration, start=start)
    return find_offset(env_ref, env_other, 0.001, max_lag_s=5.0).offset


@requires_mkvmerge
def test_detects_the_pal_speedup_ratio(media_drift, capsys):
    rc = main(["sync", str(media_drift["a"]), str(media_drift["b"]),
               "-o", "unused.mkv", "--dry-run", *_DRIFT_ARGS])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Frame rates differ" in out
    assert "25/24" in out  # snapped to the exact conversion, not a decimal
    match = re.search(r"will be (delayed|advanced) by ([\d.]+) ms", out)
    assert match, out
    measured = float(match.group(2)) / 1000.0 * (1 if match.group(1) == "delayed" else -1)
    assert measured == pytest.approx(DRIFT_OFFSET_S, abs=0.02)


@requires_mkvmerge
def test_drift_correction_holds_from_start_to_end(media_drift, tmp_path: Path):
    out = tmp_path / "conformed.mkv"
    rc = main(["sync", str(media_drift["a"]), str(media_drift["b"]),
               "-o", str(out), *_DRIFT_ARGS])
    assert rc == 0

    # Uncorrected, these two points would be ~4 s apart in their disagreement.
    assert abs(_alignment_at(out, 5.0)) <= 0.03
    assert abs(_alignment_at(out, DRIFT_DUR_S - 25.0)) <= 0.03


@requires_mkvmerge
def test_drift_correction_conforms_the_subtitles_too(media_drift, tmp_path: Path):
    out = tmp_path / "conformed_subs.mkv"
    assert main(["sync", str(media_drift["a"]), str(media_drift["b"]),
                 "-o", str(out), *_DRIFT_ARGS]) == 0

    def cue_times(stream: str) -> list[float]:
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", stream,
             "-show_entries", "packet=pts_time", "-of", "csv=p=0", str(out)],
            capture_output=True, text=True, check=True,
        )
        return [float(line) for line in result.stdout.split() if line]

    # B's cues were written on B's faster timeline; in the output they have to
    # land on the reference file's times.
    assert cue_times("s:1") == pytest.approx(list(DRIFT_SUB_TIMES), abs=0.05)
    assert cue_times("s:0") == pytest.approx(list(DRIFT_SUB_TIMES), abs=0.05)


@requires_mkvmerge
def test_without_drift_correction_the_tracks_pull_apart(media_drift, tmp_path: Path):
    """The behaviour --drift off restores: one delay, fitted where it was measured."""
    out = tmp_path / "delay_only.mkv"
    assert main(["sync", str(media_drift["a"]), str(media_drift["b"]),
                 "-o", str(out), "--drift", "off", "--scan-seconds", "30"]) == 0
    start, end = _alignment_at(out, 5.0), _alignment_at(out, DRIFT_DUR_S - 25.0)
    assert abs(end - start) > 1.0


@requires_mkvmerge
def test_speed_ratio_can_be_given_by_hand(media_drift, capsys):
    rc = main(["sync", str(media_drift["a"]), str(media_drift["b"]),
               "-o", "unused.mkv", "--dry-run", "--speed-ratio", "25/24", *_DRIFT_ARGS])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Using manual speed ratio" in out
    assert "--sync" in out and "25/24" in out
    match = re.search(r"will be (delayed|advanced) by ([\d.]+) ms", out)
    measured = float(match.group(2)) / 1000.0 * (1 if match.group(1) == "delayed" else -1)
    assert measured == pytest.approx(DRIFT_OFFSET_S, abs=0.02)


@requires_mkvmerge
def test_timestamps_mode_never_re_encodes(media_drift, capsys):
    rc = main(["sync", str(media_drift["a"]), str(media_drift["b"]),
               "-o", "unused.mkv", "--dry-run", "--stretch-mode", "timestamps",
               *_DRIFT_ARGS])
    assert rc == 0
    out = capsys.readouterr().out
    assert "have to be re-encoded" not in out
    assert "timestamps scaled by 25/24" in out


@requires_mkvmerge
def test_reference_b_reverses_the_ratio(media_drift, capsys):
    rc = main(["sync", str(media_drift["a"]), str(media_drift["b"]),
               "--reference", "b", "-o", "unused.mkv", "--dry-run", *_DRIFT_ARGS])
    assert rc == 0
    out = capsys.readouterr().out
    assert "24/25" in out  # file A now has to be sped up to match B


@requires_ffmpeg
def test_matching_files_are_left_alone(media, capsys):
    """Drift detection is on by default; it must not invent a ratio out of noise."""
    assert main(["sync", str(media["a"]), str(media["b"]),
                 "-o", "unused.mkv", "--dry-run", "--scan-seconds", "0"]) == 0
    out = capsys.readouterr().out
    assert "stretched by" not in out
    assert "Speed ratio:" not in out


@requires_ffmpeg
def test_tracks_command_shows_frame_rates(media_drift, capsys):
    assert main(["tracks", str(media_drift["a"]), str(media_drift["b"])]) == 0
    out = capsys.readouterr().out
    assert "24fps" in out and "25fps" in out


@requires_mkvmerge
def test_a_fractional_offset_still_muxes(media, tmp_path: Path):
    """mkvmerge takes whole milliseconds only; a measured offset rarely is one."""
    out = tmp_path / "fractional.mkv"
    rc = main([
        "sync", str(media["a"]), str(media["b"]),
        "--offset-ms", "-1700.4", "-o", str(out),
    ])
    assert rc == 0
    assert out.exists()


@requires_mkvmerge
def test_dry_run_writes_nothing(media, tmp_path: Path, capsys):
    out = tmp_path / "never.mkv"
    rc = main([
        "sync", str(media["a"]), str(media["b"]),
        "--offset-ms", "-1700", "--dry-run", "-o", str(out),
    ])
    assert rc == 0
    assert not out.exists()
    assert "mkvmerge" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# compare: telling apart two same-language tracks that are really different dubs


def _similarity(capsys, argv: list[str]) -> tuple[float, str]:
    assert main(["compare", *argv]) == 0
    out = capsys.readouterr().out
    m = re.search(r"Similarity: ([\d.]+)", out)
    assert m, out
    return float(m.group(1)), out


@requires_ffmpeg
def test_compare_same_dub_scores_high(media_compare_same_dub, capsys):
    sim, out = _similarity(capsys, [
        str(media_compare_same_dub["a"]), str(media_compare_same_dub["b"]),
        "--track-a", "0", "--track-b", "0",
    ])
    assert sim >= 0.7
    # B's content already lags A's, so the detected offset advances it.
    assert "advanced" in out
    assert f"{COMPARE_OFFSET_S * 1000:.1f} ms" in out


@requires_ffmpeg
def test_compare_different_dubs_scores_meaningfully_lower(media_compare_different_dubs, capsys):
    sim, _ = _similarity(capsys, [
        str(media_compare_different_dubs["a"]), str(media_compare_different_dubs["b"]),
        "--track-a", "0", "--track-b", "0",
    ])
    assert sim <= 0.6


@requires_ffmpeg
def test_compare_same_dub_beats_different_dubs(
    media_compare_same_dub, media_compare_different_dubs, capsys
):
    same, _ = _similarity(capsys, [
        str(media_compare_same_dub["a"]), str(media_compare_same_dub["b"]),
        "--track-a", "0", "--track-b", "0",
    ])
    different, _ = _similarity(capsys, [
        str(media_compare_different_dubs["a"]), str(media_compare_different_dubs["b"]),
        "--track-a", "0", "--track-b", "0",
    ])
    assert same > different


@requires_ffmpeg
def test_compare_accepts_manual_offset(media_compare_same_dub, capsys):
    # B's content already lags A's by COMPARE_OFFSET_S, so aligning it means
    # advancing it -- a negative offset, same convention as `sync --offset-ms`.
    sim, out = _similarity(capsys, [
        str(media_compare_same_dub["a"]), str(media_compare_same_dub["b"]),
        "--track-a", "0", "--track-b", "0",
        "--offset-ms", str(-COMPARE_OFFSET_S * 1000),
    ])
    assert "Using manual offset" in out
    assert sim >= 0.7


@requires_ffmpeg
def test_compare_json_output(media_compare_same_dub, capsys):
    assert main([
        "compare", str(media_compare_same_dub["a"]), str(media_compare_same_dub["b"]),
        "--track-a", "0", "--track-b", "0", "--json",
    ]) == 0
    out = capsys.readouterr().out
    payload = None
    for line in out.splitlines():
        line = line.strip()
        if line.startswith("{"):
            payload = json.loads(line)
    assert payload is not None, out
    assert payload["similarity"] >= 0.7
    assert payload["track_a"] == "a:0" and payload["track_b"] == "a:0"


@requires_ffmpeg
def test_compare_bad_track_spec_fails(media_compare_same_dub):
    rc = main([
        "compare", str(media_compare_same_dub["a"]), str(media_compare_same_dub["b"]),
        "--track-a", "9", "--track-b", "0",
    ])
    assert rc != 0


def test_compare_requires_both_track_selectors():
    # argparse rejects the missing --track-a/--track-b before any file is touched
    with pytest.raises(SystemExit):
        main(["compare", "a.mkv", "b.mkv"])
