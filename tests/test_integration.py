"""End-to-end tests against real ffmpeg-generated media."""

import re
from pathlib import Path

import pytest

from audiosync.analysis import extract_envelope, find_offset
from audiosync.cli import main
from audiosync.probe import probe
from tests.conftest import (
    DRIFT_DELAY_S,
    DRIFT_RATIO,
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
# Drift: the offset changes as the file plays


def _alignment(path: str, windows) -> list[float]:
    """Residual offset between the output's two audio tracks in each window."""
    out = []
    for start, dur in windows:
        env_ref = extract_envelope(path, 0, duration=dur, start=start)
        env_other = extract_envelope(path, 1, duration=dur, start=start)
        out.append(find_offset(env_ref, env_other, 0.01, max_lag_s=20.0).offset)
    return out


@requires_mkvmerge
def test_drift_is_measured_and_corrected(media_drift, capsys):
    assert main([
        "sync", str(media_drift["a"]), str(media_drift["b"]),
        "--scan-seconds", "60", "--dry-run",
    ]) == 0
    out = capsys.readouterr().out
    assert "Drift detected" in out
    # Every probe must land, including the ones at the very edges of the file
    # where the search window runs out of material on one side.
    assert "no usable match" not in out
    assert "Probes used: 9/9" in out

    # B runs DRIFT_RATIO times fast, so its timestamps must be multiplied by it
    syncs = re.findall(r"--sync (\d+):(-?\d+),([\d.]+)/([\d.]+)", out)
    assert len(syncs) == 2, out  # B's audio *and* its subtitles, both corrected
    assert len({(tid_args[1:]) for tid_args in syncs}) == 1  # with the same correction
    _, delay_ms, num, den = syncs[0]
    assert float(num) / float(den) == pytest.approx(DRIFT_RATIO, rel=1e-3)
    assert int(delay_ms) / 1000.0 == pytest.approx(DRIFT_DELAY_S, abs=0.05)


@requires_mkvmerge
def test_drifting_tracks_stay_aligned_to_the_end(media_drift, tmp_path: Path):
    out = tmp_path / "drift_fixed.mkv"
    assert main([
        "sync", str(media_drift["a"]), str(media_drift["b"]),
        "--scan-seconds", "60", "-o", str(out),
    ]) == 0
    windows = [(5.0, 40.0), (130.0, 40.0), (250.0, 40.0)]
    residuals = _alignment(str(out), windows)
    assert all(abs(r) <= 0.05 for r in residuals), residuals


@requires_mkvmerge
def test_without_drift_correction_the_end_runs_away(media_drift, tmp_path: Path):
    """The control: a single delay cannot hold both ends of a drifting file."""
    out = tmp_path / "drift_flat.mkv"
    assert main([
        "sync", str(media_drift["a"]), str(media_drift["b"]),
        "--scan-seconds", "60", "--drift", "off", "-o", str(out),
    ]) == 0
    start, _, end = _alignment(str(out), [(5.0, 40.0), (130.0, 40.0), (250.0, 40.0)])
    assert abs(end - start) > 1.5


@requires_mkvmerge
def test_steady_files_are_not_given_a_bogus_stretch(media_steady, capsys, tmp_path: Path):
    """A long file with a plain constant offset must come out as a plain delay."""
    out = tmp_path / "steady.mkv"
    assert main([
        "sync", str(media_steady["a"]), str(media_steady["b"]),
        "--scan-seconds", "60", "-o", str(out),
    ]) == 0
    printed = capsys.readouterr().out
    assert "No significant drift" in printed
    assert re.search(r"--sync 1:-?\d+ ", printed), printed  # no ",o/p" factor
    residuals = _alignment(str(out), [(5.0, 40.0), (250.0, 40.0)])
    assert all(abs(r) <= 0.05 for r in residuals), residuals


@requires_mkvmerge
def test_an_edit_is_not_mistaken_for_a_speed_difference(media_edit, capsys):
    """A step in the offset must produce a delay and an explanation, not a stretch."""
    assert main([
        "sync", str(media_edit["a"]), str(media_edit["b"]),
        "--scan-seconds", "60", "--dry-run",
    ]) == 0
    printed = capsys.readouterr().out
    assert "not along a straight line" in printed
    assert "differ by an edit" in printed
    assert re.search(r"--sync 1:-?\d+ ", printed), printed  # a plain delay, no factor


@requires_ffmpeg
def test_tracks_command_flags_a_frame_rate_difference(media_fps, capsys):
    assert main(["tracks", str(media_fps["a"]), str(media_fps["b"])]) == 0
    out = capsys.readouterr().out
    assert "different frame rates" in out
    assert "25 vs 23.976 fps" in out
    assert "960/1001" in out  # 23.976/25, the ratio B's timestamps need


@requires_mkvmerge
def test_frame_rate_divergence_is_measured_and_snapped(media_fps, tmp_path: Path, capsys):
    out = tmp_path / "fps.mkv"
    assert main([
        "sync", str(media_fps["a"]), str(media_fps["b"]),
        "--scan-seconds", "60", "-o", str(out),
    ]) == 0
    printed = capsys.readouterr().out
    assert "Frame rates differ" in printed
    assert "Drift detected" in printed
    # The measurement has to land on the exact frame-rate ratio, not a fitted
    # approximation of it, so the correction holds for the whole runtime.
    m = re.search(r"--sync 1:(-?\d+),960/1001", printed)
    assert m, printed
    # displacement = the delay applied after the stretch, i.e. DRIFT_DELAY_S
    assert int(m.group(1)) / 1000.0 == pytest.approx(DRIFT_DELAY_S, abs=0.05)
    residuals = _alignment(str(out), [(5.0, 40.0), (140.0, 40.0), (250.0, 40.0)])
    assert all(abs(r) <= 0.05 for r in residuals), residuals


@requires_mkvmerge
def test_speed_ratio_fps_uses_the_frame_rates(media_fps, capsys):
    assert main([
        "sync", str(media_fps["a"]), str(media_fps["b"]),
        "--offset-ms", "1000", "--speed-ratio", "fps", "--dry-run",
    ]) == 0
    out = capsys.readouterr().out
    # --offset-ms is the offset at the start of the file; mkvmerge's delay is
    # applied after the stretch, so it is that offset times the ratio.
    assert f"--sync 1:{round(1000 * 960 / 1001)},960/1001" in out
    assert "Tracking the offset" not in out


@requires_mkvmerge
def test_manual_speed_ratio_skips_the_analysis(media_drift, capsys):
    assert main([
        "sync", str(media_drift["a"]), str(media_drift["b"]),
        "--speed-ratio", "1001/1000", "--offset-ms", "250", "--dry-run",
    ]) == 0
    out = capsys.readouterr().out
    assert "--sync 1:250,1001/1000" in out
    assert "Tracking the offset" not in out


@requires_mkvmerge
def test_short_files_fall_back_to_a_single_offset(media, tmp_path: Path, capsys):
    out = tmp_path / "short.mkv"
    assert main([
        "sync", str(media["a"]), str(media["b"]),
        "--scan-seconds", "0", "--dry-run", "-o", str(out),
    ]) == 0
    printed = capsys.readouterr().out
    assert "too short for a drift analysis" in printed
    assert re.search(r"--sync 1:-?\d+ ", printed), printed  # a plain delay, no factor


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
