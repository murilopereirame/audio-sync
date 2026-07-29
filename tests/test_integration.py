"""End-to-end tests against real ffmpeg-generated media."""

import re
from pathlib import Path

import pytest

from audiosync.analysis import extract_envelope, find_offset
from audiosync.cli import main
from audiosync.probe import probe
from tests.conftest import (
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
