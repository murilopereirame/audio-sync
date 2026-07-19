"""End-to-end tests against real ffmpeg-generated media."""

from pathlib import Path

import pytest

from audiosync.analysis import extract_envelope, find_offset
from audiosync.cli import main
from audiosync.probe import probe
from tests.conftest import OFFSET_S, requires_ffmpeg, requires_mkvmerge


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
def test_dry_run_writes_nothing(media, tmp_path: Path, capsys):
    out = tmp_path / "never.mkv"
    rc = main([
        "sync", str(media["a"]), str(media["b"]),
        "--offset-ms", "-1700", "--dry-run", "-o", str(out),
    ])
    assert rc == 0
    assert not out.exists()
    assert "mkvmerge" in capsys.readouterr().out
