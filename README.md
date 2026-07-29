# audio-sync

Sync audio and subtitle tracks between two versions of the same video — e.g.
merge the German dub and subtitles from one release into another release of
the same movie — with automatic offset detection.

Given file **A** and file **B**, you pick which one is the timing
**reference**. The tool measures how far the other file's audio is shifted
relative to the reference by cross-correlating the two audio tracks, then
muxes the tracks you selected from both files into one output, shifting
**every** track taken from the non-reference file (audio *and* subtitles) by
the measured amount. FFmpeg decodes audio for the offset analysis, and
**mkvmerge** (MKVToolNix) does the final merge with a clean per-track
`--sync` delay — streams are copied, never re-encoded, and tracks from the
shifted file come through intact.

It works across different-language dubs: the comparison uses log-compressed
loudness envelopes, which line up on music, effects and mix dynamics even
when the dialogue differs.

Foreign releases often keep the original audio next to their dub. When both
files carry a track in the *same* language, that pair is detected and
correlated automatically — dialogue then lines up too, not just music and
effects, which makes the match considerably sharper. You can also name the
correlation track of each file yourself (`--track-a` / `--track-b`).

Built for big files (design target: 2–25 GB):

- Audio is streamed out of FFmpeg and reduced on the fly to a ~100 Hz
  envelope — a 3-hour movie collapses to a few MB of floats; the video is
  never decoded.
- By default only the first 10 minutes are scanned for the offset
  (`--scan-seconds`, `0` = whole file).
- The final mux is a pure stream copy, so memory use stays flat.

## Requirements

- Python ≥ 3.10 with `numpy`
- FFmpeg (`ffmpeg` and `ffprobe` on `PATH`) — used for offset analysis
- MKVToolNix (`mkvmerge` on `PATH`) — used for the final merge

```sh
pip install .
```

### Docker (no local install)

If you'd rather not install FFmpeg, MKVToolNix and Python yourself, run
everything in a container. The image bundles all of them.

```sh
docker build -t audio-sync .
```

Mount the folder holding your media at `/data` (the container's working
directory) and pass plain file names. The entrypoint is the `audio-sync`
command itself, so everything after the image name is just its arguments:

```sh
# list tracks
docker run --rm -v "$PWD:/data" audio-sync tracks movie-eng.mkv movie-ger.mkv

# sync and merge (output lands next to your inputs)
docker run --rm -v "$PWD:/data" audio-sync \
    sync movie-eng.mkv movie-ger.mkv -o merged.mkv
```

Or with Docker Compose (put your files in `./media`):

```sh
docker compose run --rm audio-sync sync fileA.mkv fileB.mkv -o merged.mkv
```

## Usage

Inspect the tracks of your files first:

```sh
audio-sync tracks movie-eng.mkv movie-ger.mkv
```

Basic sync — file A is the reference, keep everything (video from A, all
audio and subtitles from both):

```sh
audio-sync sync movie-eng.mkv movie-ger.mkv -o merged.mkv
```

Typical dub-merge — keep A's video/audio/subs and add only the German audio
and subtitles from B:

```sh
audio-sync sync movie-eng.mkv movie-ger.mkv \
    --keep a:v,a:a,a:s,b:a:ger,b:s \
    -o merged.mkv
```

### Choosing what gets correlated

The offset is measured between **one audio track of each file**. If the
German release also carries the original English audio, correlating English
against English is the most reliable pairing — and it is what happens by
default: when the two files share an audio language, that pair is picked
automatically (`audio-sync tracks A B` lists the languages they have in
common).

Pick the pair explicitly when the automatic choice is not what you want:

```sh
# same language in both files (here: the original audio each one kept)
audio-sync sync movie-eng.mkv movie-ger.mkv --sync-track eng -o merged.mkv

# per file: A's English against B's second audio track
audio-sync sync movie-eng.mkv movie-ger.mkv --track-a eng --track-b 1 -o merged.mkv
```

`--track-a` / `--track-b` always refer to file A and file B, independently of
which file is the timing reference. Naming only one side is enough: the other
file is then matched by that track's language when it has it. A selector is
either a per-type index (`0`, `1`, …) or a language code (`eng`).

The correlation track only decides *how the offset is measured* — which
tracks end up in the output is `--keep` / `--discard`, and the shift applies
to every track taken from the non-reference file.

### Options (`sync`)

| Option | Meaning |
| --- | --- |
| `-r, --reference {a,b}` | Which file is the timing reference (default `a`). Its tracks are untouched; the other file's tracks are shifted. |
| `--track-a SEL` | Audio track of file A used for correlation: index (`0`, `1`, …) or language code (`eng`). |
| `--track-b SEL` | Audio track of file B used for correlation. |
| `--sync-track SEL` | Same selector for both files; shorthand for `--track-a SEL --track-b SEL`. |
| `--ref-track SEL` / `--other-track SEL` | Deprecated aliases anchored to the reference role rather than the file; still accepted. |
| `-o, --output FILE` | Output file name (default `output.mkv`). mkvmerge writes Matroska only, so use a `.mkv`/`.mka`/`.mks`/`.webm` extension. |
| `--keep SPECS` | Comma-separated tracks to include; replaces the default selection. |
| `--discard SPECS` | Comma-separated tracks to drop from the default selection. |
| `--offset-ms MS` | Skip analysis and use this shift (positive = delay the other file). |
| `--scan-seconds S` | How much audio to analyze (default 600; `0` = whole file). |
| `--max-offset S` | Constrain the offset search to ±S seconds. |
| `--hop-ms MS` | Coarse envelope resolution (default 10 ms). |
| `--no-refine` | Skip the second, 1 ms-resolution pass. |
| `--dry-run` | Print the analysis and the mkvmerge command without writing anything. |

### Track specs (`--keep` / `--discard`)

`FILE:TYPE[:SEL]` — `FILE` is `a` or `b`, `TYPE` is `v`/`a`/`s` (video /
audio / subtitle), `SEL` is a per-type index or a language code. Omit `SEL`
to match all tracks of that type.

Examples: `a:v:0` (A's first video), `b:a:jpn` (B's Japanese audio), `b:s`
(all of B's subtitles).

Default selection when neither option is given: video from the reference
file, plus all audio and subtitle tracks from both files. `--discard`
removes from that default; `--keep` replaces it entirely.

## How the offset is found

0. One audio track per file is chosen for the comparison: the explicit
   selectors if given, otherwise the first language the two files have in
   common, otherwise each file's first audio track.
1. Both correlation tracks are decoded (mono, 8 kHz) through
   `aresample=first_pts=0`, so container-level delays count, and reduced to
   RMS loudness envelopes (10 ms hops).
2. The envelopes are log-compressed, normalized, and FFT-cross-correlated;
   the peak gives the coarse offset, and the peak's sharpness a confidence
   score (a warning is printed when the match looks weak).
3. A refinement pass re-runs the correlation at 1 ms resolution over a
   ~60 s window centered in the overlap.
4. mkvmerge applies the shift with a per-track `--sync` on every track taken
   from the non-reference file, so all its tracks — audio and subtitles —
   move together while stream data is copied bit-exact.

## Development

```sh
pip install -e .[dev]
python -m pytest
```

The integration tests generate small synthetic "two dubs of the same movie"
files with FFmpeg and verify the detected offset and the alignment of the
muxed output. The muxing tests additionally require `mkvmerge`.
