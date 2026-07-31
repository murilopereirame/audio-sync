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

The offset is not assumed to be constant. Releases that run at slightly
different speeds start in sync and slide apart as they play, so the offset is
measured at points spread over the **whole runtime** and corrected with a
timestamp stretch that holds from the first minute to the last — see
[Drift](#drift-tracks-that-slowly-run-away) below.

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
- By default only the first 10 minutes are scanned for the coarse offset
  (`--scan-seconds`, `0` = whole file); the drift probes then decode nine
  30-second windows spread over the runtime, not the whole file.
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

### Drift: tracks that slowly run away

If a track is fine at the start of the movie and progressively further off
later, the two files do not share a constant offset — they run at slightly
different **speeds**, and the error grows the longer they play. No single
delay can fix that: line up the opening and the ending is wrong, line up the
ending and the opening is wrong. Usual causes:

| Cause | Speed difference | Error after 2 h |
| --- | --- | --- |
| PAL speed-up (24 fps film released at 25 fps) | 4.17 % (`25/24`) | 5 minutes |
| 25 fps vs 23.976 fps | 4.27 % (`1001/960`) | 5 minutes |
| NTSC pulldown, 24 vs 23.976 fps | 0.1 % (`1001/1000`) | 7 seconds |
| Audio resampled/re-encoded with a sloppy clock | a few ppm | 1–2 seconds |

This is measured, not guessed. `sync` probes the offset at nine points
spread across the whole file (`--drift-probes`), fits `offset(t) = offset0 +
rate · t` to the measurements with an outlier-tolerant fit, and prints what
it found:

```
Tracking the offset across the file (9 probes x 30 s)...
  0:00:16   offset    +720.0 ms   (peak ratio 2.60)
  0:01:23   offset   -2052.6 ms   (peak ratio 3.76)
  ...
  0:04:45   offset  -10602.0 ms   (peak ratio 7.26)
Probes used: 8/9; residuals 2 ms rms, 4 ms max
Drift detected: -2.563 s per minute (-42708 ppm) — file B plays 4.096% too slow.
  speed ratio 960/1001, 23.976 -> 25 fps; its timestamps get multiplied by it,
  so the correction holds for the whole runtime.
```

The correction is one `mkvmerge --sync TID:d,o/p` per track, which retimes it
as `t_out = t_src × o/p + d`. Audio and subtitles from the shifted file get
the same treatment, and the stream data is still copied bit-exact — no
re-encoding, no quality loss.

When the measured rate matches a standard ratio (`25/24`, `1001/1000`,
`1001/960`, …) it is **snapped** to that exact fraction, so the correction is
right for the whole runtime instead of only for the sampled part.

**Different frame rates.** When the two files' video streams have different
frame rates, that ratio (`fps_other / fps_ref`) is offered to the fit as a
candidate and reported up front — `audio-sync tracks A B` points it out too.
It is only a hypothesis: files often differ in frame rate while their audio
still runs at the same speed, so it is used only if the measurements back it
up. To apply it without measuring anything, use `--speed-ratio fps`.

Nothing is stretched unless the drift is real: below 50 ms across the whole
file the tool reports "no significant drift" and applies a plain delay.

```sh
# normal use: drift is measured and corrected automatically
audio-sync sync movie-eng.mkv movie-ger.mkv -o merged.mkv

# measure only, apply nothing
audio-sync sync movie-eng.mkv movie-ger.mkv --dry-run -o merged.mkv

# you already know it is a PAL speed-up, and the start offset
audio-sync sync film.mkv pal-dub.mkv --speed-ratio 25/24 --offset-ms -120 -o merged.mkv

# take the ratio from the two files' frame rates
audio-sync sync film.mkv other.mkv --speed-ratio fps -o merged.mkv

# skip the extra probing (faster; assumes a constant offset)
audio-sync sync movie-eng.mkv movie-ger.mkv --drift off -o merged.mkv
```

If the measured offsets do not fall on a straight line, the tool says so: the
two releases probably differ by an **edit** — an extra scene, an ad break, a
different intro — which shifts everything after it by a fixed amount. The
linear correction still removes the trend, and the per-probe table shows
where the jump is so you can cut the file there if you want to fix it fully.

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
| `--offset-ms MS` | Skip analysis and use this shift (positive = delay the other file). With `--speed-ratio`, this is the offset at the *start* of the file. |
| `--drift {auto,off}` | Measure the offset across the whole file and correct a progressive drift (default `auto`). `off` measures one offset only. |
| `--speed-ratio R` | Skip the drift analysis and stretch the other file's timestamps by `R` — `25/24`, `1001/1000`, `1.0427`, or `fps` to derive it from the two files' frame rates. |
| `--drift-probes N` | How many points across the file are measured (default 9). |
| `--drift-window S` | Length of each probe in seconds (default 30). |
| `--max-drift PCT` | Largest speed difference the search considers, in percent (default 6, covering the 4.17 % PAL speed-up). |
| `--scan-seconds S` | How much audio to analyze for the first, coarse offset (default 600; `0` = whole file). |
| `--max-offset S` | Constrain the offset search to ±S seconds. |
| `--hop-ms MS` | Coarse envelope resolution (default 10 ms). |
| `--no-refine` | Skip the second, 1 ms-resolution pass (only used when drift analysis is off or impossible). |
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
3. That offset is only a seed. Short windows spread over the whole file are
   then correlated one by one, from the beginning to the end, each searched
   around the prediction of the model fitted to everything measured so far —
   so an offset that keeps growing is followed instead of lost, however large
   it gets. Once a speed ratio is known, each window's envelope is time-scaled
   by it before correlating, which un-smears the peak, and every probe is
   re-measured at 1 ms resolution.
4. A robust (Theil–Sen, then trimmed least-squares) fit through those
   measurements gives `offset(t) = offset0 + rate · t`, ignoring probes that
   locked onto the wrong peak. A rate matching a standard speed ratio is
   snapped to the exact fraction.
5. mkvmerge applies the result with a per-track `--sync TID:d,o/p` on every
   track taken from the non-reference file, so all its tracks — audio and
   subtitles — follow the same correction while stream data is copied
   bit-exact.

## Development

```sh
pip install -e .[dev]
python -m pytest
```

The integration tests generate small synthetic "two dubs of the same movie"
files with FFmpeg and verify the detected offset and the alignment of the
muxed output. That includes drifting pairs — one file resampled to run 1 %
fast, and a 25 fps vs 23.976 fps pair — where the output is checked for
alignment at the start, the middle *and* the end. The muxing tests
additionally require `mkvmerge`.
