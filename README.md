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

When the two releases run at **different frame rates**, a delay alone is not
enough — they play at different speeds, so they pull apart as the film goes
on. That is detected and undone too; see [Different frame
rates](#different-frame-rates-drift).

Foreign releases often keep the original audio next to their dub. When both
files carry a track in the *same* language, that pair is detected and
correlated automatically — dialogue then lines up too, not just music and
effects, which makes the match considerably sharper. You can also name the
correlation track of each file yourself (`--track-a` / `--track-b`).

A separate `compare` command answers a different question: given two
same-language tracks that ffprobe can't otherwise tell apart, are they
*the same recording* or two different dubs? See
[`compare`](#compare-telling-apart-two-same-language-tracks).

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

### Different frame rates (drift)

A film shot at 24 fps and issued on PAL at 25 fps is not re-timed, it is
*played faster*: 100 minutes become 96. Merge a track from one into the other
and no single delay can hold — line up the opening and you are two and a half
minutes out by the end. Same story for 23.976 vs 25, and for the 0.1 %
difference between 24 and 23.976.

audio-sync measures that ratio and undoes it. By default (`--drift auto`) it:

1. compares the two files' frame rates and runtimes, and tries the standard
   conversion ratios (25/24, 25/23.976, 1.001, …) against the audio;
2. re-measures the offset at five points spread across the whole file and
   fits a line through them — the slope *is* the speed ratio, pinned down to
   about a millisecond per hour;
3. snaps the result to the exact rational ratio when it matches a standard
   conversion, so the correction never accumulates a rounding error;
4. applies it only if it is worth applying: more than `--drift-min-ms` of
   total drift, and statistically solid.

Files that really do share a timeline are left alone, and `--drift off`
restores the plain single-delay behaviour.

```sh
# nothing to do differently: a 25 fps dub merged into a 23.976 fps release
audio-sync sync movie-23.976.mkv movie-pal-25.mkv --keep a:v,a:a,b:a:ger,b:s -o merged.mkv

# the metadata lies, or there is no video to read it from
audio-sync sync A.mkv B.mkv --fps-a 23.976 --fps-b 25 -o merged.mkv

# skip detection entirely
audio-sync sync A.mkv B.mkv --speed-ratio 25/24 -o merged.mkv
```

What each kind of track gets:

| Track | How it is conformed |
| --- | --- |
| Subtitles | Timestamps scaled by the exact ratio (`--sync TID:delay,25/24`). Lossless — a subtitle *is* a pair of timestamps. |
| Audio | Decoded, resampled to the new length and re-encoded (`--stretch-mode`). This is the only way to keep it sample-accurate. |
| Video | Copied untouched. The reference file's video defines the timeline; video taken from the *other* file is retimed by the muxer, still without re-encoding. |

Audio is the one that has to be re-encoded, and there is a choice about pitch:

- `--stretch-mode resample` (the default) plays the samples at a different
  rate, exactly reversing the speed conversion that caused the drift. The
  pitch follows — which is what you want for a PAL dub, since it puts the
  voices back to the pitch they were recorded at.
- `--stretch-mode tempo` time-stretches instead and leaves the pitch where it
  is, for when the dub already sounds right and only its length is wrong.
- `--stretch-mode timestamps` re-encodes nothing and lets the muxer scale the
  audio timestamps as well. Cheap and lossless, but the blocks then claim a
  duration that does not match the samples inside them and the player has to
  paper over the difference for the whole film. Fine for a ratio of a few ms
  per hour, poor at PAL scale.

`--stretch-codec` picks the codec for the re-encode (default `flac`, so no
further quality is lost; `opus`, `eac3` and friends are far smaller).

Nothing about sync requires re-encoding the video. If a player of yours
insists on a constant, standard frame rate, `--video-fps 23.976` will
re-encode it anyway — that is a slow, lossy pass over the whole film, and it
does not change the timeline, so use it only when a device demands it.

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

Speed / frame rate:

| Option | Meaning |
| --- | --- |
| `--drift {auto,on,off}` | Detect a speed difference (default `auto`). `on` also sweeps every plausible ratio, for conversions no standard frame rate explains; `off` assumes a constant delay. |
| `--speed-ratio RATIO` | Skip detection and stretch by this factor, e.g. `25/24`. |
| `--fps-a FPS` / `--fps-b FPS` | Frame rate of each file, when the metadata is wrong or missing. |
| `--drift-min-ms MS` | Ignore a speed difference adding up to less than this over the file (default 100). |
| `--drift-anchors N` | How many points across the file the offset is re-measured at (default 5). |
| `--drift-window S` | Length of each of those windows (default 30 s). |
| `--drift-search S` | How far around its predicted position each measurement may look. |
| `--stretch-mode MODE` | `auto` / `resample` / `tempo` / `timestamps` — how audio is conformed. |
| `--stretch-codec CODEC` | Codec for re-encoded audio (default `flac`). |
| `--stretch-bitrate RATE` | Bitrate for a lossy `--stretch-codec`, e.g. `448k`. |
| `--video-fps FPS` | Re-encode the output video to this constant frame rate (not needed for sync). |
| `--video-encoder` / `--video-crf` / `--video-preset` | Encoder settings for `--video-fps`. |
| `--temp-dir DIR` / `--keep-temp` | Where re-encoded tracks are written, and whether they survive. |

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
4. Unless `--drift off`, the offset is then re-measured at several points
   spread across the whole file. Fitting a line through those measurements
   separates "the dub starts 2 s late" (a constant delay) from "the dub runs
   4 % fast" (a speed difference); the slope is the speed ratio and the
   intercept is the delay. A ratio close to a standard frame-rate conversion
   is snapped to the exact rational form.
5. mkvmerge applies the shift with a per-track `--sync` on every track taken
   from the non-reference file, so all its tracks — audio and subtitles —
   move together while stream data is copied bit-exact. When a speed ratio
   applies, the same `--sync` carries it for subtitles and video, and the
   audio is resampled to its new length by FFmpeg first.

The whole relation between the two files is `t_ref = scale × t_other +
offset`; `scale = 1` is the ordinary case and everything above is about
finding out when it is not.

## `compare`: telling apart two same-language tracks

`sync`'s envelope correlation is deliberately robust across different dubs —
music, effects and mix dynamics line up even when the dialogue does not —
which is exactly what makes it useless for a narrower question: are these
*two same-language tracks* the same recording, or two different dubs that
just happen to share a language tag (no region, no distinguishing title —
the one case ffprobe genuinely can't settle)? `compare` answers that:

```sh
audio-sync compare movie-a.mkv movie-b.mkv --track-a 0 --track-b 1
```

It aligns the two tracks the same way `sync` does (envelope correlation,
then a 1 ms refinement pass — or skip that with `--offset-ms` if you already
know the offset), then looks at the **raw waveform**, not the envelope, in
several short windows spread across the overlap, and reports a
`Similarity: 0.NN` line (`0.0` nothing alike, `1.0` the same recording) —
the one line meant to be machine-parsed; everything else on stdout is for a
human reading the log. Two encodes of the same dub correlate highly in
nearly every window; two different dubs only correlate where they share
music or effects, not during dialogue, which a per-window aggregate (the
median) picks up on far better than a single whole-file number would.

```sh
# machine-readable
audio-sync compare movie-a.mkv movie-b.mkv --track-a 0 --track-b 1 --json
# {"similarity": 0.42, "offset_ms": -430.0, "windows_used": 9, ...}
```

Options (`compare`):

| Option | Meaning |
| --- | --- |
| `--track-a SEL` / `--track-b SEL` | Audio track of each file to compare (required): index (`0`, `1`, …) or language code (`eng`). |
| `--offset-ms MS` | Skip offset detection and shift file B's track by this many ms before comparing (positive = delay), same sign convention as `sync --offset-ms`. |
| `--scan-seconds S` | How much of each file the comparison windows are spread across; `0` = whole file (default 120 — this only ever runs on a handful of already-short-listed pairs, not every job). |
| `--sample-rate HZ` | Analysis decode rate (default 32000 — higher than `sync`'s 8000, since this needs the dialogue detail an envelope comparison throws away). |
| `--max-offset S` | Constrain the offset search to ±S seconds. |
| `--window-seconds S` | Length of each comparison window (default 3). |
| `--windows N` | How many windows are compared and aggregated (default 9). |
| `--json` | Also print a single-line JSON object (`similarity`, `offset_ms`, `windows_used`/`windows_total`, `sample_rate`, `track_a`, `track_b`). |

Exit code is `0` on success and non-zero on failure (bad track spec, no
usable comparison window, an ffmpeg error), the same convention as `sync`
and `tracks` — a caller that doesn't have `compare` available, or gets a
non-zero exit from it, can safely fall back to whatever it did before.

There's no one right threshold — it depends how conservative you want to be
about calling two tracks "the same". As a starting point, something in the
`0.6`–`0.7` range comfortably separates "same dub, re-encoded" from
"different dub, same film" in manual testing; tune it against your own
material before relying on it.

## Development

```sh
pip install -e .[dev]
python -m pytest
```

The integration tests generate small synthetic "two dubs of the same movie"
files with FFmpeg and verify the detected offset and the alignment of the
muxed output. One fixture is a synthetic PAL speedup — same material, 24 fps
against 25 fps — used to check that the ratio is recovered exactly and that
the merged output still lines up at the *end* of the file, not just at the
start. Two more fixtures back the `compare` tests: same shared background
and either identical or independent "dialogue", to check that a same-dub
pair scores high and a different-dub pair scores meaningfully lower. The
muxing tests additionally require `mkvmerge`.
