# audio-sync in a container: bundles FFmpeg (offset analysis) and MKVToolNix
# (the final merge) so nothing has to be installed on the host.
FROM python:3.12-slim

# System tools the CLI shells out to.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg mkvtoolnix \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install dependencies first so they stay cached when only the source changes.
COPY pyproject.toml README.md ./
COPY audiosync ./audiosync
RUN pip install --no-cache-dir .

# Media is mounted here; relative paths in commands resolve against it.
WORKDIR /data

ENTRYPOINT ["audio-sync"]
CMD ["--help"]
