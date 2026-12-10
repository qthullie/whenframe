# whenframe in a container (docs/TUTORIAL.md, "In a container"). Each release publishes it as
# ghcr.io/qthullie/whenframe; docker build -t whenframe . builds it from this folder.
FROM python:3.12-slim

RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY pyproject.toml README.md LICENSE ./
COPY whenframe ./whenframe
RUN pip install --no-cache-dir ".[fast]" && rm -rf /src

# the index and the downloaded model live in /data, the videos are mounted read-only in /videos
ENV WHENFRAME_LIBRARY=/data/library WHENFRAME_CACHE=/data/cache PYTHONUNBUFFERED=1
VOLUME /data
EXPOSE 8765
WORKDIR /data
ENTRYPOINT ["whenframe"]
CMD ["serve", "--host", "0.0.0.0", "--watch", "/videos"]
