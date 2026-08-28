FROM python:3.12-slim

# ffmpeg/ffprobe are required system binaries for deterministic video/audio
# evidence extraction (src/media/video.py, src/media/audio.py).
RUN apt-get update && \
    apt-get install -y --no-install-recommends ffmpeg && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Default command runs the full pipeline. Override with `pytest -q` to run tests.
CMD ["python", "run.py"]
