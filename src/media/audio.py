"""Deterministic audio evidence extraction.

Uses ffprobe for container/stream metadata (duration, channels, sample rate,
bitrate) and ffmpeg's `volumedetect` filter for a single-pass loudness
analysis (mean/max volume -> dynamic range). Both are fast, deterministic,
and require no network access or LLM call.

We explicitly do NOT attempt tempo/key/genre detection or vocal-vs-instrumental
classification from raw audio -- these would need a real MIR (music
information retrieval) model to be defensible, which is out of scope for a
"no model training/deployment" assessment. Genre/instrumentation claims come
only from profile text (CLAIM_ONLY) or filename hints (weak DIRECT signal,
clearly labelled as filename-derived).
"""
from __future__ import annotations

import json
import logging
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

_VOL_RE = re.compile(r"(mean|max)_volume:\s*(-?\d+\.?\d*)\s*dB")


@dataclass
class AudioObservation:
    source_file: str
    duration_seconds: float | None
    channels: int | None
    sample_rate: int | None
    mean_volume_db: float | None
    max_volume_db: float | None
    dynamic_range_db: float | None
    energy_profile: str  # "steady/controlled" | "dynamic/expressive" | "unknown"
    readable: bool
    error: str | None = None


def _run_ffprobe(path: Path) -> dict | None:
    try:
        proc = subprocess.run(
            [
                "ffprobe", "-v", "error", "-print_format", "json",
                "-show_format", "-show_streams", str(path),
            ],
            capture_output=True, text=True, timeout=30, check=True,
        )
        return json.loads(proc.stdout)
    except (subprocess.SubprocessError, json.JSONDecodeError, FileNotFoundError) as exc:
        logger.warning("ffprobe failed for %s: %s", path, exc)
        return None


def _run_volumedetect(path: Path) -> tuple[float | None, float | None]:
    try:
        proc = subprocess.run(
            ["ffmpeg", "-i", str(path), "-af", "volumedetect", "-f", "null", "-"],
            capture_output=True, text=True, timeout=60,
        )
        text = proc.stderr
        values = dict((m.group(1), float(m.group(2))) for m in _VOL_RE.finditer(text))
        return values.get("mean"), values.get("max")
    except subprocess.SubprocessError as exc:
        logger.warning("volumedetect failed for %s: %s", path, exc)
        return None, None


def _classify_energy(dynamic_range: float | None) -> str:
    if dynamic_range is None:
        return "unknown"
    return "dynamic/expressive" if dynamic_range > 12 else "steady/controlled"


def analyze_audio(path: Path) -> AudioObservation:
    data = _run_ffprobe(path)
    if data is None:
        return AudioObservation(
            source_file=path.name, duration_seconds=None, channels=None, sample_rate=None,
            mean_volume_db=None, max_volume_db=None, dynamic_range_db=None,
            energy_profile="unknown", readable=False, error="ffprobe could not read this file",
        )

    fmt = data.get("format", {})
    duration = float(fmt["duration"]) if fmt.get("duration") else None
    audio_stream = next(
        (s for s in data.get("streams", []) if s.get("codec_type") == "audio"), None
    )
    channels = audio_stream.get("channels") if audio_stream else None
    sample_rate = int(audio_stream["sample_rate"]) if audio_stream and audio_stream.get("sample_rate") else None

    mean_vol, max_vol = _run_volumedetect(path)
    dyn_range = (max_vol - mean_vol) if (mean_vol is not None and max_vol is not None) else None

    return AudioObservation(
        source_file=path.name,
        duration_seconds=round(duration, 2) if duration else None,
        channels=channels,
        sample_rate=sample_rate,
        mean_volume_db=mean_vol,
        max_volume_db=max_vol,
        dynamic_range_db=round(dyn_range, 2) if dyn_range is not None else None,
        energy_profile=_classify_energy(dyn_range),
        readable=True,
    )


def observation_sentence(obs: AudioObservation) -> str:
    if not obs.readable:
        return f"Audio file could not be probed ({obs.error})."
    dur = f"{obs.duration_seconds:.0f}s" if obs.duration_seconds else "unknown duration"
    ch = {1: "mono", 2: "stereo"}.get(obs.channels, f"{obs.channels}-channel" if obs.channels else "unknown channels")
    return f"{dur} {ch} audio, {obs.energy_profile} loudness profile."
