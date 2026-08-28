"""Deterministic video evidence extraction via ffprobe (metadata only).

We deliberately do NOT do frame-by-frame or scene-cut analysis: an early
spike test on the supplied handheld phone footage showed naive scene-change
detection (ffmpeg's `select='gt(scene,X)'`) producing 100+ false "cuts" in a
single continuous 68-second take due to camera shake -- an unreliable signal
that would violate the "no unsupported inference" principle if presented as
evidence of editing pace. So video evidence here is limited to what ffprobe
can measure with certainty: duration, resolution, orientation, fps, codec.

Two representative timestamps (10% and 50% into the clip) are recorded as
"sampled_at" markers for provenance/documentation purposes (per the media
selection strategy required by the brief), even though we are not doing
frame-level pixel analysis on them in this version -- this keeps the hook
in place for a future LLM-vision or frame-sampling enhancement without
overclaiming today.
"""
from __future__ import annotations

import json
import logging
import subprocess
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass
class VideoObservation:
    source_file: str
    duration_seconds: float | None
    width: int | None
    height: int | None
    orientation: str  # "vertical" | "horizontal" | "square" | "unknown"
    fps: float | None
    codec: str | None
    readable: bool
    sampled_timestamps: list[str]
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


def _fmt_ts(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    return f"{m:02d}:{s:02d}"


def analyze_video(path: Path) -> VideoObservation:
    data = _run_ffprobe(path)
    if data is None:
        return VideoObservation(
            source_file=path.name, duration_seconds=None, width=None, height=None,
            orientation="unknown", fps=None, codec=None, readable=False,
            sampled_timestamps=[], error="ffprobe could not read this file",
        )

    fmt = data.get("format", {})
    duration = float(fmt["duration"]) if fmt.get("duration") else None

    video_stream = next(
        (s for s in data.get("streams", []) if s.get("codec_type") == "video"), None
    )
    width = height = None
    fps = None
    codec = None
    orientation = "unknown"
    if video_stream:
        width = video_stream.get("width")
        height = video_stream.get("height")
        codec = video_stream.get("codec_name")
        rate = video_stream.get("r_frame_rate", "0/1")
        try:
            num, den = rate.split("/")
            fps = round(float(num) / float(den), 2) if float(den) else None
        except (ValueError, ZeroDivisionError):
            fps = None
        if width and height:
            ratio = width / height
            if abs(ratio - 1.0) < 0.05:
                orientation = "square"
            else:
                orientation = "horizontal" if ratio > 1.0 else "vertical"

    sampled = []
    if duration:
        sampled = [_fmt_ts(duration * 0.1), _fmt_ts(duration * 0.5)]

    return VideoObservation(
        source_file=path.name,
        duration_seconds=round(duration, 2) if duration else None,
        width=width, height=height, orientation=orientation, fps=fps, codec=codec,
        readable=True, sampled_timestamps=sampled,
    )


def observation_sentence(obs: VideoObservation) -> str:
    if not obs.readable:
        return f"Video file could not be probed ({obs.error})."
    dur = f"{obs.duration_seconds:.0f}s" if obs.duration_seconds else "unknown duration"
    res = f"{obs.width}x{obs.height}" if obs.width else "unknown resolution"
    return f"{obs.orientation.capitalize()} video, {dur}, {res}, {obs.fps or '?'} fps."
