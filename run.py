#!/usr/bin/env python3
"""Single documented entry point for the assessment.

Usage:
    python run.py

Equivalent to:
    python -m src.pipeline

Generates outputs/artist_intelligence.jsonl, outputs/recommendations.json,
and outputs/updated_recommendation.json, then validates all three.
"""
from src.pipeline import run

if __name__ == "__main__":
    run()
