# AI Usage Disclosure

This entire project was built in a single session with Claude (Anthropic) as
an AI coding assistant, per the assessment's explicit permission to use AI
tools. This document is a factual account of that process, not a marketing
summary.

## What the AI tool did
- Inspected the actual uploaded dataset (zips, docx profiles, media files)
  before writing any code, per the assessment's instruction not to assume
  structure.
- Wrote 100% of the source code, tests, and documentation in this repository.
- Designed the schemas, confidence formula, scoring formula, and question-
  selection algorithm, with the reasoning documented inline (docstrings) and
  in `decision_note.md`/`README.md`.
- **Found and fixed six real, non-trivial bugs by actually running the
  pipeline and inspecting output**, rather than assuming the first version
  was correct. In order found:
  1. `capability_match` was 0.0 for every artist/brief pair (format
     requirements like "vertical"/"square" were extracted but never wired
     into the scoring capability set).
  2. `trade_offs` contradicted `why_it_matches` for the same recommendation
     (technical/format capabilities weren't checked against the same
     "claimed or demonstrated" set used elsewhere).
  3. Scoring blended generic technical evidence with core subject-matter
     fit, letting an architecture/interiors photographer outrank the actual
     product photographer for a skincare product-photography brief.
  4. `python-docx` paragraphs with embedded soft line-breaks
     ("Category: X\n Location: Y\n Work preference: Z" as one paragraph
     object) silently broke label parsing for `Location`/`Work preference`
     across 8 of 15 artist profiles -- this also silently broke
     location-based scoring.
  5. A video editor with **zero supplied video files** (the intended
     damaged/incomplete case) scored a perfect 1.0 confidence, because the
     original formula measured evidence *quality* but not whether that
     evidence was *relevant to the claimed category*.
  6. Naive substring keyword matching produced false positives ("act" inside
     "contact", "agra" inside "Instagram"), and a missing `re.MULTILINE` flag
     caused an agency's clarifying question ("...or a proper performance
     slot?") to be mistaken for the hirer's own stated requirement.

  All six are covered by regression tests in `tests/`, and the fixes and
  reasoning are documented in the relevant module docstrings and in
  `README.md`'s "Design trade-offs" section.
- Ran `pytest -q` and `python run.py` repeatedly during development and after
  every fix -- outputs shown to you in this conversation are real command
  output, not illustrative examples.

## What was NOT run/verified
- **Docker**: `docker`/`docker compose` were not available in the build
  sandbox, so `docker compose build`/`run` were never executed. The
  Dockerfile mirrors the exact `pip install -r requirements.txt` /
  `python run.py` / `pytest -q` commands already verified locally, plus a
  standard `apt-get install ffmpeg`, but this has not been end-to-end
  verified and should be tested before you submit.
- **LLM vision hook** (`src/media/llm_vision.py`): implemented, but the build
  sandbox has no network egress to `generativelanguage.googleapis.com` or
  `api.groq.com`, so it has never actually been called against a real API.
  `ENABLE_LLM_VISION` defaults to `false`; the shipped outputs were generated
  entirely by the deterministic path. If you want to demo the LLM path live,
  test it yourself first with a real `GEMINI_API_KEY`.

## What the human (you) should verify before submitting
- Skim `outputs/recommendations.json` and `outputs/updated_recommendation.json`
  yourself and sanity-check the top picks against your own reading of the 4
  briefs -- I've checked them carefully, but a second human read is worth it
  before a live defense.
- Confirm the video-editor `.zip` you uploaded (with some files removed for
  size) is the final version you want reflected in the shipped outputs; if
  you add files back later, re-run `python run.py` to regenerate.
- If you enable the Docker path, actually run `docker compose build && docker
  compose run --rm test` yourself and confirm it passes -- it was not
  possible to do this from the build environment.

## Design reasoning assisted by AI
The confidence formula, scoring weight split (core vs. format capabilities),
evidence-status model, and question-selection simulation were all designed
by the AI assistant, with the rationale written into docstrings specifically
so it can be defended in the live discussion without needing to consult this
document. `docs/interview_defense.md` was also AI-drafted, based on the
actual implementation choices made in this repository (not generic answers).

## Human review recommended
Nothing in this repository has been reviewed by a second person. Before
submission, you (the candidate) should read through `src/matching/scoring.py`
and `src/intelligence/confidence.py` in particular, since those two files
carry the most consequential, judgment-call design decisions in the system
and are the most likely subject of assessor questions.
