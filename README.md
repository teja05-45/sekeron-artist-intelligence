# Sekeron Artist Intelligence & Recommendation

Evidence-first artist capability intelligence and hirer-brief recommendation
system. No frontend, no scraping, no model training/deployment -- a backend
pipeline over 15 supplied artist profiles (5 photographers, 5 musicians, 5
video editors) and 4 hirer briefs, built in Python with Pydantic, deterministic
media analysis, and an optional (off-by-default) LLM enrichment hook.

## Problem statement
Given artist folders (profile.docx + media) and hirer conversations, produce
evidence-backed capability intelligence per artist, recommend the top 2
artists per brief with a transparent explanation, ask at most 2 high-impact
clarifying questions, and re-rank explainably when new information arrives.
See `decision_note.md` for the design decisions made before implementation.

## Architecture
```mermaid
flowchart TD
    A[Artist Profiles .docx] --> B[Ingestion: src/ingestion/profiles.py]
    M[Artist Media: images/video/audio] --> C[Selective Media Processing: src/media/*]
    B --> D[Capability Intelligence: src/intelligence/capabilities.py]
    C --> D
    D --> E[Confidence Model: src/intelligence/confidence.py]
    F[Hirer Brief text] --> G[Intent Extraction: src/matching/intent.py]
    E --> H[Evidence-Aware Scoring: src/matching/scoring.py]
    G --> H
    H --> I[Top 2 Recommendations]
    I --> J[Refinement Questions: src/matching/questions.py]
    K[Follow-up Update] --> L[Re-ranking: src/matching/reranking.py]
    H --> L
    D --> N[artist_intelligence.jsonl]
    H --> O[recommendations.json]
    L --> P[updated_recommendation.json]
    N & O & P --> Q[Output Validator: src/validation/outputs.py]
```

## Pipeline flow
1. `discover_artists()` walks `data/artists/{category}/{artist_id}/`.
2. `load_artist_profile()` parses `profile.docx` (label-detection over
   flattened paragraphs -- see "Design trade-offs" for a real bug this fixed).
3. `build_artist_intelligence()` runs deterministic media analysis, extracts
   profile-claim keywords, cross-checks filenames to upgrade claims, computes
   confidence, and emits an `ArtistIntelligence` record.
4. Per brief: `extract_intent()` -> `rank_artists()` -> `select_refinement_questions()`.
5. Per follow-up: `build_updated_recommendation()` merges new signals and
   recomputes scores, explaining every rank/score change.
6. `validate_all()` checks schema + business rules on every output file.

## Evidence model
Every capability claim carries one of five statuses:
`DIRECT` (observed in media) / `SUPPORTED` (claim + corroborating media) /
`CLAIM_ONLY` (profile text only) / `UNKNOWN` (no evidence either way) /
`CONFLICTING` (claim and evidence disagree, or provenance is doubtful).
A capability only enters `demonstrated_capabilities` if it is `DIRECT` or
`SUPPORTED` -- `CLAIM_ONLY` capabilities are visible (in `category_dimensions`)
but never treated as demonstrated. See `decision_note.md` for the dataset's
real conflict cases (ID mismatches, a stock-audio-filename pattern, and the
damaged video-editor case).

## Capability model
Each category has its own dimension vocabulary (`src/intelligence/lexicons.py`):
photographers (`subject_type`, `context`), musicians (`genre`, `format`,
`instrumentation`, `engagement_type`), video editors (`editing_style`,
`context`). Matching is whole-word/plural-tolerant regex, not raw substring
(a raw-substring version incorrectly matched "act" inside "contact" and
"agra" inside "Instagram" during testing -- fixed).

Technical, media-only capabilities (`format:vertical_video_output`,
`format:portrait_image_output`, `format:square_image_output`,
`audio_technical:steady/controlled` or `dynamic/expressive`) are computed
independently of profile text from PIL/ffprobe measurements and are the
system's strongest evidence category, since they require no semantic
understanding to be verified.

## Media selection strategy
- **Images**: up to 8 evenly-spaced images per artist analysed with PIL for
  orientation, brightness/key, and warm/cool tone balance. We deliberately do
  **not** claim indoor/outdoor, subject identity, or styling from pixels --
  that would be unsupported inference (see `decision_note.md`).
- **Video**: up to 6 clips per artist probed with `ffprobe` for duration,
  resolution, orientation, fps, codec. No frame-by-frame or scene-cut
  analysis: an early spike test found naive scene-change detection produced
  100+ false "cuts" on a single continuous 68s handheld clip (camera-shake
  noise), so that signal was dropped rather than shipped unreliable.
- **Audio**: up to 6 files probed with `ffprobe` + a single-pass `ffmpeg
  volumedetect` for a loudness-dynamics signal. No tempo/key/genre detection
  (would need a real MIR model -- out of scope). Filenames matching a
  stock-audio-library naming pattern (`author-title-numericID.mp3`, no ID3
  tags) are flagged `CONFLICTING` for provenance uncertainty, not asserted as
  definitely-stock.
- All processing is capped (8 images / 6 videos / 6 audio) with skipped items
  explicitly logged in `media_selection`, never silently dropped.

## Confidence model
```
confidence.overall = 0.30*evidence_strength + 0.30*directness
                    + 0.15*consistency      + 0.25*category_coverage
```
- `evidence_strength`: item count, capped/normalised at 4 items -> 1.0.
- `directness`: evidence-status-weighted mean (DIRECT=1.0, SUPPORTED=0.8,
  CLAIM_ONLY=0.3, CONFLICTING=0.1, UNKNOWN=0.0).
- `consistency`: `1.0 - 0.15*n_conflicts`, floored at 0.
- `category_coverage`: **added specifically to fix a real bug** -- an early
  version scored the damaged video-editor case (zero video files, 5 clean
  static images) at a perfect 1.0 confidence, because directness/strength/
  consistency only measure evidence *quality*, not whether that evidence is
  *relevant to the claimed category*. `category_coverage` blends (a) fraction
  of category dimensions with any evidence and (b) whether the category's
  primary media type was supplied at all. See `src/intelligence/confidence.py`
  for the full docstring and `tests/test_evidence.py` for the regression test.

## Recommendation scoring
```
final_score = 0.30*capability_match + 0.25*requirement_match + 0.15*format_fit
            + 0.15*evidence_strength + 0.10*context_match + 0.05*confidence
```
Required capabilities are split into **core** (subject/genre/editing-style/
context -- "what do they actually do") and **format** (technical,
orientation-based) before scoring. This split exists because an earlier,
unified version let generic technical evidence (some architecture
photographer's images happening to be portrait-oriented) outrank a
photographer whose profile *explicitly claims the exact subject matter the
brief needs* (product photography) -- evidence-aware ranking behaving
incorrectly. Format confirmation is now a smaller bonus on top of subject-
matter fit, not a substitute for it. Every score is stored with its full
component breakdown so "why did A rank above B" is always answerable with
numbers (`why_it_matches`, `trade_offs`, `uncertainty` per recommendation).

## Refinement questions (expected impact)
For each category dimension present across the candidate pool but not yet
locked in by the brief, we simulate adding each of its two most common terms
to `required_capabilities`, recompute scores, and measure whether the #1 pick
changes or the #1/#2 score gap shifts meaningfully. The 2 highest-impact
dimensions become questions; if no dimension would move the ranking, fewer
than 2 (or zero) questions are returned. See `src/matching/questions.py`.

## Re-ranking
`build_updated_recommendation()` parses the follow-up with the same intent
extractor, **merges** (not replaces) required capabilities/constraints,
recomputes every candidate's score, and reports: previous full ranking, new
full ranking, per-artist score/component deltas, and a plain-English
explanation. A regression test (`tests/test_reranking.py`) checks the merge
is additive and that explanations always reference real artist IDs.

## LLM usage
**Off by default.** The deterministic path (PIL/ffprobe/ffmpeg + regex/keyword
extraction) produced 100% of the shipped outputs. `src/media/llm_vision.py`
implements an optional, schema-validated (Pydantic) Gemini vision captioning
hook, additive-only, enabled via `ENABLE_LLM_VISION=true` + `GEMINI_API_KEY`
in `.env`. **Not exercised in the build sandbox** (no network egress to LLM
providers there) -- implemented and unit-testable, but unverified end-to-end.
Any LLM failure/malformed response silently falls back to the deterministic
evidence; the LLM is never allowed to invent filenames.

## Setup
Requires Python 3.12 and `ffmpeg`/`ffprobe` on PATH.
```bash
pip install -r requirements.txt
# macOS: brew install ffmpeg | Ubuntu/Debian: apt-get install ffmpeg
```

## Environment variables
See `.env.example`. All optional -- the pipeline runs fully deterministically
with none of them set.

## Local run
The `data/` folder is intentionally not included in this repository. Before
running the pipeline, create a `data/` folder in the project root and place
the supplied dataset inside it. Artist files should follow this structure:
`data/artists/{category}/{artist_id}/`, with each artist's `profile.docx` and
media files in their artist folder. The `data/` folder is ignored by Git and
will not be pushed to GitHub.

```bash
python run.py
# equivalent to: python -m src.pipeline
```
Generates `outputs/artist_intelligence.jsonl`, `outputs/recommendations.json`,
`outputs/updated_recommendation.json`, and validates all three before exiting.

## Docker run
```bash
docker compose build
docker compose run --rm app     # runs the pipeline
docker compose run --rm test    # runs the test suite
```
*(Docker was not available in the build sandbox this project was assembled
in; the Dockerfile mirrors the exact commands verified locally -- see
AI_USAGE.md for the honest disclosure on this.)*

## Test instructions
```bash
pytest -q
```
34 tests across ingestion, evidence, matching, re-ranking, and output
validation. Several are regression tests for real bugs found while building
this (see `AI_USAGE.md`).

## Expected outputs
- `outputs/artist_intelligence.jsonl` -- 15 lines, one per artist.
- `outputs/recommendations.json` -- 4 briefs, each with ≤2 recommendations
  and ≤2 refinement questions.
- `outputs/updated_recommendation.json` -- 1 entry (the cafe-music follow-up),
  referencing a valid original brief.

## Evaluation approach
`src/validation/outputs.py` checks: exact artist count, unique IDs, valid
categories/confidence ranges, evidence references resolve to real files on
disk (fabricated-filename detection), ≤2 recommendations/questions per brief,
and that `updated_recommendation.json` references a real prior brief. Run
`python run.py` -- it fails loudly (non-zero exit, clear message) on any
violation rather than silently shipping bad output.

## Limitations
- Only 10 artists uploaded initially (photographers + musicians); video
  editor data was supplied separately, with some raw video files removed for
  upload-size reasons per the user's note -- the shipped run reflects
  whatever was present in the final upload.
- Keyword-based intent/capability extraction cannot fully resolve genuine
  semantic ambiguity (e.g. "event" used as an ordinary noun vs. a photography
  genre); hirer-vs-agency speaker isolation and word-boundary matching close
  most gaps found during testing, but this remains a real ceiling for a
  no-LLM-by-default system.
- Deterministic image analysis (brightness/tone/orientation) is weaker than
  true vision captioning; we chose not to claim indoor/outdoor or subject
  matter from pixels rather than risk unsupported inference.
- Confidence and scoring weights are documented judgment calls (see above),
  not statistically tuned -- disclosed, not hidden, given the dataset size.

## Design trade-offs
- **Folder ID as canonical, not profile-declared ID**: two artists' profile
  documents internally claim a different ID than their folder (`P04_Drift`
  claims "V05"; `P05_Frames` claims "P04"; `V05_Roshan` claims "V03"). Folder
  path is what evidence file references actually point to, so it is treated
  as ground truth; the mismatch itself is preserved as a `ConflictRecord`,
  not silently corrected.
- **No scene-cut / frame-level video analysis**: tested and found unreliable
  on the supplied handheld footage (see "Media selection strategy" above);
  cutting a plausible-but-wrong "pacing" signal was judged worse than not
  having one.
- **Word-boundary + hirer/agency speaker isolation was a late but necessary
  fix**: an earlier version used raw substring keyword matching over the full
  conversation text, which matched "act" inside "contact", "agra" inside
  "Instagram", and mistook an agency's clarifying question ("...or a proper
  performance slot?") for the hirer's own requirement. All three are now
  covered by regression tests.
