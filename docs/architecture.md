# Architecture

## Component responsibilities
| Module | Responsibility |
|---|---|
| `src/ingestion/profiles.py` | Discover artist folders (canonical ID = folder name), parse `profile.docx`, flag ID/category conflicts |
| `src/media/image.py` | Deterministic PIL-based image analysis (orientation, brightness, tone) |
| `src/media/video.py` | Deterministic `ffprobe`-based video metadata (duration, resolution, orientation, fps) |
| `src/media/audio.py` | Deterministic `ffprobe` + `ffmpeg volumedetect` audio analysis |
| `src/media/llm_vision.py` | Optional, off-by-default, schema-validated LLM image captioning (additive only) |
| `src/intelligence/lexicons.py` | Category-specific capability-dimension vocabularies + word-boundary keyword matcher |
| `src/intelligence/capabilities.py` | Orchestrates profile + media -> `ArtistIntelligence`; filename cross-check upgrades |
| `src/intelligence/confidence.py` | Deterministic confidence formula |
| `src/intelligence/schemas.py` | All Pydantic contracts |
| `src/matching/intent.py` | Deterministic hirer-intent extraction (speaker isolation, gazetteer, regex) |
| `src/matching/scoring.py` | Evidence-aware weighted scoring + ranking |
| `src/matching/questions.py` | Expected-impact refinement question selection |
| `src/matching/reranking.py` | Follow-up merge + re-scoring + change explanation |
| `src/validation/outputs.py` | Schema + business-rule validation of all 3 output files |
| `src/pipeline.py` / `run.py` | Orchestration entry point |

## Data flow
```mermaid
flowchart LR
    subgraph Ingestion
      A[profile.docx] --> B[ArtistProfile]
      M[media/*] --> B
    end
    B --> C[ArtistIntelligence]
    subgraph Matching
      D[brief.txt] --> E[HirerIntent]
      E --> F[ScoreComponents per artist]
      C --> F
      F --> G[BriefRecommendation]
      G --> H[RefinementQuestion x<=2]
    end
    subgraph Reranking
      I[follow_up.txt] --> J[merged HirerIntent]
      G --> J
      J --> K[UpdatedRecommendation]
    end
    C --> L[(artist_intelligence.jsonl)]
    G --> N[(recommendations.json)]
    K --> O[(updated_recommendation.json)]
    L & N & O --> P[Validator]
```

## Evidence flow
`profile claim (CLAIM_ONLY)` -> filename cross-check -> `SUPPORTED` (if a
supplied media filename contains the claimed term) `|` independent technical
measurement -> `DIRECT` (orientation/brightness/duration/loudness, entirely
independent of what the profile claims). A capability enters
`demonstrated_capabilities` only from the `DIRECT`/`SUPPORTED` paths.

## Ranking flow
`HirerIntent.required_capabilities` (split core vs. format) x
`ArtistIntelligence` (per category) -> `score_artist()` -> sort desc ->
top 2 -> per-entry explanation built from the same evidence objects (never
re-derived or re-worded by an LLM).

## Re-ranking flow
`original BriefRecommendation.intent` + `follow_up HirerIntent` -> union-merge
required_capabilities/constraints, override budget/timing/location if the
follow-up provides a new value -> recompute full candidate pool (not just the
previous top 2) -> diff previous vs. new full ranking -> `RankingChange` per
artist with `changed_components` and a plain-English `reason`.

## Error handling
- Missing `profile.docx` -> `profile_docx_found=False`, `data_quality_flag`
  set, `unknowns` populated -- never crashes, never fabricates a bio.
- Unreadable image/video/audio -> caught per-file (`PIL.UnidentifiedImageError`,
  `ffprobe` non-zero exit, timeout) -> `evidence_status=UNKNOWN`, logged.
- Malformed LLM JSON (if enabled) -> Pydantic `ValidationError` caught,
  captioning silently skipped for that file.
- Any output validation failure -> `ValueError` raised with a specific,
  actionable message; `run.py` exits non-zero rather than shipping bad JSON.

## LLM boundary
The LLM boundary is exactly one function: `caption_image_with_llm()` in
`src/media/llm_vision.py`. It is the only place in the codebase that can call
an external LLM API, is off by default, is additive-only, and every response
passes through Pydantic validation before being trusted. Nothing else in the
pipeline (intent extraction, scoring, re-ranking, question selection) calls
an LLM -- all of that is deterministic Python.

## Deterministic components
Everything except `caption_image_with_llm()`: profile parsing, all media
analysis, all dimension/keyword extraction, confidence, scoring, question
selection, re-ranking, and validation. Given the same input files, the
pipeline produces byte-identical JSON output (confirmed by running `python
run.py` twice and diffing `outputs/`).

## Validation layer
`src/validation/outputs.py` re-parses each output file through its Pydantic
schema, checks business rules (artist count, unique IDs, ≤2
recommendations/questions, valid confidence ranges), and cross-references
every `evidence.source_file` against the real files on disk under
`data/artists/**/media/` to catch fabricated or hallucinated filenames.

## Security considerations
No API keys are hardcoded; both providers are read from environment
variables (`.env`, gitignored, only `.env.example` committed). No dataset
content is sent anywhere by default (LLM path is off). No web
scraping/external enrichment of artist identity is performed anywhere in the
codebase.

## Scalability considerations
Not a design goal for a 15-artist/4-brief assessment (see "Do not
overengineer" in the assessment brief), but the architecture would scale
reasonably: media processing is already capped/sampled per artist, scoring is
O(artists x briefs) with no external calls in the hot path, and the JSONL
output format streams naturally to a real datastore if this were productized.

## Why certain technologies were NOT used
- **No vector DB**: 15 artists and a handful of category dimensions do not
  need approximate nearest-neighbour search; a Python dict comparison is
  exact, faster, and fully explainable.
- **No frontend**: explicitly out of scope; this is a backend/CLI pipeline.
- **No model training/fine-tuning**: explicitly out of scope; all "learning"
  is rule-based and documented, not learned from data.
- **No Kafka/Redis/Celery/Postgres/microservices**: no concurrency or
  persistence requirement justifies them at this scale; a single-process
  script with JSON files is simpler, more auditable, and easier to defend
  live.
- **No mandatory LLM**: an LLM is not needed to satisfy any of the required
  outputs; keeping it optional and off-by-default keeps the pipeline
  reproducible and free to run with zero API cost or network dependency.
