# Decision Note

## Decision the system supports
For each hirer brief, recommend the top 2 artists whose **demonstrated** capabilities best
match the brief's requirements, show *why* (with evidence), ask up to 2 high-impact
clarifying questions, and re-rank transparently when new information arrives.

## Dataset reality (inspected before coding)
15 artists: 5 photographers, 5 musicians, 5 video editors. 4 hirer briefs (cafe live music,
skincare product photography, vertical reel edit, leadership off-site photography) + 1
follow-up update (cafe brief scope changed from background music to a 45-min headline set).

Two folders had internal profile IDs that don't match their folder/canonical ID
(`P04_Drift` profile claims "V05"; `P05_Frames` profile claims "P04"; `V05_Roshan` profile
claims "V03", colliding with `V03_Rahul_Gupta`, whose own profile claims the name
"Tara D'Souza"). These are treated as **CONFLICTING** evidence, not corrected or hidden —
folder path is used as the canonical, reproducible artist ID because it is what evidence
references point to.

`V04_Shivam` is the incomplete/damaged case: category claimed is "Visual Artist" (video
editing among listed skills) but the supplied media folder contains **zero video files** —
only 5 static work images — and the profile explicitly states "Portfolio: Not provided."
This artist is not marked as low-quality; it is marked as **low-confidence / evidence-thin**
for the video-editing capability specifically, and still eligible to rank if a brief happens
to reward the one thing it can show (visual composition in stills).

`V01_Nisha_Kapoor` and `V02_Rehman_Ali` profiles list portfolio filenames that do not match
any file actually present in their media folder — those specific named claims are
`CLAIM_ONLY`; the actual supplied files are evaluated on their own and get `DIRECT` status.

## First-version scope
- Ingest profiles (docx) + media (jpg/png/webp images, mp4/mov videos, wav/mp3 audio).
- Deterministic, ffprobe/PIL-based media metadata extraction (duration, resolution,
  aspect ratio, brightness/tone, codec) as the primary, always-available evidence layer.
- Optional LLM captioning (Gemini for vision, since Groq has no vision endpoint) behind an
  env-var flag, used only to enrich (not replace) evidence, with strict schema validation.
  **Not executed in the build sandbox** (no network egress to LLM providers) — the
  deterministic path is what actually produced the shipped outputs.
- Rule-based, keyword/lexicon-driven capability tagging against category-specific
  dimension vocabularies, each tag backed by a specific evidence item.
- Rule-based hirer intent extraction from brief text (regex/keyword patterns for budget,
  timing, location, format, constraints) — deterministic and auditable.
- Transparent weighted scoring function (documented in README) for ranking.
- Expected-impact question selection: simulate both plausible answers to a candidate
  question, measure rank/score delta, keep the ≤2 questions with the largest delta.
- Full re-ranking pipeline for the follow-up update with before/after/why output.

## Non-goals
No frontend, no web scraping, no model training/deployment, no vector DB, no multi-agent
orchestration, no inference of personality/reliability/experience-years/reputation, no
frame-by-frame video analysis, no fabricated evidence or invented filenames/timestamps.

## Evidence philosophy
Evidence-first: profile claims and demonstrated capabilities are always kept as separate,
labeled fields (`DIRECT`, `SUPPORTED`, `CLAIM_ONLY`, `UNKNOWN`, `CONFLICTING`). A capability
is only "demonstrated" if a specific, real media file backs it. Confidence is a deterministic
function of evidence directness, item count, and internal consistency — never an LLM-guessed
scalar.

## Main assumptions
- Folder name is the canonical artist ID (used for reproducible evidence paths).
- "Outdoor/indoor," "studio/location" are only claimed from images when a clear deterministic
  signal exists (e.g. sky/foliage color-band heuristic); otherwise left `UNKNOWN` rather than
  guessed — this is a conservative, defensible trade-off over richer but unverifiable
  semantic captions.
- Video editors are judged on footage they supply as raw material/demo clips, not on a
  finished "edited" reel unless the media is clearly a compiled edit (title cards, cuts,
  music) vs raw single-take footage.

## Risks
- Deterministic image heuristics (brightness/tone) are weaker signals than true vision
  captions; documented as such, not oversold.
- MP3/MOV audio-visual semantic content (e.g. genre, editing style) is inferred conservatively
  from filename hints + technical signal only, clearly labeled low-directness where filename
  hints are absent.
- Small dataset (15 artists, 4 briefs) means scoring weights are hand-documented judgment
  calls, not statistically tuned — this is disclosed, not hidden.
