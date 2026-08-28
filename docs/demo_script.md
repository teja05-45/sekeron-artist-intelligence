# 5-Minute Demo Script

**0:00-0:45 — Problem + architecture**
"This is an evidence-first pipeline: 15 artists, 4 hirer briefs, no frontend.
The core idea is that a profile *claim* and a media-*demonstrated* capability
are never the same thing until independent evidence corroborates the claim."
Show `docs/architecture.md` mermaid diagram briefly.

**0:45-1:45 — One artist's claim vs. evidence**
Open `outputs/artist_intelligence.jsonl`, pick `P04_Drift`. Show:
- `conflicts`: profile document internally claims ID "V05", folder is `P04_Drift`.
- `category_dimensions`: claims "portrait, event, travel, nature" photography.
- `evidence`: sampled images are landscape/travel shots -- no portrait subject
  evidence exists. Point out `portrait` stays `CLAIM_ONLY`, never promoted.

**1:45-2:45 — One brief's top 2 recommendations**
Open `outputs/recommendations.json`, brief `02_skincare_photography_chat`.
Show `P02_Kabir_Mehta` ranked #1 with `score_components` broken into 6 named
numbers, `why_it_matches` citing demonstrated capabilities, `trade_offs`
listing claim-only gaps. Mention: an earlier version of scoring let a
non-product photographer outrank Kabir purely on generic technical evidence
-- fixed by splitting core subject-matter fit from format/technical fit.

**2:45-3:45 — Follow-up + re-ranking**
Open `outputs/updated_recommendation.json`. Show the cafe-music brief's
follow-up (background music -> 45-min headline performance set, budget
7k->15k). Walk through `changes[]`: which artists' scores moved, by how much,
and why (`changed_components`), plus the plain-English `explanation`.

**3:45-4:30 — Uncertainty / damaged artist**
Show `V04_Shivam`: `data_quality_flag="incomplete_evidence"`, zero video
files despite being a video editor, confidence measurably lower than peers
(explain `category_coverage` term specifically). Emphasize: not blacklisted,
just honestly low-confidence.

**4:30-5:00 — Tests, validation, limitations**
Run `pytest -q` live (34 tests, several are regression tests for real bugs
found during build -- naming one, e.g. the docx soft-line-break parsing bug).
Mention `src/validation/outputs.py` cross-checks every evidence filename
against real files on disk. Close with one honest limitation: keyword-based
extraction has a real ceiling on semantic ambiguity that only a vision/NLU
model could fully close.
