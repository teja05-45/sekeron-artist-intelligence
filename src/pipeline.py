"""End-to-end pipeline entry point.

python -m src.pipeline

Generates:
  outputs/artist_intelligence.jsonl
  outputs/recommendations.json
  outputs/updated_recommendation.json
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

from src.ingestion.profiles import discover_artists, load_artist_profile
from src.intelligence.capabilities import build_artist_intelligence
from src.intelligence.schemas import ArtistIntelligence
from src.matching.intent import extract_intent, load_brief_text
from src.matching.scoring import rank_artists
from src.matching.questions import select_refinement_questions
from src.matching.reranking import build_updated_recommendation
from src.validation.outputs import validate_all
from src.validation.evaluation import run_evaluation

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("pipeline")

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"


def build_artist_intelligence_records() -> list[ArtistIntelligence]:
    records: list[ArtistIntelligence] = []
    for artist_id, category, folder in discover_artists(DATA_DIR):
        logger.info("Processing artist %s (%s)", artist_id, category.value)
        profile = load_artist_profile(artist_id, category, folder)
        intel = build_artist_intelligence(profile)
        records.append(intel)
    return records


def write_jsonl(records: list[ArtistIntelligence], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(r.model_dump_json() + "\n")
    logger.info("Wrote %d artist intelligence records to %s", len(records), path)


def run() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Artist intelligence
    artist_records = build_artist_intelligence_records()
    write_jsonl(artist_records, OUTPUT_DIR / "artist_intelligence.jsonl")

    # 2. Recommendations per brief
    briefs_dir = DATA_DIR / "briefs"
    brief_paths = sorted(briefs_dir.glob("*.txt"))
    brief_recs = []
    for bp in brief_paths:
        brief_id = bp.stem
        text = load_brief_text(bp)
        intent = extract_intent(brief_id, text)
        rec = rank_artists(intent, artist_records)
        rec.refinement_questions = select_refinement_questions(intent, artist_records, rec)
        brief_recs.append(rec)
        logger.info(
            "Brief %s -> top: %s",
            brief_id,
            [r.artist_id for r in rec.recommendations],
        )

    with (OUTPUT_DIR / "recommendations.json").open("w", encoding="utf-8") as f:
        json.dump([json.loads(r.model_dump_json()) for r in brief_recs], f, indent=2)
    logger.info("Wrote recommendations.json (%d briefs)", len(brief_recs))

    # 3. Re-ranking from follow-up update(s)
    follow_ups_dir = DATA_DIR / "follow_ups"
    updated_recs = []
    for fp in sorted(follow_ups_dir.glob("*.txt")):
        # naming convention: NN_<slug>_update.txt maps back to brief NN_<slug>*.txt
        prefix = fp.stem.split("_")[0]
        matching_brief = next((br for br in brief_recs if br.brief_id.startswith(prefix)), None)
        if matching_brief is None:
            logger.warning("No matching brief found for follow-up %s", fp.name)
            continue
        updated = build_updated_recommendation(fp, matching_brief, artist_records)
        updated_recs.append(updated)

    with (OUTPUT_DIR / "updated_recommendation.json").open("w", encoding="utf-8") as f:
        json.dump([json.loads(u.model_dump_json()) for u in updated_recs], f, indent=2)
    logger.info("Wrote updated_recommendation.json (%d updates)", len(updated_recs))

    # 4. Validate everything
    validate_all(OUTPUT_DIR, expected_artist_count=len(artist_records))
    logger.info("All outputs validated successfully.")


if __name__ == "__main__":
    run()
