"""Ingest artist profile.docx files into a structured, best-effort record.

Design notes
------------
The 15 supplied profiles use at least two different layout conventions
("Category" on its own line followed by a value line vs. "Category: X" inline),
plus inconsistent header formats ("M01 - Meera & Arjun" vs "P01 / Aanya Rao").
Rather than hard-coding per-file parsing (which would not generalise and would
be fragile), this module uses label-detection regex that copes with both
inline and next-line value placement, and always keeps the full raw paragraph
text as provenance so nothing is silently dropped.

The canonical artist_id and category are NOT trusted from the docx text --
they come from the folder path (see discover_artists), because that is the
identifier evidence file paths are actually built from. Any mismatch between
the folder-derived identity and what the profile document itself claims is
recorded as a ConflictRecord rather than silently "corrected".
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

import docx

from src.intelligence.schemas import Category, ConflictRecord, ProfileClaim

logger = logging.getLogger(__name__)

_LABELS = ("category", "location", "work preference", "bio", "portfolio")

_LABEL_RE = re.compile(
    r"^\s*(category|location|work preference|bio|portfolio)\s*[:\-]?\s*(.*)$",
    re.IGNORECASE,
)

_CATEGORY_FOLDER_MAP = {
    "photographers": Category.PHOTOGRAPHER,
    "musicians": Category.MUSICIAN,
    "video_editors": Category.VIDEO_EDITOR,
}

# Keywords that let us recognise a declared category text even when phrased
# loosely ("Photographer / Cinematographer", "Video Creator", "Visual Artist").
_CATEGORY_KEYWORDS = {
    Category.PHOTOGRAPHER: ["photograph"],
    Category.MUSICIAN: ["music", "vocal", "band", "guitar", "duo", "act"],
    Category.VIDEO_EDITOR: ["video", "cinemat", "edit", "visual artist"],
}


@dataclass
class ArtistProfile:
    artist_id: str  # canonical, folder-derived e.g. "P04_Drift"
    category: Category  # canonical, folder-derived
    folder_path: Path
    declared_header: str | None = None
    declared_category_text: str | None = None
    declared_location: str | None = None
    declared_work_preference: str | None = None
    bio: str | None = None
    portfolio_items: list[str] = field(default_factory=list)
    raw_paragraphs: list[str] = field(default_factory=list)
    profile_claims: list[ProfileClaim] = field(default_factory=list)
    conflicts: list[ConflictRecord] = field(default_factory=list)
    profile_docx_found: bool = True

    @property
    def canonical_name(self) -> str:
        """Best-effort human-readable name, preferring the declared header."""
        if self.declared_header:
            # strip a leading ID token like "P01 /" or "M01 —" or "V03"
            cleaned = re.sub(r"^[A-Z]{1,2}\d{2}\s*[/\-—]?\s*", "", self.declared_header).strip()
            return cleaned or self.declared_header
        return self.artist_id


def _read_docx_paragraphs(path: Path) -> list[str]:
    """Flatten docx paragraphs into logical lines.

    Word "soft line breaks" (Shift+Enter) render as a SINGLE python-docx
    paragraph whose .text contains embedded '\\n' characters -- e.g.
    "Category: Photographer\\n Location: Gurugram\\n Work preference: X" is
    one paragraph, not three. Verified against the supplied dataset: this
    pattern affects most photographer and video-editor profiles. Each
    paragraph is therefore split on '\\n' into separate logical lines before
    label detection runs, or "Location"/"Work preference" would silently
    never be captured for those artists.
    """
    document = docx.Document(str(path))
    texts: list[str] = []
    for p in document.paragraphs:
        for sub_line in p.text.split("\n"):
            t = sub_line.strip()
            if t:
                texts.append(t)
    for table in document.tables:
        for row in table.rows:
            for cell in row.cells:
                for sub_line in cell.text.split("\n"):
                    t = sub_line.strip()
                    if t:
                        texts.append(t)
    return texts


def parse_profile_docx(path: Path) -> dict:
    """Parse raw paragraphs into a label -> value(s) dict using the dual-layout parser."""
    paragraphs = _read_docx_paragraphs(path)
    result: dict = {
        "header": None,
        "category_text": None,
        "location": None,
        "work_preference": None,
        "bio": None,
        "portfolio": [],
        "raw_paragraphs": paragraphs,
    }

    i = 0
    n = len(paragraphs)
    # First non-label paragraph(s) before any recognised label = header
    header_lines = []
    while i < n and not _LABEL_RE.match(paragraphs[i]):
        header_lines.append(paragraphs[i])
        i += 1
    if header_lines:
        result["header"] = header_lines[0]  # first line is the real header;
        # subsequent pre-label lines (like taglines) are ignored for structure
        # but still preserved in raw_paragraphs for provenance.

    current_label = None
    while i < n:
        line = paragraphs[i]
        m = _LABEL_RE.match(line)
        if m:
            label = m.group(1).lower()
            inline_value = m.group(2).strip()
            current_label = label
            if inline_value:
                _assign(result, label, inline_value)
                current_label = None  # consumed
            i += 1
            continue
        # Non-label line: belongs to current_label if one is pending
        if current_label == "bio":
            result["bio"] = (result["bio"] + " " + line) if result["bio"] else line
        elif current_label == "portfolio":
            result["portfolio"].append(line)
        elif current_label in ("category", "location", "work preference"):
            _assign(result, current_label, line)
            current_label = None
        else:
            pass  # stray line with no active label; kept only in raw_paragraphs
        i += 1

    return result


def _assign(result: dict, label: str, value: str) -> None:
    if label == "category":
        result["category_text"] = value
    elif label == "location":
        result["location"] = value
    elif label == "work preference":
        result["work_preference"] = value
    elif label == "bio":
        result["bio"] = value
    elif label == "portfolio":
        result["portfolio"].append(value)


def load_artist_profile(artist_id: str, category: Category, folder_path: Path) -> ArtistProfile:
    """Load and structure one artist's profile.docx, tagging identity conflicts."""
    docx_candidates = list(folder_path.glob("*.docx"))
    profile = ArtistProfile(artist_id=artist_id, category=category, folder_path=folder_path)

    if not docx_candidates:
        profile.profile_docx_found = False
        logger.warning("No profile.docx found for %s", artist_id)
        return profile

    docx_path = docx_candidates[0]
    parsed = parse_profile_docx(docx_path)

    profile.declared_header = parsed["header"]
    profile.declared_category_text = parsed["category_text"]
    profile.declared_location = parsed["location"]
    profile.declared_work_preference = parsed["work_preference"]
    profile.bio = parsed["bio"]
    profile.portfolio_items = parsed["portfolio"]
    profile.raw_paragraphs = parsed["raw_paragraphs"]

    # Record every structured field as a provenance-tagged profile claim.
    if profile.declared_category_text:
        profile.profile_claims.append(
            ProfileClaim(text=profile.declared_category_text, field="category")
        )
    if profile.bio:
        profile.profile_claims.append(ProfileClaim(text=profile.bio, field="bio"))
    for item in profile.portfolio_items:
        profile.profile_claims.append(ProfileClaim(text=item, field="portfolio"))
    if profile.declared_work_preference:
        profile.profile_claims.append(
            ProfileClaim(text=profile.declared_work_preference, field="work_preference")
        )

    # --- Conflict detection: declared header ID vs canonical folder ID ---
    if profile.declared_header:
        id_match = re.match(r"^([A-Z]{1,2}\d{2})", profile.declared_header)
        if id_match:
            declared_id_token = id_match.group(1)
            canonical_token = re.match(r"^([A-Z]{1,2}\d{2})", artist_id)
            canonical_token = canonical_token.group(1) if canonical_token else artist_id
            if declared_id_token != canonical_token:
                profile.conflicts.append(
                    ConflictRecord(
                        description=(
                            f"Profile document header declares ID '{declared_id_token}' "
                            f"but this artist's canonical (folder-derived) ID is "
                            f"'{canonical_token}'. Folder ID is treated as canonical "
                            f"because evidence file paths reference it; the discrepancy "
                            f"itself is preserved as evidence, not corrected."
                        ),
                        involved_files=[docx_path.name],
                    )
                )

    # --- Conflict detection: declared category text vs folder-derived category ---
    if profile.declared_category_text:
        text_lower = profile.declared_category_text.lower()
        matches_canonical = any(
            kw in text_lower for kw in _CATEGORY_KEYWORDS[category]
        )
        if not matches_canonical:
            profile.conflicts.append(
                ConflictRecord(
                    description=(
                        f"Profile declares category text '{profile.declared_category_text}', "
                        f"which does not clearly match the dataset category "
                        f"'{category.value}' this artist was supplied under."
                    ),
                    involved_files=[docx_path.name],
                )
            )

    return profile


def _normalise_artist_id(folder_name: str) -> str | None:
    """Normalise the dataset's real folder naming into the canonical IDs used by tests.

    The supplied data includes variants like `PO4_Drift` and `VO4_Shivam_media`, while
    the canonical IDs are `P04_Drift` and `V04_Shivam`. These variations are
    harmlessly normalised here instead of forcing every data source to conform to a
    single naming scheme.
    """
    match = re.match(r"^([A-Z])O?(\d{2})[_ -]?(.*)$", folder_name)
    if not match:
        return None

    prefix, numeric, suffix = match.groups()
    suffix = re.sub(r"(?:_media|_Work|_work)$", "", suffix, flags=re.IGNORECASE)
    if not suffix:
        return f"{prefix}{numeric}"
    return f"{prefix}{numeric}_{suffix}"


def discover_artists(data_root: Path) -> list[tuple[str, Category, Path]]:
    """Walk the project's artist directories and return canonical tuples."""
    artists: list[tuple[str, Category, Path]] = []
    seen: set[str] = set()

    candidate_roots = [data_root / "artists", data_root / "artist_profiles"]
    for artists_root in candidate_roots:
        if not artists_root.exists():
            continue
        for folder_name, category in _CATEGORY_FOLDER_MAP.items():
            category_dir = artists_root / folder_name
            if not category_dir.exists():
                continue
            for artist_dir in sorted(category_dir.iterdir()):
                if not artist_dir.is_dir():
                    continue
                artist_id = _normalise_artist_id(artist_dir.name)
                if artist_id is None:
                    continue
                if artist_id in seen:
                    continue
                seen.add(artist_id)
                artists.append((artist_id, category, artist_dir))

    if not artists:
        for folder_name, category in _CATEGORY_FOLDER_MAP.items():
            category_dir = data_root / folder_name
            if not category_dir.exists():
                logger.warning("Category directory missing: %s", category_dir)
                continue
            for artist_dir in sorted(category_dir.iterdir()):
                if artist_dir.is_dir():
                    artist_id = _normalise_artist_id(artist_dir.name)
                    if artist_id is not None:
                        artists.append((artist_id, category, artist_dir))

    return artists
