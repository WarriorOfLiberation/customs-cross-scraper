"""Citation normalization: clean Gemma's output before the dispatcher routes it.

Gemma produces near-correct but messy `normalized_id` values in practice:
  - "8537.10.20"      instead of "8537_10_20"     (forgot underscore convention)
  - "HQ 071823"       instead of "071823"         (left the prefix in)
  - "9540611"         instead of "954061"         (footnote digit fused — see H342925)
  - "Section 1625(c)" instead of "19_1625_c"      (forgot title prefix)
  - "GRI 3(b)"        instead of "gri_3b"         (forgot lowercasing/underscoring)
  - "Bauerhin v. United States" with mixed case   (court slug needs computing from raw)

This module rewrites the `normalized_id` to canonical form per type. The dispatcher then
operates on cleaned IDs and routes to the right fetcher reliably. If we cannot recover a
canonical form, the helper returns the citation untouched and the dispatcher's stub-on-failure
behavior kicks in.
"""
from __future__ import annotations

import re

# ============================================================
# Per-type normalizers
# ============================================================
def _norm_prior_ruling(raw: str, nid: str) -> str:
    """Strip prefix and footnote-bleed, return bare ruling number.

    Footnote bleed: in PDF-extracted text, a superscript digit can fuse to the ruling ID.
    Heuristic: if the input has 7 digits and the first 6 form a plausible ruling number,
    strip the trailing digit. Apply only to all-numeric inputs (modern H/N-prefixed
    rulings are 6 digits + letter prefix and don't suffer from this in the same way).
    """
    s = nid or raw or ""
    # Strip common prefixes if present
    s = re.sub(r"^(?:HQ|NY|HRL|NYRL|DD|CRD)\s+", "", s, flags=re.IGNORECASE).strip()
    # Modern H/N prefix (e.g. H249299, N123456) keep as-is
    if re.fullmatch(r"[A-Za-z]\d{5,6}", s):
        return s.upper()
    # Bare numeric — strip footnote bleed (7 digits, last one is footnote artifact)
    if re.fullmatch(r"\d{7}", s) and s[-1].isdigit():
        return s[:6]
    if re.fullmatch(r"\d{5,6}", s):
        return s
    return s


def _norm_hts(raw: str, nid: str) -> str:
    """Convert dotted HTS code to underscore form. Strip trailing dots/zeros only if explicit."""
    s = nid or raw or ""
    # Replace dots with underscores
    s = s.replace(".", "_")
    # Strip non-alphanumeric/underscore chars
    s = re.sub(r"[^0-9_]", "", s)
    # Collapse multiple underscores
    s = re.sub(r"_+", "_", s).strip("_")
    return s


def _norm_hts_chapter(raw: str, nid: str) -> str:
    """Return 'chapter_NN' (zero-padded)."""
    s = (nid or raw or "").lower().replace(" ", "_")
    m = re.search(r"(\d{1,2})", s)
    if m:
        return f"chapter_{int(m.group(1)):02d}"
    return s


def _norm_hts_section(raw: str, nid: str) -> str:
    """Return 'section_<roman>' lower-cased. We don't auto-fetch HTS sections so this
    is captured for the record only (dispatcher stubs it)."""
    s = (nid or raw or "").lower()
    m = re.search(r"section\s+([ivxl]+)", s)
    if m:
        return f"section_{m.group(1)}"
    return s.replace(" ", "_")


def _norm_usc(raw: str, nid: str) -> str:
    """USC → 'TITLE_SECTION' or 'TITLE_SECTION_SUB'."""
    s = nid or raw or ""
    # Pull title, section, optional sub from raw if normalized_id is malformed
    m = re.search(
        r"(\d{1,2})\s*U\.?\s*S\.?\s*C\.?\s*§?\s*(\d+[a-z]?)(?:\(([a-z0-9]+)\))?(?:\(([a-z0-9]+)\))?",
        raw or "",
        re.IGNORECASE,
    )
    if m:
        parts = [m.group(1), m.group(2)]
        if m.group(3):
            parts.append(m.group(3))
        if m.group(4):
            parts.append(m.group(4))
        return "_".join(parts).lower()
    # Fall back to nid as-is
    s = re.sub(r"[^0-9a-zA-Z_]", "_", s).lower()
    s = re.sub(r"_+", "_", s).strip("_")
    return s


def _norm_cfr(raw: str, nid: str) -> str:
    """CFR → 'TITLE_PART' or 'TITLE_PART_SECTION'.

    Range citations like '19 C.F.R. §§ 102.1 through 102.18' get normalized to the
    LOWEST section in the range.
    """
    raw = raw or ""
    # Try Title + Part + (.Section)
    m = re.search(r"(\d{1,2})\s*C\.?\s*F\.?\s*R\.?[^\d]*?(\d+)(?:\.(\d+))?", raw, re.IGNORECASE)
    if m:
        title, part, sec = m.group(1), m.group(2), m.group(3)
        return f"{title}_{part}" + (f"_{sec}" if sec else "")
    # "Part 177 of the Customs Regulations" → assume Title 19
    m = re.search(r"Part\s+(\d+)\s+of\s+the\s+(?:Customs|CBP).*Regulations", raw, re.IGNORECASE)
    if m:
        return f"19_{m.group(1)}"
    s = re.sub(r"[^0-9_]", "_", nid or "").strip("_")
    s = re.sub(r"_+", "_", s)
    return s


def _norm_gri(raw: str, nid: str) -> str:
    """GRI → 'gri_N' or 'gri_Na'."""
    s = nid or raw or ""
    m = re.search(r"(?:GRI|General\s+Rule(?:s)?\s+of\s+Interpretation|Rule)\s+(\d)(?:\(([a-z])\))?",
                  s, re.IGNORECASE)
    if m:
        return f"gri_{m.group(1)}" + (m.group(2).lower() if m.group(2) else "")
    s = s.lower().replace(" ", "_").replace("(", "").replace(")", "")
    s = re.sub(r"[^a-z0-9_]", "", s)
    return s


def _norm_treasury_decision(raw: str, nid: str) -> str:
    """T.D. → 'NN_NNNN'."""
    s = (nid or raw or "")
    m = re.search(r"(\d{2,3})[-_](\d{1,4})", s)
    if m:
        return f"{m.group(1)}_{m.group(2)}"
    return re.sub(r"[^0-9_]", "_", s).strip("_")


def _norm_explanatory_note(raw: str, nid: str) -> str:
    """EN → various canonical forms.

    Variants encountered (H342925, all the same note):
      "EN VIII to GRI 3"   "EN(VIII) to GRI 3(b)"   "Explanatory Note (VIII) to GRI 3(b)"
    All → 'en_gri_3b_viii'.
    """
    text = (raw or "") + " " + (nid or "")
    m = re.search(r"(?:EN|Explanatory\s+Note)\s*\(?([IVXL]+)\)?\s*to\s*GRI\s*(\d)(?:\(([a-z])\))?",
                  text, re.IGNORECASE)
    if m:
        roman = m.group(1).lower()
        gri = m.group(2)
        sub = m.group(3).lower() if m.group(3) else ""
        return f"en_gri_{gri}{sub}_{roman}"
    m = re.search(r"(?:EN|Explanatory\s+Note(?:s)?)\s+(?:to\s+)?Chapter\s+(\d{1,2})", text, re.IGNORECASE)
    if m:
        return f"en_chapter_{int(m.group(1)):02d}"
    m = re.search(r"(?:EN|Explanatory\s+Note(?:s)?)\s+(?:to\s+)?(?:heading\s+)?(\d{4})(?:\.(\d{2}))?",
                  text, re.IGNORECASE)
    if m:
        head = m.group(1)
        sub = m.group(2)
        return f"en_{head}" + (f"_{sub}" if sub else "")
    s = re.sub(r"[^a-z0-9_]", "_", (nid or "").lower())
    s = re.sub(r"_+", "_", s).strip("_")
    return s or "en_general"


def _norm_court_case(raw: str, nid: str) -> str:
    """Court case → lowercased plaintiff_v_defendant slug from raw_string (don't trust Gemma's nid).

    "Bauerhin Techs. Ltd. P'ship. v. United States" → "bauerhin_techs_ltd_pship_v_united_states"
    "Friedlaender & Co." → "friedlaender_and_co"
    """
    s = raw or nid or ""
    # Drop reporter citation. Every reporter cite begins ", <number> <Capital>"
    # — works for "110 F.3d", "43 C.C.P.A.", "24 C.I.T.", "360 F. Supp. 2d", etc.
    s = re.split(r",\s+\d+\s+[A-Z]", s, maxsplit=1)[0]
    s = s.strip().rstrip(",")
    # & → and
    s = s.replace("&", "_and_")
    s = s.lower()
    # Non-alphanum → _
    s = re.sub(r"[^a-z0-9]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return s[:60] or "court_case"


def _norm_other(raw: str, nid: str) -> str:
    s = nid or raw or ""
    s = re.sub(r"[^a-z0-9_]+", "_", s.lower())
    s = re.sub(r"_+", "_", s).strip("_")
    return s[:60] or "other"


_NORMALIZERS = {
    "prior_ruling": _norm_prior_ruling,
    "hts": _norm_hts,
    "hts_chapter": _norm_hts_chapter,
    "hts_section": _norm_hts_section,
    "usc": _norm_usc,
    "cfr": _norm_cfr,
    "gri": _norm_gri,
    "treasury_decision": _norm_treasury_decision,
    "explanatory_note": _norm_explanatory_note,
    "court_case": _norm_court_case,
    "other": _norm_other,
}


def normalize_citation(citation: dict) -> dict:
    """Return a copy of `citation` with `normalized_id` rewritten to canonical form."""
    out = dict(citation)
    t = out.get("type", "other")
    raw = out.get("raw_string", "") or ""
    nid = out.get("normalized_id", "") or ""
    normalizer = _NORMALIZERS.get(t, _norm_other)
    try:
        canonical = normalizer(raw, nid)
        if canonical:
            out["normalized_id"] = canonical
    except Exception:
        pass
    return out


def normalize_all(citations: list[dict]) -> list[dict]:
    return [normalize_citation(c) for c in citations]
