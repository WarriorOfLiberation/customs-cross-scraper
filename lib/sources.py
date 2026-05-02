"""Per-source fetchers: HTSUS / USC / CFR / GRI / CBP CROSS / Treasury Decisions / Court / EN.

Adapted from `~/Downloads/data/scraper/fetch.py` (deterministic, pure-stdlib). Each fetcher
writes one .md file with YAML front-matter + verbatim body in a fenced code block. Missing
references write a stub with `fetch_status: missing` and a `note` explaining why — never a
silent drop.

Most fetchers are sync (urllib). stage_b runs them via asyncio.to_thread for parallelism
without rewriting the proven retrieval logic. Source-specific tier fallbacks are preserved
verbatim (e.g. CFR: eCFR API → GovInfo bulk XML probe → Cornell LII TOC walk).
"""
from __future__ import annotations

import datetime
import json
import os
import re
import subprocess
import urllib.error
import urllib.request
from pathlib import Path

UA = "adalat-ai-research/0.1 (sai@adalat.ai)"
TIMEOUT = 60


# ============================================================
# IO helpers
# ============================================================
def _now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _http_get(url: str, accept: str | None = None) -> tuple[bytes, str]:
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": accept or "*/*"})
    with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
        return r.read(), r.headers.get("content-type", "")


def _yaml_escape(s: str | None) -> str:
    if s is None:
        return ""
    s = str(s)
    if any(c in s for c in ":#[]{}&*!|>?'\"%@`,") or s.strip() != s:
        return json.dumps(s)
    return s


def write_md(
    path: str | Path,
    *,
    citation: str,
    source_url: str,
    status: str,
    edition: str = "",
    body: str = "",
    body_lang: str = "",
    note: str = "",
) -> None:
    front = ["---"]
    front.append(f"citation: {_yaml_escape(citation)}")
    front.append(f"source_url: {_yaml_escape(source_url)}")
    front.append(f'fetched_at: "{_now_iso()}"')
    front.append(f"fetch_status: {status}")
    front.append(f"edition: {_yaml_escape(edition)}")
    if note:
        front.append(f"note: {_yaml_escape(note)}")
    front.append("---")
    front.append("")

    if status == "missing" or not body:
        out = "\n".join(front) + "\n"
    elif body_lang:
        out = "\n".join(front) + f"\n```{body_lang}\n{body}\n```\n"
    else:
        out = "\n".join(front) + "\n" + body + "\n"

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(out)


def write_missing(path: str | Path, citation: str, reason: str, source_url: str = "") -> None:
    write_md(path, citation=citation, source_url=source_url, status="missing", note=reason)


def safe_filename(s: str, max_len: int = 80) -> str:
    s = re.sub(r"[^A-Za-z0-9._-]+", "_", s).strip("_")
    return s[:max_len] or "ref"


# ============================================================
# HTSUS — USITC reststop API (per-heading and per-chapter)
# ============================================================

# Fields relevant to classification reasoning; strip duty rates and quota noise.
_HTS_KEEP = {"htsno", "indent", "description", "superior", "units"}


def _hts_clean(items: list[dict]) -> list[dict]:
    return [{k: v for k, v in item.items() if k in _HTS_KEEP} for item in items]


def fetch_hts_heading(heading: str, out_path: str | Path) -> bool:
    """Fetch just the rows for a specific 4-digit HTSUS heading (e.g. '8537').

    Uses from=NNNN&to=NNNN+1 so only that heading's subtree is returned.
    Strips duty-rate / quota fields — only classification-relevant fields kept.
    """
    n = int(heading)
    url = (
        f"https://hts.usitc.gov/reststop/exportList?"
        f"from={n:04d}&to={n+1:04d}&format=JSON&styles=true"
    )
    try:
        data, _ = _http_get(url, accept="application/json")
        items = json.loads(data)
        if not items:
            write_missing(out_path, f"HTSUS {heading}",
                          f"No items returned for heading {heading}",
                          source_url=url)
            return False
        body = json.dumps(_hts_clean(items), indent=2)
        write_md(
            out_path,
            citation=f"HTSUS heading {heading}",
            source_url=url,
            status="ok",
            edition="current (USITC HTS API)",
            body=body,
            body_lang="json",
        )
        return True
    except Exception as e:
        write_missing(
            out_path,
            citation=f"HTSUS heading {heading}",
            reason=f"USITC API failure: {type(e).__name__}: {e}",
            source_url=url,
        )
        return False


def fetch_hts_chapter(chapter: int | str, out_path: str | Path) -> bool:
    """Fetch the full chapter (used for bare hts_chapter citations and chapter-only HTS ids).

    Strips duty-rate / quota fields.
    """
    NN = int(chapter)
    # Chapter 99 is the last chapter; to=10001 returns an empty array from the API.
    to_code = "9999" if NN == 99 else f"{NN+1:02d}01"
    url = (
        f"https://hts.usitc.gov/reststop/exportList?"
        f"from={NN:02d}01&to={to_code}&format=JSON&styles=true"
    )
    try:
        data, _ = _http_get(url, accept="application/json")
        items = json.loads(data)
        body = json.dumps(_hts_clean(items), indent=2)
        write_md(
            out_path,
            citation=f"HTSUS Chapter {NN:02d}",
            source_url=url,
            status="ok",
            edition="current (USITC HTS API)",
            body=body,
            body_lang="json",
        )
        return True
    except Exception as e:
        write_missing(
            out_path,
            citation=f"HTSUS Chapter {NN:02d}",
            reason=f"USITC API failure: {type(e).__name__}: {e}",
            source_url=url,
        )
        return False


# ============================================================
# Prior CBP rulings — local data/rulings/ first, then CROSS API
# ============================================================
def fetch_prior_ruling(num: str, out_path: str | Path, local_dir: str | Path | None = None) -> bool:
    if local_dir:
        for cand in (num, "0" + num, "00" + num):
            p = Path(local_dir) / f"{cand}.json"
            if p.exists():
                try:
                    j = json.load(open(p))
                    text = j.get("text", "")
                    if text:
                        write_md(
                            out_path,
                            citation=f"CBP Ruling {num}",
                            source_url=f"file://{p}",
                            status="ok",
                            edition=str(j.get("rulingDate", ""))[:10],
                            body=text,
                        )
                        return True
                except Exception:
                    pass

    url = f"https://rulings.cbp.gov/api/ruling/{num}"
    try:
        data, ct = _http_get(url, accept="application/json")
        if "json" in ct.lower() or data.lstrip().startswith(b"{"):
            j = json.loads(data)
            text = j.get("rulingText") or j.get("text") or j.get("rulingHtml") or ""
            if text and len(text) > 200:
                if "<" in text[:200] and ">" in text[:200]:
                    text = re.sub(r"<[^>]+>", "", text)
                write_md(
                    out_path,
                    citation=f"CBP Ruling {num}",
                    source_url=url,
                    status="ok",
                    edition=str(j.get("rulingDate", ""))[:10],
                    body=text,
                )
                return True
    except urllib.error.HTTPError:
        pass
    except Exception:
        pass

    write_missing(
        out_path,
        citation=f"CBP Ruling {num}",
        reason="Not in local corpus; CBP CROSS API returned no body (likely pre-CROSS or unindexed)",
        source_url=url,
    )
    return False


# ============================================================
# US Code — Cornell LII
# ============================================================
def fetch_usc(title: int | str, section: str, out_path: str | Path) -> bool:
    url = f"https://www.law.cornell.edu/uscode/text/{title}/{section}"
    try:
        data, _ = _http_get(url, accept="text/html")
        html = data.decode("utf-8", errors="replace")
        if len(html) < 1000:
            raise RuntimeError("response too small")
        write_md(
            out_path,
            citation=f"{title} U.S.C. § {section}",
            source_url=url,
            status="ok",
            edition="current (Cornell LII)",
            body=html,
            body_lang="html",
        )
        return True
    except Exception as e:
        write_missing(
            out_path,
            citation=f"{title} U.S.C. § {section}",
            reason=f"Cornell LII fetch failed: {e}",
            source_url=url,
        )
        return False


# ============================================================
# CFR — eCFR API → GovInfo bulk XML → Cornell LII
# ============================================================
def _fetch_govinfo_cfr_part(year: int, title: int, part: int) -> tuple[str | None, str | None]:
    for vol in (1, 2, 3, 4, 5):
        url = (
            f"https://www.govinfo.gov/bulkdata/CFR/{year}/title-{title}/"
            f"CFR-{year}-title{title}-vol{vol}.xml"
        )
        try:
            data, _ = _http_get(url, accept="application/xml")
            if not data or len(data) < 1000:
                continue
            xml = data.decode("utf-8", errors="replace")
            pat = (
                rf"<PART>\s*<EAR>\s*Pt\.\s*0*{re.escape(str(part))}\s*"
                rf"</EAR>.*?</PART>"
            )
            m = re.search(pat, xml, re.DOTALL)
            if m:
                return m.group(0), url
            pat2 = (
                rf'<DIV5\b[^>]*\bN="0*{re.escape(str(part))}"[^>]*'
                rf'TYPE="PART"[^>]*>.*?</DIV5>'
            )
            m = re.search(pat2, xml, re.DOTALL)
            if m:
                return m.group(0), url
        except Exception:
            continue
    return None, None


_CORNELL_SECTION_LINK_RE = re.compile(
    r'href="(/cfr/text/(\d+)/(\d+\.\d+(?:[a-z]+)?))"', re.IGNORECASE
)
_CORNELL_SUBPART_LINK_RE = re.compile(
    r'href="(/cfr/text/\d+/part-\d+/[^"]+)"', re.IGNORECASE
)


def _collect_section_links(html: str, title: int, part: int,
                           seen: set[str], section_paths: list[tuple[str, str]]) -> None:
    for m in _CORNELL_SECTION_LINK_RE.finditer(html):
        path, t, sec = m.group(1), m.group(2), m.group(3)
        if int(t) != int(title):
            continue
        if not sec.startswith(f"{part}."):
            continue
        if path in seen:
            continue
        seen.add(path)
        section_paths.append((sec, path))


def _fetch_cornell_cfr_part_full(title: int, part: int) -> tuple[str | None, str | None]:
    toc_url = f"https://www.law.cornell.edu/cfr/text/{title}/part-{part}"
    try:
        data, _ = _http_get(toc_url, accept="text/html")
        toc_html = data.decode("utf-8", errors="replace")
    except Exception:
        return None, None
    if len(toc_html) < 500:
        return None, None

    seen: set[str] = set()
    section_paths: list[tuple[str, str]] = []
    _collect_section_links(toc_html, title, part, seen, section_paths)

    # Cornell reorganized CFR parts to use subpart pages; individual section links no
    # longer appear on the part TOC, only subpart-level links do. Always traverse
    # subpart pages — the seen set prevents duplicates with any direct links already found.
    for sm in _CORNELL_SUBPART_LINK_RE.finditer(toc_html):
        subpart_url = f"https://www.law.cornell.edu{sm.group(1)}"
        try:
            data, _ = _http_get(subpart_url, accept="text/html")
            _collect_section_links(data.decode("utf-8", errors="replace"),
                                   title, part, seen, section_paths)
        except Exception:
            continue

    if not section_paths:
        return toc_html, toc_url

    def _key(spath: tuple[str, str]) -> tuple[int, int, str]:
        sec = spath[0]
        try:
            major, minor = sec.split(".")
            minor_num = re.match(r"(\d+)", minor)
            return (int(major), int(minor_num.group(1)) if minor_num else 0, minor)
        except Exception:
            return (9999, 9999, sec)

    section_paths.sort(key=_key)
    combined = [
        f"<!-- Cornell CFR Part {part} TOC -->\n",
        toc_html,
        "\n\n<!-- Section pages, fetched individually -->\n",
    ]
    for sec, path in section_paths:
        sec_url = f"https://www.law.cornell.edu{path}"
        try:
            data, _ = _http_get(sec_url, accept="text/html")
            html = data.decode("utf-8", errors="replace")
            if len(html) > 500:
                combined.append(f"\n<!-- §{sec} ({sec_url}) -->\n{html}\n")
        except Exception:
            combined.append(f"\n<!-- §{sec} ({sec_url}) — fetch failed -->\n")
    return "".join(combined), toc_url


def fetch_cfr(title: int | str, part: int | str, ruling_year: int, out_path: str | Path) -> bool:
    title, part = int(title), int(part)
    citation = f"{title} C.F.R. Part {part}"

    if ruling_year >= 2017:
        ecfr_url = (
            f"https://www.ecfr.gov/api/versioner/v1/full/"
            f"{ruling_year}-01-01/title-{title}.xml?part={part}"
        )
        try:
            data, _ = _http_get(ecfr_url, accept="application/xml")
            xml = data.decode("utf-8", errors="replace")
            if len(xml) > 2000 and ("<DIV5" in xml or "<PART" in xml):
                write_md(
                    out_path,
                    citation=citation,
                    source_url=ecfr_url,
                    status="ok",
                    edition=f"eCFR snapshot {ruling_year}-01-01",
                    body=xml,
                    body_lang="xml",
                )
                return True
        except Exception:
            pass

    earliest_govinfo = 1997
    target_year = max(ruling_year, earliest_govinfo)
    block, url = _fetch_govinfo_cfr_part(target_year, title, part)
    edition_note = ""
    if not block and target_year != ruling_year:
        edition_note = (
            f"closest available GovInfo edition (ruling year {ruling_year}; "
            f"GovInfo bulkdata starts {earliest_govinfo})"
        )
    if not block:
        current = datetime.datetime.now().year
        for y in range(target_year + 1, min(current + 1, target_year + 6)):
            block, url = _fetch_govinfo_cfr_part(y, title, part)
            if block:
                edition_note = f"closest available GovInfo edition (ruling year {ruling_year})"
                target_year = y
                break

    if block:
        write_md(
            out_path,
            citation=citation,
            source_url=url or "",
            status="ok",
            edition=f"GovInfo CFR {target_year} edition",
            body=block,
            body_lang="xml",
            note=edition_note,
        )
        return True

    combined, toc_url = _fetch_cornell_cfr_part_full(title, part)
    if combined and len(combined) > 5000:
        write_md(
            out_path,
            citation=citation,
            source_url=toc_url or "",
            status="ok",
            edition="current (Cornell LII — TOC + section pages)",
            body=combined,
            body_lang="html",
            note="GovInfo unavailable; Cornell TOC and per-section pages concatenated — current text, not historical",
        )
        return True

    write_missing(
        out_path,
        citation=citation,
        reason="GovInfo, eCFR, and Cornell LII all failed",
        source_url=f"https://www.law.cornell.edu/cfr/text/{title}/part-{part}",
    )
    return False


# ============================================================
# General Rules of Interpretation — USITC PDF (cached)
# ============================================================
def fetch_gri(out_path: str | Path, cache_dir: str | Path) -> bool:
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cached_txt = cache_dir / "gri.txt"
    cached_pdf = cache_dir / "gri.pdf"
    url = (
        "https://hts.usitc.gov/reststop/file?release=currentRelease"
        "&filename=General+Rules+of+Interpretation"
    )

    if not cached_txt.exists():
        try:
            data, _ = _http_get(url)
            with open(cached_pdf, "wb") as f:
                f.write(data)
            try:
                subprocess.run(
                    ["pdftotext", "-layout", str(cached_pdf), str(cached_txt)],
                    check=True,
                    timeout=30,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            except (FileNotFoundError, subprocess.SubprocessError):
                pass
        except Exception:
            pass

    if cached_txt.exists() and cached_txt.stat().st_size > 500:
        body = cached_txt.read_text(encoding="utf-8", errors="replace")
        write_md(
            out_path,
            citation="HTSUS General Rules of Interpretation (GRI 1–6 + Additional U.S. Rules)",
            source_url=url,
            status="ok",
            edition="current",
            body=body,
            body_lang="text",
        )
        return True

    write_missing(
        out_path,
        citation="HTSUS General Rules of Interpretation",
        reason="GRI PDF retrieval/conversion failed; install `pdftotext` (poppler) to enable",
        source_url=url,
    )
    return False


# ============================================================
# Always-stub types (best-effort; LLM-extracted Court / EN / TD references
# get a stub so consumers see the full citation set)
# ============================================================
def fetch_treasury_decision(td: str, out_path: str | Path) -> bool:
    write_missing(
        out_path,
        citation=f"T.D. {td}",
        reason=(
            "Treasury Decision retrieval requires date-to-Federal-Register mapping; "
            "not implemented. Search govinfo.gov manually for verbatim text."
        ),
    )
    return False


def fetch_explanatory_note(label: str, out_path: str | Path) -> bool:
    write_missing(
        out_path,
        citation=f"WCO Explanatory Note: {label}",
        reason=(
            "WCO Explanatory Notes are proprietary; no free verbatim source. "
            "Consult the WCO Harmonized System Explanatory Notes (subscription)."
        ),
    )
    return False


def fetch_court_case(citation_str: str, out_path: str | Path) -> bool:
    write_missing(
        out_path,
        citation=f"Court case: {citation_str}",
        reason=(
            "Court opinion retrieval requires CourtListener API auth (or paid Westlaw/Lexis). "
            "Older Customs Court / CCPA opinions are often unavailable on free public sources."
        ),
    )
    return False


def fetch_other(label: str, out_path: str | Path) -> bool:
    write_missing(
        out_path,
        citation=label,
        reason=(
            "No public verbatim source for this citation type "
            "(internal CBP procedure, named treatise, or private source)."
        ),
    )
    return False
