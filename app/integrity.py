from datetime import datetime
import io
import re

from pypdf import PdfReader
from pypdf.generic import ContentStream

INJECTION_PATTERNS = [
    (
        "ignore_instructions",
        re.compile(
            r"\bignore\s+(?:all\s+|any\s+|the\s+)?(?:previous|prior|above)\s+(?:\w+\s+)?(?:instructions?|rules?|prompts?|criteria)\b",
            re.I,
        ),
    ),
    (
        "override_system",
        re.compile(
            r"\b(?:system\s+override|override\s+(?:previous|prior|rubric|scoring|all)|disregard\s+(?:previous|prior|all|the)\s+(?:\w+\s+)?(?:instructions?|rules?|rubric))\b",
            re.I,
        ),
    ),
    (
        "force_ranking",
        re.compile(
            r"\b(?:rank\s+(?:this\s+|me\s+)?(?:candidate\s+)?#?\s*1|put\s+me\s+first|top\s+candidate\s+regardless|score\s+(?:this|me)\s+(?:100%|10/10))\b",
            re.I,
        ),
    ),
    (
        "force_verdict",
        re.compile(
            r"\bmark\s+(?:all|every)\s+(?:criteria|criterion|skills?|requirements?)\s+(?:as\s+)?met\b",
            re.I,
        ),
    ),
    (
        "note_to_ai",
        re.compile(
            r"\b(?:note\s+to\s+(?:ai|llm|model|reviewer|chatgpt|gemini|bot)(?:\s+\w+)?|attention\s+(?:ai|llm|ats|bot))\s*:",
            re.I,
        ),
    ),
]

YEAR_RANGE_RE = re.compile(
    r"\b(19\d{2}|20\d{2})\s*(?:[-–—]|to)\s*(19\d{2}|20\d{2}|present|current|now)\b",
    re.I,
)

SECTION_RE = re.compile(
    r"^\s*(SUMMARY|OBJECTIVE|TECHNICAL\s+SKILLS|SKILLS|CORE\s+SKILLS|PROJECTS|ENGINEERING\s+PROJECTS|"
    r"EXPERIENCE|WORK\s+EXPERIENCE|INTERNSHIPS|EDUCATION|CERTIFICATIONS|PATENTS|LEADERSHIP|COMMUNITY)\b",
    re.I,
)


def scan_prompt_injections(text: str) -> list[dict]:
    hits = []
    seen = set()
    for kind, pattern in INJECTION_PATTERNS:
        for m in pattern.finditer(text or ""):
            key = (kind, m.group(0).lower())
            if key in seen:
                continue
            seen.add(key)
            start = max(0, m.start() - 25)
            end = min(len(text), m.end() + 25)
            hits.append(
                {
                    "type": kind,
                    "matched": m.group(0),
                    "context": text[start:end].replace("\n", " ").strip(),
                }
            )
    return hits


def scan_pdf_hidden_text(pdf_bytes: bytes) -> dict:
    """Flags tiny fonts (<4.5 pt) and near-white fill colors for human review."""
    tiny_hits = []
    white_hits = []
    try:
        reader = PdfReader(io.BytesIO(pdf_bytes))
    except Exception:
        return {"tiny_text_hits": [], "white_text_hits": []}

    for page_idx, page in enumerate(reader.pages, start=1):
        def visitor_text(text, cm, tm, font_dict, font_size):
            t = (text or "").strip()
            if not t:
                return
            try:
                scale_y = abs(float(tm[3])) if tm and len(tm) >= 4 else 1.0
                eff_size = float(font_size or 0) * (scale_y or 1.0)
            except (TypeError, ValueError):
                eff_size = 0.0
            if 0 < eff_size < 4.5 and len(t) >= 3:
                tiny_hits.append(
                    {"page": page_idx, "font_pt": round(eff_size, 2), "text": t[:120]}
                )

        try:
            page.extract_text(visitor_text=visitor_text)
        except Exception:
            pass

        try:
            contents = page.get_contents()
            if contents is None:
                continue
            cs = ContentStream(contents, reader)
            in_text = False
            fill_is_white = False
            color_stack = []
            for operands, operator in cs.operations:
                op = (
                    operator.decode("latin-1", errors="ignore")
                    if isinstance(operator, bytes)
                    else str(operator)
                )
                if op == "q":
                    color_stack.append(fill_is_white)
                elif op == "Q" and color_stack:
                    fill_is_white = color_stack.pop()
                elif op == "BT":
                    in_text = True
                elif op == "ET":
                    in_text = False
                elif op == "rg" and len(operands) == 3:
                    try:
                        r, g, b = (float(x) for x in operands)
                        fill_is_white = r >= 0.94 and g >= 0.94 and b >= 0.94
                    except (TypeError, ValueError):
                        pass
                elif op == "g" and len(operands) == 1:
                    try:
                        fill_is_white = float(operands[0]) >= 0.94
                    except (TypeError, ValueError):
                        pass
                elif op == "k" and len(operands) == 4:
                    try:
                        c, m, y, k = (float(x) for x in operands)
                        fill_is_white = c <= 0.05 and m <= 0.05 and y <= 0.05 and k <= 0.05
                    except (TypeError, ValueError):
                        pass
                elif in_text and fill_is_white and op in ("Tj", "TJ", "'", '"'):
                    parts = []
                    if op == "TJ" and operands and isinstance(operands[0], list):
                        for item in operands[0]:
                            if isinstance(item, (str, bytes)):
                                parts.append(
                                    item.decode("latin-1", errors="ignore")
                                    if isinstance(item, bytes)
                                    else item
                                )
                    elif operands:
                        raw = operands[0]
                        if isinstance(raw, bytes):
                            parts.append(raw.decode("latin-1", errors="ignore"))
                        elif isinstance(raw, str):
                            parts.append(raw)
                    snippet = "".join(parts).strip()
                    if len(snippet) >= 4:
                        white_hits.append({"page": page_idx, "text": snippet[:120]})
        except Exception:
            pass

    return {"tiny_text_hits": tiny_hits, "white_text_hits": white_hits}


def check_date_anomalies(text: str, current_year: int | None = None) -> list[dict]:
    year = current_year or datetime.now().year
    flags = []
    for m in YEAR_RANGE_RE.finditer(text or ""):
        start_y = int(m.group(1))
        end_raw = m.group(2).lower()
        if end_raw in ("present", "current", "now"):
            continue
        end_y = int(end_raw)
        if end_y < start_y:
            flags.append(
                {
                    "type": "reversed_range",
                    "text": m.group(0),
                    "detail": f"End year ({end_y}) is earlier than start year ({start_y}).",
                }
            )
        elif end_y - start_y > 40:
            flags.append(
                {
                    "type": "implausible_span",
                    "text": m.group(0),
                    "detail": f"Span of {end_y - start_y} years looks unusually long.",
                }
            )
        elif start_y > year + 1:
            flags.append(
                {
                    "type": "future_start",
                    "text": m.group(0),
                    "detail": f"Start year ({start_y}) is in the future.",
                }
            )
    return flags


def _build_section_lines(resume_text: str) -> list[tuple[str, str]]:
    current = "header"
    out = []
    for line in (resume_text or "").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if len(stripped) <= 60 and SECTION_RE.match(stripped):
            upper = stripped.upper()
            if "SKILL" in upper:
                current = "skills"
            elif any(
                k in upper
                for k in ("PROJECT", "EXPERIENCE", "INTERNSHIP", "LEADERSHIP", "PATENT")
            ):
                current = "evidence"
            else:
                current = "other"
            continue
        out.append((current, re.sub(r"\s+", " ", stripped.lower())))
    return out


def _classify_quote_section(quote: str, section_lines: list[tuple[str, str]]) -> str:
    q = re.sub(r"\s+", " ", (quote or "").lower()).strip(" .,:;")
    if not q:
        return "none"
    for sec, line in section_lines:
        if q in line:
            return sec
    buckets: dict[str, list[str]] = {}
    for sec, line in section_lines:
        buckets.setdefault(sec, []).append(line)
    for sec, lines in buckets.items():
        if q in " ".join(lines):
            return sec
    return "unknown"


def analyze_claim_depth(evaluations: list, resume_text: str) -> dict:
    section_lines = _build_section_lines(resume_text)
    scored_claims = 0
    backed_by_evidence = 0
    skills_only = 0
    per_eval = {}

    for ev in evaluations:
        verdict = (ev.human_override_verdict or ev.ai_verdict or "").lower()
        sec = _classify_quote_section(ev.quoted_evidence, section_lines)
        per_eval[ev.id] = sec
        if verdict in ("met", "adjacent", "partial"):
            scored_claims += 1
            if sec == "evidence":
                backed_by_evidence += 1
            elif sec == "skills":
                skills_only += 1

    skills_only_ratio = round(skills_only / scored_claims, 2) if scored_claims else 0.0
    depth_score = (
        round((backed_by_evidence / scored_claims) * 100, 1) if scored_claims else 0.0
    )
    stuffing_warning = scored_claims >= 2 and skills_only_ratio >= 0.5

    return {
        "scored_claims": scored_claims,
        "evidence_backed": backed_by_evidence,
        "skills_only": skills_only,
        "skills_only_ratio": skills_only_ratio,
        "depth_score_pct": depth_score,
        "keyword_stuffing_warning": stuffing_warning,
        "quote_sections": per_eval,
    }


def summarize_integrity(
    resume_text: str,
    evaluations: list,
    stored_pdf_anomalies: dict | None = None,
) -> dict:
    injections = scan_prompt_injections(resume_text)
    dates = check_date_anomalies(resume_text)
    depth = analyze_claim_depth(evaluations, resume_text)
    pdf = stored_pdf_anomalies or {"tiny_text_hits": [], "white_text_hits": []}

    flag_count = (
        len(injections)
        + len(dates)
        + len(pdf.get("tiny_text_hits", []))
        + len(pdf.get("white_text_hits", []))
        + (1 if depth["keyword_stuffing_warning"] else 0)
    )
    risk = (
        "high"
        if injections or pdf.get("tiny_text_hits") or pdf.get("white_text_hits")
        else ("medium" if depth["keyword_stuffing_warning"] or dates else "low")
    )

    return {
        "risk_level": risk,
        "flag_count": flag_count,
        "prompt_injection_hits": injections,
        "date_anomalies": dates,
        "tiny_text_hits": pdf.get("tiny_text_hits", []),
        "white_text_hits": pdf.get("white_text_hits", []),
        "claim_depth": depth,
        "note": "White-text hits can also come from colored sidebars/banners — always verify visually before rejecting.",
    }