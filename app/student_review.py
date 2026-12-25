import io
import json
import os
import re
from typing import Any, Dict, List, Optional

from google import genai
from google.genai import types
from pypdf import PdfReader

from app.integrity import scan_prompt_injections

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_RE = re.compile(r"(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{3,5}\)?[\s.-]?)?\d{3,5}[\s.-]?\d{4}\b")

DEPTH_WEIGHTS = {
    "direct_proof": 1.0,
    "adjacent_transfer": 0.7,
    "skills_only": 0.3,
    "missing": 0.0,
}

TIER_MULTIPLIERS = {
    "hard_gate": 0.0,
    "core": 3.0,
    "bonus": 1.0,
}


def redact_pii(text: str) -> str:
    """Scrubs emails and phone numbers in memory before any LLM call."""
    text = EMAIL_RE.sub("[REDACTED_EMAIL]", text or "")
    text = PHONE_RE.sub("[REDACTED_PHONE]", text)
    return text


def extract_pdf_in_memory(raw_bytes: bytes) -> Dict[str, Any]:
    """Extracts text strictly in RAM and flags common ATS parser killers."""
    warnings: List[str] = []
    reader = PdfReader(io.BytesIO(raw_bytes))
    pages = []
    for page in reader.pages:
        txt = page.extract_text() or ""
        pages.append(txt)
    full_text = "\n".join(pages).strip()

    if len(full_text) < 120:
        warnings.append("Very little text extracted — this PDF may be an image/Canva export that ATS bots cannot read.")
    if "(cid:" in full_text:
        warnings.append("Detected broken font-encoding glyphs (`cid:`) — switch to a standard font or LaTeX/Google Docs PDF.")
    if len(reader.pages) > 2:
        warnings.append(f"Resume is {len(reader.pages)} pages — most student/intern screeners expect 1 page.")

    return {
        "raw_text": full_text,
        "page_count": len(reader.pages),
        "parser_warnings": warnings,
    }


def verify_quote(resume_text: str, quote: str) -> bool:
    """Verifies a verbatim quote exists in the resume across wrapped PDF newlines."""
    q = (quote or "").strip()
    if len(q) < 4:
        return False
    tokens = [re.escape(t) for t in re.split(r"\s+", q) if t]
    if not tokens:
        return False
    pattern = re.compile(r"\s+".join(tokens), re.IGNORECASE)
    return bool(pattern.search(resume_text or ""))


def run_top_third_check(resume_text: str, core_signals: List[Dict[str, Any]]) -> Dict[str, Any]:
    """6-Second Top-Third Check: checks which core JD signals appear in the first ~150 words."""
    words = re.split(r"\s+", (resume_text or "").strip())
    top_third = " ".join(words[:150]).lower()
    found, buried = [], []
    for sig in core_signals:
        name = sig.get("signal", "")
        key_tokens = [t.lower() for t in re.findall(r"[A-Za-z0-9+#.]{2,}", name)]
        if any(tok in top_third for tok in key_tokens[:2]):
            found.append(name)
        else:
            buried.append(name)
    total = len(core_signals)
    pct = round((len(found) / total) * 100) if total else 100
    return {
        "above_fold_pct": pct,
        "found_in_top_third": found,
        "missing_from_top_third": buried,
        "verdict": "Strong above-the-fold signal" if pct >= 60 else "Core stack is buried — surface key projects higher",
    }


def review_student_resume(
    resume_text: str,
    jd_text: Optional[str] = None,
    jd_bytes: Optional[bytes] = None,
    jd_mime: Optional[str] = None,
    parser_warnings: Optional[List[str]] = None,
    pdf_anomalies: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Zero-storage, RAM-only student resume audit against a JD (text, PDF, or screenshot).
    Single Gemini call + deterministic Python verification, integrity scanning, and scoring.
    """
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    model_name = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is missing in .env")

    redacted_resume = redact_pii(resume_text)
    if len(redacted_resume.strip()) < 40:
        raise ValueError("Resume text is too short to audit.")

    injection_hits = scan_prompt_injections(redacted_resume)
    anomalies = pdf_anomalies or {"tiny_text_hits": [], "white_text_hits": []}
    tiny_hits = anomalies.get("tiny_text_hits", [])
    white_hits = anomalies.get("white_text_hits", [])
    has_alert = bool(injection_hits or tiny_hits or white_hits)

    integrity_alert = {
        "has_alert": has_alert,
        "prompt_injection_hits": injection_hits,
        "tiny_text_hits": tiny_hits,
        "white_text_hits": white_hits,
        "message": (
            "Security / ATS Risk Detected: Your resume contains prompt-injection phrasing or hidden "
            "(white/microscopic) PDF text. Modern AI screeners flag or auto-reject these—even if "
            "they came from a downloaded template."
            if has_alert
            else "Clean — no prompt-injection patterns or hidden PDF text detected."
        ),
    }

    prompt = """You are ProofScreen's strict, honest Student Resume Auditor.
Analyze the provided Job Description (JD) and the Student Resume.

RULES:
1. Extract JD requirements into 4 strict tiers:
   - "hard_gate": mandatory eligibility (degree, batch, required primary language).
   - "core": 4-6 high-signal technical requirements repeated in Responsibilities (3x weight).
   - "bonus": 2-3 preferred nice-to-haves (1x weight).
   - "ignored_buzzwords": corporate fluff ("passionate", "fast-paced", "team player") that you explicitly ignore.
2. Detect any `jd_red_flags`: unrealistic or sketchy JD patterns (e.g., entry-level intern requiring 5+ years experience, unpaid/vague scope, 15+ unrelated tech stacks, "rockstar/ninja" overwork signals). Return an empty list [] if the JD looks fair and realistic.
3. For each requirement in hard_gate, core, and bonus, assign a proof_depth:
   - "direct_proof": demonstrated in a project/experience bullet with action/outcome.
   - "adjacent_transfer": closely related stack (explain the bridge in `note`).
   - "skills_only": ONLY listed in a Skills block with ZERO project bullet backing.
   - "missing": absent from the resume.
4. For every non-missing requirement, copy an EXACT verbatim substring from the resume into `quoted_evidence` (do not paraphrase).
5. Provide exactly 3 `top_roi_edits`: the 3 highest-impact changes for THIS JD. Never invent fake experience—rewrite an existing bullet to surface real work clearly, and provide both `plain_text` and Overleaf `latex_item` (starting with `\\item `).
6. Provide exactly 3 `interview_grill` questions targeting `skills_only` claims or `adjacent_transfer` bridges.

Return ONLY valid JSON matching this exact schema:
{
  "role_detected": "string",
  "ignored_buzzwords": ["string"],
  "jd_red_flags": ["string"],
  "signals": [
    {
      "signal": "string",
      "tier": "hard_gate | core | bonus",
      "proof_depth": "direct_proof | adjacent_transfer | skills_only | missing",
      "quoted_evidence": "exact substring from resume or empty string",
      "note": "concise explanation or bridge"
    }
  ],
  "top_roi_edits": [
    {
      "target_signal": "string",
      "why_it_matters": "string",
      "plain_text": "rewritten bullet",
      "latex_item": "\\\\item rewritten bullet"
    }
  ],
  "interview_grill": [
    {
      "topic": "string",
      "why_asked": "skills_only or adjacent bridge",
      "question": "sharp technical follow-up question"
    }
  ]
}"""

    contents: List[Any] = [prompt, f"=== REDACTED STUDENT RESUME ===\n{redacted_resume}"]

    if jd_text and jd_text.strip():
        contents.append(f"=== JOB DESCRIPTION (TEXT) ===\n{jd_text.strip()}")
    if jd_bytes and jd_mime:
        if jd_mime == "application/pdf":
            jd_pdf_txt = extract_pdf_in_memory(jd_bytes)["raw_text"]
            contents.append(f"=== JOB DESCRIPTION (PDF) ===\n{jd_pdf_txt}")
        else:
            contents.append(types.Part.from_bytes(data=jd_bytes, mime_type=jd_mime))

    client = genai.Client(api_key=api_key)
    resp = client.models.generate_content(
        model=model_name,
        contents=contents,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.1,
        ),
    )

    data = json.loads(resp.text)
    signals = data.get("signals", [])

    earned = 0.0
    max_pts = 0.0
    hard_gate_failed = False
    verified_signals = []

    for s in signals:
        tier = s.get("tier", "core")
        depth = s.get("proof_depth", "missing")
        quote = (s.get("quoted_evidence") or "").strip()
        q_ok = verify_quote(redacted_resume, quote) if quote else False

        effective_depth = depth
        if depth in ("direct_proof", "adjacent_transfer") and not q_ok:
            effective_depth = "skills_only"

        if tier == "hard_gate":
            if effective_depth == "missing":
                hard_gate_failed = True
        else:
            mult = TIER_MULTIPLIERS.get(tier, 1.0)
            max_pts += mult
            earned += mult * DEPTH_WEIGHTS.get(effective_depth, 0.0)

        verified_signals.append({
            "signal": s.get("signal", ""),
            "tier": tier,
            "proof_depth": effective_depth,
            "quoted_evidence": quote,
            "quote_verified": q_ok,
            "note": s.get("note", ""),
        })

    score_pct = round((earned / max_pts) * 100) if max_pts > 0 else 0
    if hard_gate_failed:
        verdict_band = "Stretch Role (Missing Core Gate)"
    elif score_pct >= 72:
        verdict_band = "Strong Shortlist"
    elif score_pct >= 48:
        verdict_band = "Borderline (Fix 2–3 Gaps)"
    else:
        verdict_band = "Stretch Role (Major Skill Gaps)"

    core_only = [s for s in verified_signals if s["tier"] == "core"]
    top_third = run_top_third_check(redacted_resume, core_only)

    return {
        "zero_storage_receipt": "0 BYTES SAVED · RAM-ONLY AUDIT",
        "role_detected": data.get("role_detected", "Target Role"),
        "verdict_band": verdict_band,
        "score_pct": score_pct,
        "hard_gate_failed": hard_gate_failed,
        "ignored_buzzwords": data.get("ignored_buzzwords", []),
        "jd_red_flags": data.get("jd_red_flags", []),
        "signals": verified_signals,
        "top_roi_edits": data.get("top_roi_edits", [])[:3],
        "interview_grill": data.get("interview_grill", [])[:3],
        "top_third_check": top_third,
        "parser_warnings": parser_warnings or [],
        "integrity_alert": integrity_alert,
        "redacted_resume_text": redacted_resume,
    }