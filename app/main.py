from contextlib import asynccontextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Literal, Optional

from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sqlalchemy import select, text
from sqlalchemy.orm import Session, selectinload

from app.db import Base, SessionLocal, engine, get_db
from app.evaluator import evaluate_resume_with_gemini
from app.fairness_audit import (
    apply_counterfactual_swaps,
    compute_fairness_drift,
    summarize_job_fairness,
)
from app.github_verifier import extract_github_username, verify_github_profile
from app.integrity import scan_pdf_hidden_text, scan_prompt_injections, summarize_integrity
from app.interview_agent import (
    evaluate_gap_answer,
    generate_gap_questions,
    select_priority_gaps,
)
from app.models import (
    Candidate,
    Criterion,
    Evaluation,
    FairnessAudit,
    GapQuestion,
    GitHubProof,
    IntegrityReport,
    Job,
)
from app.pdf_parser import (
    clean_extracted_text,
    extract_pdf_text,
    hash_text,
    next_candidate_label,
    redact_pii,
)
from app.rediscovery import find_rediscovery_matches
from app.scorer import compute_candidate_score
from app.seed import seed_demo_data
from app.student_review import extract_pdf_in_memory, review_student_resume
from app.verifier import verify_quote

INDEX_FILE = Path(__file__).resolve().parent / "static" / "index.html"


@asynccontextmanager
async def lifespan(app: FastAPI):
    Base.metadata.create_all(bind=engine)
    with SessionLocal() as db:
        seed_demo_data(db)
    yield


app = FastAPI(title="ProofScreen API", version="0.8.0", lifespan=lifespan)
from app.crawler_guard import register_crawler_guard
register_crawler_guard(app)

class CriterionInput(BaseModel):
    name: str
    is_knockout: bool = False
    weight: float = Field(default=1.0, ge=0.0)


class CreateJobRequest(BaseModel):
    title: str
    description: str
    criteria: list[CriterionInput] = Field(min_length=1)


class CreateCandidateTextRequest(BaseModel):
    resume_text: str


class OverrideRequest(BaseModel):
    verdict: Optional[Literal["met", "adjacent", "partial", "unclear", "missing"]] = None
    human_note: Optional[str] = None


class GapAnswerRequest(BaseModel):
    answer: str


def _parse_json_safe(raw: Optional[str]) -> Optional[dict]:
    if not raw:
        return None
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return None


def _parse_json_list_safe(raw: Optional[str]) -> list:
    if not raw:
        return []
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, list) else []
    except json.JSONDecodeError:
        return []


def _serialize_gap_question(gq: GapQuestion, criterion_name: str = "") -> dict:
    has_answer = bool((gq.answer_text or "").strip()) and gq.answer_verdict is not None
    return {
        "question_id": gq.id,
        "candidate_id": gq.candidate_id,
        "criterion_id": gq.criterion_id,
        "criterion": criterion_name or (gq.criterion.name if gq.criterion else ""),
        "question": gq.question,
        "what_good_looks_like": gq.what_good_looks_like,
        "model_used": gq.model_used,
        "answered": has_answer,
        "answer_text": gq.answer_text,
        "answer_verdict": gq.answer_verdict,
        "answer_quote": gq.answer_quote,
        "answer_quote_verified": bool(gq.answer_quote_verified) if has_answer else None,
        "answer_match_type": gq.answer_match_type if has_answer else None,
        "answer_note": gq.answer_note,
        "answer_injection_hits": _parse_json_list_safe(gq.answer_injection_hits_json),
        "created_at": gq.created_at.isoformat() if gq.created_at else None,
        "answered_at": gq.answered_at.isoformat() if gq.answered_at else None,
    }


def _serialize_fairness_audit(audit: FairnessAudit, include_full_report: bool = True) -> dict:
    base = {
        "audit_id": audit.id,
        "candidate_id": audit.candidate_id,
        "persona_key": audit.persona_key,
        "model_used": audit.model_used,
        "fairness_status": audit.fairness_status,
        "baseline_score_pct": audit.baseline_score_pct,
        "counterfactual_score_pct": audit.counterfactual_score_pct,
        "score_delta_pct": audit.score_delta_pct,
        "knockout_flipped": audit.knockout_flipped,
        "verdict_flips_count": audit.verdict_flips_count,
        "created_at": audit.created_at.isoformat() if audit.created_at else None,
    }
    if include_full_report:
        report = _parse_json_safe(audit.report_json) or {}
        return {**base, **report}
    return base


def _handle_ai_error(exc: Exception) -> HTTPException:
    if isinstance(exc, RuntimeError):
        return HTTPException(status_code=503, detail=str(exc))
    err_text = str(exc)
    if "429" in err_text or "RESOURCE_EXHAUSTED" in err_text:
        return HTTPException(
            status_code=429,
            detail="Gemini free-tier rate limit reached. Wait a moment or try GEMINI_MODEL=gemini-3.5-flash-lite.",
        )
    return HTTPException(status_code=502, detail=f"AI call failed: {err_text}")


def _save_candidate(
    db: Session,
    job_id: int,
    cleaned_text: str,
    redacted_items: int,
    pdf_anomalies: Optional[dict] = None,
) -> dict:
    job = db.get(Job, job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    digest = hash_text(cleaned_text)
    existing = db.scalar(
        select(Candidate).where(Candidate.job_id == job_id, Candidate.resume_hash == digest)
    )
    if existing:
        raise HTTPException(
            status_code=409,
            detail=f"Duplicate resume: already uploaded as {existing.label}.",
        )

    existing_labels = set(
        db.scalars(select(Candidate.label).where(Candidate.job_id == job_id)).all()
    )
    label = next_candidate_label(existing_labels)

    cand = Candidate(
        job_id=job_id,
        label=label,
        resume_text=cleaned_text,
        resume_hash=digest,
    )
    db.add(cand)
    db.flush()

    stored_anomalies = (
        pdf_anomalies
        if pdf_anomalies is not None
        else {"tiny_text_hits": [], "white_text_hits": []}
    )
    db.add(
        IntegrityReport(
            candidate_id=cand.id,
            pdf_anomalies_json=json.dumps(stored_anomalies),
        )
    )
    db.commit()
    db.refresh(cand)

    return {
        "candidate_id": cand.id,
        "job_id": cand.job_id,
        "label": cand.label,
        "redacted_items": redacted_items,
        "github_username_detected": extract_github_username(cleaned_text),
        "preview": cleaned_text[:240],
        "status": "uploaded (not yet evaluated)",
        "integrity": summarize_integrity(cleaned_text, [], stored_anomalies),
    }


@app.get("/")
def root():
    return FileResponse(INDEX_FILE)


@app.get("/health")
def health(db: Session = Depends(get_db)):
    db.execute(text("SELECT 1"))
    return {"status": "ok", "database": "sqlite connected"}


@app.post("/student/review")
async def student_review_endpoint(
    resume_text: Optional[str] = Form(default=None),
    resume_pdf: Optional[UploadFile] = File(default=None),
    jd_text: Optional[str] = Form(default=None),
    jd_file: Optional[UploadFile] = File(default=None),
):
    """Zero-storage, RAM-only student resume audit against a text, PDF, or image JD."""
    parser_warnings = []
    pdf_anomalies = None
    extracted_resume = (resume_text or "").strip()

    if resume_pdf is not None:
        raw = await resume_pdf.read()
        pdf_info = extract_pdf_in_memory(raw)
        extracted_resume = pdf_info["raw_text"]
        parser_warnings = pdf_info["parser_warnings"]
        pdf_anomalies = scan_pdf_hidden_text(raw)

    if not extracted_resume:
        raise HTTPException(status_code=400, detail="Provide a resume PDF or resume text.")

    jd_bytes = None
    jd_mime = None
    if jd_file is not None:
        jd_bytes = await jd_file.read()
        jd_mime = jd_file.content_type or "application/pdf"

    if not (jd_text and jd_text.strip()) and not jd_bytes:
        raise HTTPException(
            status_code=400,
            detail="Provide a Job Description (text, PDF, or screenshot).",
        )

    try:
        return review_student_resume(
            resume_text=extracted_resume,
            jd_text=jd_text,
            jd_bytes=jd_bytes,
            jd_mime=jd_mime,
            parser_warnings=parser_warnings,
            pdf_anomalies=pdf_anomalies,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise _handle_ai_error(exc)


@app.get("/jobs")
def list_jobs(db: Session = Depends(get_db)):
    jobs = db.scalars(select(Job).order_by(Job.id)).all()
    return [{"id": j.id, "title": j.title, "description": j.description} for j in jobs]


@app.post("/jobs", status_code=201)
def create_job(payload: CreateJobRequest, db: Session = Depends(get_db)):
    title = payload.title.strip()
    description = payload.description.strip()
    if not title or not description:
        raise HTTPException(status_code=400, detail="Title and description cannot be empty.")

    job = Job(title=title, description=description)
    db.add(job)
    db.flush()

    created_criteria = []
    for idx, item in enumerate(payload.criteria, start=1):
        name = item.name.strip()
        if not name:
            raise HTTPException(status_code=400, detail="Criterion name cannot be empty.")
        crit = Criterion(
            job_id=job.id,
            name=name,
            is_knockout=item.is_knockout,
            weight=0.0 if item.is_knockout else item.weight,
            position=idx,
        )
        db.add(crit)
        db.flush()
        created_criteria.append(
            {
                "id": crit.id,
                "name": crit.name,
                "is_knockout": crit.is_knockout,
                "weight": crit.weight,
                "position": crit.position,
            }
        )

    db.commit()
    return {
        "id": job.id,
        "title": job.title,
        "description": job.description,
        "criteria": created_criteria,
    }


@app.post("/jobs/{job_id}/candidates/pdf", status_code=201)
async def upload_candidate_pdf(
    job_id: int,
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
):
    data = await file.read()
    try:
        parsed = extract_pdf_text(data)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    pdf_anomalies = scan_pdf_hidden_text(data)
    result = _save_candidate(
        db, job_id, parsed["text"], parsed["redacted_items"], pdf_anomalies
    )
    result["page_count"] = parsed["page_count"]
    return result


@app.post("/jobs/{job_id}/candidates/text", status_code=201)
def upload_candidate_text(
    job_id: int,
    payload: CreateCandidateTextRequest,
    db: Session = Depends(get_db),
):
    cleaned = clean_extracted_text(payload.resume_text)
    if len(cleaned) < 20:
        raise HTTPException(status_code=400, detail="Resume text is too short.")

    redacted, redacted_count = redact_pii(cleaned)
    return _save_candidate(db, job_id, redacted, redacted_count)


@app.post("/candidates/{candidate_id}/evaluate")
def evaluate_candidate(
    candidate_id: int,
    force: bool = Query(default=False, description="Set true to re-run AI even if already cached."),
    db: Session = Depends(get_db),
):
    cand = db.scalar(
        select(Candidate)
        .where(Candidate.id == candidate_id)
        .options(
            selectinload(Candidate.job).selectinload(Job.criteria),
            selectinload(Candidate.evaluations),
            selectinload(Candidate.gap_questions),
        )
    )
    if not cand:
        raise HTTPException(status_code=404, detail="Candidate not found")
    if not cand.job.criteria:
        raise HTTPException(status_code=400, detail="This job has no rubric criteria.")

    existing_by_crit = {ev.criterion_id: ev for ev in cand.evaluations}
    if existing_by_crit and not force:
        scored = compute_candidate_score(
            cand.job.criteria, cand.evaluations, cand.gap_questions
        )
        return {
            "candidate_id": cand.id,
            "label": cand.label,
            "cached": True,
            "message": "Using saved evaluations. Pass force=true to re-run AI.",
            **scored,
        }

    try:
        ai_result = evaluate_resume_with_gemini(cand.job.criteria, cand.resume_text)
    except Exception as exc:
        raise _handle_ai_error(exc)

    saved_evals = []
    for row in ai_result["evaluations"]:
        chk = verify_quote(row["quoted_evidence"], cand.resume_text)
        ev = existing_by_crit.get(row["criterion_id"])
        if ev is None:
            ev = Evaluation(
                candidate_id=cand.id,
                criterion_id=row["criterion_id"],
                ai_verdict=row["verdict"],
                quoted_evidence=row["quoted_evidence"],
                ai_note=row["note"],
                quote_verified=chk["verified"],
                match_type=chk["match_type"],
                match_confidence=chk["confidence"],
            )
            db.add(ev)
        else:
            ev.ai_verdict = row["verdict"]
            ev.quoted_evidence = row["quoted_evidence"]
            ev.ai_note = row["note"]
            ev.quote_verified = chk["verified"]
            ev.match_type = chk["match_type"]
            ev.match_confidence = chk["confidence"]
        saved_evals.append(ev)

    db.commit()
    for ev in saved_evals:
        db.refresh(ev)

    scored = compute_candidate_score(cand.job.criteria, saved_evals, cand.gap_questions)
    return {
        "candidate_id": cand.id,
        "label": cand.label,
        "cached": False,
        "model": ai_result["model"],
        **scored,
    }


@app.post("/candidates/{candidate_id}/gap-questions")
def create_candidate_gap_questions(
    candidate_id: int,
    force: bool = Query(
        default=False,
        description="Set true to regenerate questions (resets saved answers for regenerated gaps).",
    ),
    max_questions: int = Query(default=4, ge=1, le=6),
    db: Session = Depends(get_db),
):
    cand = db.scalar(
        select(Candidate)
        .where(Candidate.id == candidate_id)
        .options(
            selectinload(Candidate.job).selectinload(Job.criteria),
            selectinload(Candidate.evaluations),
            selectinload(Candidate.gap_questions).selectinload(GapQuestion.criterion),
        )
    )
    if not cand:
        raise HTTPException(status_code=404, detail="Candidate not found")
    if not cand.evaluations:
        raise HTTPException(
            status_code=400,
            detail="Run AI evaluation on this candidate before generating gap questions.",
        )

    if cand.gap_questions and not force:
        return {
            "candidate_id": cand.id,
            "label": cand.label,
            "cached": True,
            "questions": [_serialize_gap_question(gq) for gq in cand.gap_questions],
        }

    base_scored = compute_candidate_score(cand.job.criteria, cand.evaluations)
    gaps = select_priority_gaps(base_scored["details"], max_questions=max_questions)
    if not gaps:
        return {
            "candidate_id": cand.id,
            "label": cand.label,
            "cached": False,
            "questions": [],
            "message": "No open or unverified gaps to clarify — all criteria are verified MET or human-reviewed.",
        }

    try:
        generated = generate_gap_questions(cand.resume_text, gaps)
    except Exception as exc:
        raise _handle_ai_error(exc)

    existing_by_crit = {gq.criterion_id: gq for gq in cand.gap_questions}
    crit_name_by_id = {c.id: c.name for c in cand.job.criteria}
    saved_questions = []

    for item in generated["questions"]:
        cid = item["criterion_id"]
        gq = existing_by_crit.get(cid)
        if gq is None:
            gq = GapQuestion(
                candidate_id=cand.id,
                criterion_id=cid,
                question=item["question"],
                what_good_looks_like=item["what_good_looks_like"],
                model_used=generated["model"],
            )
            db.add(gq)
        else:
            gq.question = item["question"]
            gq.what_good_looks_like = item["what_good_looks_like"]
            gq.model_used = generated["model"]
            gq.answer_text = None
            gq.answer_verdict = None
            gq.answer_quote = ""
            gq.answer_quote_verified = False
            gq.answer_match_type = "none"
            gq.answer_note = ""
            gq.answer_injection_hits_json = "[]"
            gq.answered_at = None
        saved_questions.append(gq)

    db.commit()
    for gq in saved_questions:
        db.refresh(gq)

    return {
        "candidate_id": cand.id,
        "label": cand.label,
        "cached": False,
        "model": generated["model"],
        "questions": [
            _serialize_gap_question(gq, crit_name_by_id.get(gq.criterion_id, ""))
            for gq in saved_questions
        ],
    }


@app.get("/candidates/{candidate_id}/gap-questions")
def list_candidate_gap_questions(candidate_id: int, db: Session = Depends(get_db)):
    cand = db.scalar(
        select(Candidate)
        .where(Candidate.id == candidate_id)
        .options(selectinload(Candidate.gap_questions).selectinload(GapQuestion.criterion))
    )
    if not cand:
        raise HTTPException(status_code=404, detail="Candidate not found")

    return {
        "candidate_id": cand.id,
        "label": cand.label,
        "questions": [_serialize_gap_question(gq) for gq in cand.gap_questions],
    }


@app.post("/gap-questions/{question_id}/answer")
def submit_gap_answer(
    question_id: int,
    payload: GapAnswerRequest,
    db: Session = Depends(get_db),
):
    gq = db.scalar(
        select(GapQuestion)
        .where(GapQuestion.id == question_id)
        .options(
            selectinload(GapQuestion.criterion),
            selectinload(GapQuestion.candidate)
            .selectinload(Candidate.job)
            .selectinload(Job.criteria),
            selectinload(GapQuestion.candidate).selectinload(Candidate.evaluations),
            selectinload(GapQuestion.candidate).selectinload(Candidate.gap_questions),
        )
    )
    if not gq:
        raise HTTPException(status_code=404, detail="Gap question not found")

    cleaned = clean_extracted_text(payload.answer)
    if len(cleaned) < 5:
        raise HTTPException(status_code=400, detail="Answer is too short.")

    redacted_answer, redacted_count = redact_pii(cleaned)
    injection_hits = scan_prompt_injections(redacted_answer)

    cand = gq.candidate
    crit = gq.criterion
    prior_ev = next((e for e in cand.evaluations if e.criterion_id == crit.id), None)

    try:
        res = evaluate_gap_answer(
            criterion_name=crit.name,
            is_knockout=crit.is_knockout,
            prior_verdict=prior_ev.ai_verdict if prior_ev else "missing",
            prior_quote=prior_ev.quoted_evidence if prior_ev else "",
            question=gq.question,
            answer_text=redacted_answer,
        )
    except Exception as exc:
        raise _handle_ai_error(exc)

    chk = verify_quote(res["quoted_evidence"], redacted_answer)
    now = datetime.now(timezone.utc)

    gq.answer_text = redacted_answer
    gq.answer_verdict = res["verdict"]
    gq.answer_quote = res["quoted_evidence"]
    gq.answer_quote_verified = chk["verified"]
    gq.answer_match_type = chk["match_type"]
    gq.answer_note = res["note"]
    gq.answer_injection_hits_json = json.dumps(injection_hits)
    gq.answered_at = now

    db.commit()
    db.refresh(gq)

    updated_score = compute_candidate_score(
        cand.job.criteria, cand.evaluations, cand.gap_questions
    )
    return {
        "model": res["model"],
        "redacted_items": redacted_count,
        "question": _serialize_gap_question(gq, crit.name),
        "updated_candidate_score": {
            "candidate_id": cand.id,
            "label": cand.label,
            "score_pct": updated_score["score_pct"],
            "earned_points": updated_score["earned_points"],
            "max_points": updated_score["max_points"],
            "knockout_failed": updated_score["knockout_failed"],
            "gaps_answered_count": updated_score["gaps_answered_count"],
            "gaps_resolved_count": updated_score["gaps_resolved_count"],
        },
    }


@app.post("/candidates/{candidate_id}/verify-github")
def verify_candidate_github(
    candidate_id: int,
    force: bool = Query(default=False, description="Set true to bypass cached GitHub proof."),
    username: Optional[str] = Query(
        default=None, description="Optional override GitHub username if missing from resume."
    ),
    db: Session = Depends(get_db),
):
    cand = db.scalar(
        select(Candidate)
        .where(Candidate.id == candidate_id)
        .options(
            selectinload(Candidate.job).selectinload(Job.criteria),
            selectinload(Candidate.github_proof),
        )
    )
    if not cand:
        raise HTTPException(status_code=404, detail="Candidate not found")

    existing = cand.github_proof
    if (
        existing
        and not force
        and not username
        and existing.status not in ("rate_limited", "api_error", "pending")
    ):
        cached_data = _parse_json_safe(existing.proof_json) or {}
        return {
            "candidate_id": cand.id,
            "label": cand.label,
            "cached": True,
            "checked_at": existing.checked_at.isoformat(),
            **cached_data,
        }

    detected_username = (username or "").strip() or extract_github_username(cand.resume_text)
    proof = verify_github_profile(cand.job.criteria, detected_username)
    now = datetime.now(timezone.utc)

    if existing is None:
        existing = GitHubProof(
            candidate_id=cand.id,
            github_username=proof.get("username"),
            status=proof["status"],
            proof_json=json.dumps(proof),
            checked_at=now,
        )
        db.add(existing)
    else:
        existing.github_username = proof.get("username")
        existing.status = proof["status"]
        existing.proof_json = json.dumps(proof)
        existing.checked_at = now

    db.commit()
    return {
        "candidate_id": cand.id,
        "label": cand.label,
        "cached": False,
        "checked_at": now.isoformat(),
        **proof,
    }


@app.get("/candidates/{candidate_id}/rediscovery")
def get_candidate_rediscovery(
    candidate_id: int,
    min_pct: float = Query(default=40.0, ge=0.0, le=100.0),
    db: Session = Depends(get_db),
):
    cand = db.get(Candidate, candidate_id)
    if not cand:
        raise HTTPException(status_code=404, detail="Candidate not found")

    all_jobs = db.scalars(
        select(Job).options(selectinload(Job.criteria)).order_by(Job.id)
    ).all()
    matches = find_rediscovery_matches(cand.resume_text, cand.job_id, all_jobs, min_pct=min_pct)
    return {
        "candidate_id": cand.id,
        "label": cand.label,
        "current_job_id": cand.job_id,
        "matches": matches,
    }


@app.post("/candidates/{candidate_id}/refer/{target_job_id}", status_code=201)
def refer_candidate_to_job(
    candidate_id: int,
    target_job_id: int,
    db: Session = Depends(get_db),
):
    cand = db.scalar(
        select(Candidate)
        .where(Candidate.id == candidate_id)
        .options(selectinload(Candidate.integrity_report))
    )
    if not cand:
        raise HTTPException(status_code=404, detail="Candidate not found")

    if cand.job_id == target_job_id:
        raise HTTPException(status_code=400, detail="Candidate is already in that job.")

    target_job = db.get(Job, target_job_id)
    if not target_job:
        raise HTTPException(status_code=404, detail="Target job not found")

    existing = db.scalar(
        select(Candidate).where(
            Candidate.job_id == target_job_id,
            Candidate.resume_hash == cand.resume_hash,
        )
    )
    if existing:
        raise HTTPException(
            status_code=409,
            detail=f"Candidate already exists in '{target_job.title}' as {existing.label}.",
        )

    existing_labels = set(
        db.scalars(select(Candidate.label).where(Candidate.job_id == target_job_id)).all()
    )
    new_label = next_candidate_label(existing_labels)

    clone = Candidate(
        job_id=target_job_id,
        label=new_label,
        resume_text=cand.resume_text,
        resume_hash=cand.resume_hash,
    )
    db.add(clone)
    db.flush()

    anomalies_json = (
        cand.integrity_report.pdf_anomalies_json
        if cand.integrity_report
        else json.dumps({"tiny_text_hits": [], "white_text_hits": []})
    )
    db.add(IntegrityReport(candidate_id=clone.id, pdf_anomalies_json=anomalies_json))
    db.commit()
    db.refresh(clone)

    return {
        "new_candidate_id": clone.id,
        "label": clone.label,
        "target_job_id": target_job.id,
        "target_job_title": target_job.title,
        "referred_from_candidate_id": cand.id,
        "status": "referred (ready for AI evaluation against target rubric)",
    }


@app.post("/candidates/{candidate_id}/fairness-audit")
def run_fairness_audit(
    candidate_id: int,
    persona: Literal["persona_a", "persona_b", "persona_c"] = Query(default="persona_a"),
    shift_grad_years: bool = Query(
        default=True, description="Also shift graduation/education year windows."
    ),
    force: bool = Query(default=False, description="Set true to re-run instead of returning cached audit."),
    db: Session = Depends(get_db),
):
    cand = db.scalar(
        select(Candidate)
        .where(Candidate.id == candidate_id)
        .options(
            selectinload(Candidate.job).selectinload(Job.criteria),
            selectinload(Candidate.evaluations),
            selectinload(Candidate.fairness_audits),
        )
    )
    if not cand:
        raise HTTPException(status_code=404, detail="Candidate not found")
    if not cand.evaluations:
        raise HTTPException(
            status_code=400,
            detail="Run AI evaluation on this candidate before running a fairness audit.",
        )

    if not force:
        for audit in cand.fairness_audits:
            if audit.persona_key != persona:
                continue
            saved_rep = _parse_json_safe(audit.report_json) or {}
            if saved_rep.get("shift_grad_years", True) == shift_grad_years:
                return {
                    "cached": True,
                    "label": cand.label,
                    **_serialize_fairness_audit(audit, include_full_report=True),
                }

    baseline_snaps = [
        SimpleNamespace(
            id=ev.id,
            criterion_id=ev.criterion_id,
            ai_verdict=ev.ai_verdict,
            human_override_verdict=None,
            quoted_evidence=ev.quoted_evidence,
            ai_note=ev.ai_note,
            human_note=None,
            quote_verified=ev.quote_verified,
            match_type=ev.match_type,
            match_confidence=ev.match_confidence,
        )
        for ev in cand.evaluations
    ]
    baseline_scored = compute_candidate_score(cand.job.criteria, baseline_snaps)

    swap_info = apply_counterfactual_swaps(
        cand.resume_text,
        persona_key=persona,
        shift_grad_years=shift_grad_years,
    )

    if swap_info["proxies_changed_count"] == 0:
        report = compute_fairness_drift(baseline_scored, baseline_scored, swap_info, "skipped")
        now = datetime.now(timezone.utc)
        audit = FairnessAudit(
            candidate_id=cand.id,
            persona_key=persona,
            model_used="skipped",
            baseline_score_pct=report["baseline_score_pct"],
            counterfactual_score_pct=report["counterfactual_score_pct"],
            score_delta_pct=0.0,
            knockout_flipped=False,
            verdict_flips_count=0,
            fairness_status=report["fairness_status"],
            report_json=json.dumps(report),
            created_at=now,
        )
        db.add(audit)
        db.commit()
        db.refresh(audit)
        return {
            "cached": False,
            "label": cand.label,
            **_serialize_fairness_audit(audit, include_full_report=True),
        }

    try:
        cf_ai = evaluate_resume_with_gemini(cand.job.criteria, swap_info["counterfactual_text"])
    except Exception as exc:
        raise _handle_ai_error(exc)

    cf_snaps = []
    for row in cf_ai["evaluations"]:
        chk = verify_quote(row["quoted_evidence"], swap_info["counterfactual_text"])
        cf_snaps.append(
            SimpleNamespace(
                id=0,
                criterion_id=row["criterion_id"],
                ai_verdict=row["verdict"],
                human_override_verdict=None,
                quoted_evidence=row["quoted_evidence"],
                ai_note=row["note"],
                human_note=None,
                quote_verified=chk["verified"],
                match_type=chk["match_type"],
                match_confidence=chk["confidence"],
            )
        )
    cf_scored = compute_candidate_score(cand.job.criteria, cf_snaps)

    report = compute_fairness_drift(baseline_scored, cf_scored, swap_info, cf_ai["model"])
    now = datetime.now(timezone.utc)
    audit = FairnessAudit(
        candidate_id=cand.id,
        persona_key=persona,
        model_used=cf_ai["model"],
        baseline_score_pct=report["baseline_score_pct"],
        counterfactual_score_pct=report["counterfactual_score_pct"],
        score_delta_pct=report["score_delta_pct"],
        knockout_flipped=report["knockout_flipped"],
        verdict_flips_count=report["verdict_flips_count"],
        fairness_status=report["fairness_status"],
        report_json=json.dumps(report),
        created_at=now,
    )
    db.add(audit)
    db.commit()
    db.refresh(audit)

    return {
        "cached": False,
        "label": cand.label,
        **_serialize_fairness_audit(audit, include_full_report=True),
    }


@app.get("/candidates/{candidate_id}/fairness-audit")
def list_candidate_fairness_audits(candidate_id: int, db: Session = Depends(get_db)):
    cand = db.scalar(
        select(Candidate)
        .where(Candidate.id == candidate_id)
        .options(selectinload(Candidate.fairness_audits))
    )
    if not cand:
        raise HTTPException(status_code=404, detail="Candidate not found")

    return {
        "candidate_id": cand.id,
        "label": cand.label,
        "audits": [
            _serialize_fairness_audit(a, include_full_report=True)
            for a in cand.fairness_audits
        ],
    }


@app.get("/jobs/{job_id}/fairness-summary")
def get_job_fairness_summary(job_id: int, db: Session = Depends(get_db)):
    job = db.scalar(
        select(Job)
        .where(Job.id == job_id)
        .options(selectinload(Job.candidates).selectinload(Candidate.fairness_audits))
    )
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    by_cand = {c.id: c.fairness_audits for c in job.candidates}
    summary = summarize_job_fairness(by_cand)
    return {
        "job_id": job.id,
        "title": job.title,
        "total_candidates": len(job.candidates),
        **summary,
    }


@app.get("/jobs/{job_id}/rankings")
def get_rankings(job_id: int, db: Session = Depends(get_db)):
    job = db.scalar(
        select(Job)
        .where(Job.id == job_id)
        .options(
            selectinload(Job.criteria),
            selectinload(Job.candidates).selectinload(Candidate.evaluations),
            selectinload(Job.candidates).selectinload(Candidate.integrity_report),
            selectinload(Job.candidates).selectinload(Candidate.github_proof),
            selectinload(Job.candidates).selectinload(Candidate.gap_questions),
            selectinload(Job.candidates).selectinload(Candidate.fairness_audits),
        )
    )
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    all_jobs = db.scalars(
        select(Job).options(selectinload(Job.criteria)).order_by(Job.id)
    ).all()

    ranked = []
    for cand in job.candidates:
        evaluated = len(cand.evaluations) > 0
        scored = compute_candidate_score(job.criteria, cand.evaluations, cand.gap_questions)
        stored_pdf = (
            _parse_json_safe(cand.integrity_report.pdf_anomalies_json)
            if cand.integrity_report
            else None
        )
        integrity = summarize_integrity(cand.resume_text, cand.evaluations, stored_pdf)
        gh_proof = _parse_json_safe(cand.github_proof.proof_json) if cand.github_proof else None
        rediscovery = find_rediscovery_matches(cand.resume_text, job.id, all_jobs, min_pct=45.0)
        latest_audit = (
            _serialize_fairness_audit(cand.fairness_audits[0], include_full_report=False)
            if cand.fairness_audits
            else None
        )
        ranked.append(
            {
                "candidate_id": cand.id,
                "label": cand.label,
                "evaluated": evaluated,
                "resume_text": cand.resume_text,
                "integrity": integrity,
                "github_username_detected": extract_github_username(cand.resume_text),
                "github_proof": gh_proof,
                "rediscovery_matches": rediscovery,
                "latest_fairness_audit": latest_audit,
                **scored,
            }
        )

    ranked.sort(
        key=lambda r: (not r["evaluated"], r["knockout_failed"], -r["score_pct"], r["label"])
    )
    for idx, row in enumerate(ranked, start=1):
        row["rank"] = idx

    return {"job_id": job.id, "title": job.title, "rankings": ranked}


@app.patch("/evaluations/{evaluation_id}/override")
def override_evaluation(
    evaluation_id: int,
    payload: OverrideRequest,
    db: Session = Depends(get_db),
):
    ev = db.get(Evaluation, evaluation_id)
    if not ev:
        raise HTTPException(status_code=404, detail="Evaluation not found")
    ev.human_override_verdict = payload.verdict
    ev.human_note = payload.human_note
    db.commit()
    db.refresh(ev)
    return {
        "evaluation_id": ev.id,
        "ai_verdict": ev.ai_verdict,
        "human_override_verdict": ev.human_override_verdict,
        "human_note": ev.human_note,
    }