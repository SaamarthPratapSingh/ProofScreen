from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db import Base


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Job(Base):
    __tablename__ = "jobs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    title: Mapped[str] = mapped_column(String(200))
    description: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    criteria: Mapped[list["Criterion"]] = relationship(
        back_populates="job", cascade="all, delete-orphan", order_by="Criterion.position"
    )
    candidates: Mapped[list["Candidate"]] = relationship(
        back_populates="job", cascade="all, delete-orphan"
    )


class Criterion(Base):
    __tablename__ = "criteria"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    job_id: Mapped[int] = mapped_column(ForeignKey("jobs.id", ondelete="CASCADE"), index=True)
    name: Mapped[str] = mapped_column(String(200))
    is_knockout: Mapped[bool] = mapped_column(Boolean, default=False)
    weight: Mapped[float] = mapped_column(Float, default=1.0)
    position: Mapped[int] = mapped_column(Integer, default=0)

    job: Mapped["Job"] = relationship(back_populates="criteria")


class Candidate(Base):
    __tablename__ = "candidates"
    __table_args__ = (UniqueConstraint("job_id", "resume_hash", name="uq_job_resume_hash"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    job_id: Mapped[int] = mapped_column(ForeignKey("jobs.id", ondelete="CASCADE"), index=True)
    label: Mapped[str] = mapped_column(String(120))
    resume_text: Mapped[str] = mapped_column(Text)
    resume_hash: Mapped[str] = mapped_column(String(64), index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    job: Mapped["Job"] = relationship(back_populates="candidates")
    evaluations: Mapped[list["Evaluation"]] = relationship(
        back_populates="candidate", cascade="all, delete-orphan"
    )
    integrity_report: Mapped[Optional["IntegrityReport"]] = relationship(
        back_populates="candidate", uselist=False, cascade="all, delete-orphan"
    )
    github_proof: Mapped[Optional["GitHubProof"]] = relationship(
        back_populates="candidate", uselist=False, cascade="all, delete-orphan"
    )
    gap_questions: Mapped[list["GapQuestion"]] = relationship(
        back_populates="candidate", cascade="all, delete-orphan"
    )
    fairness_audits: Mapped[list["FairnessAudit"]] = relationship(
        back_populates="candidate",
        cascade="all, delete-orphan",
        order_by="FairnessAudit.created_at.desc()",
    )


class Evaluation(Base):
    __tablename__ = "evaluations"
    __table_args__ = (
        UniqueConstraint("candidate_id", "criterion_id", name="uq_candidate_criterion"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    candidate_id: Mapped[int] = mapped_column(
        ForeignKey("candidates.id", ondelete="CASCADE"), index=True
    )
    criterion_id: Mapped[int] = mapped_column(
        ForeignKey("criteria.id", ondelete="CASCADE"), index=True
    )
    ai_verdict: Mapped[str] = mapped_column(String(20))
    quoted_evidence: Mapped[str] = mapped_column(Text, default="")
    ai_note: Mapped[str] = mapped_column(Text, default="")
    quote_verified: Mapped[bool] = mapped_column(Boolean, default=False)
    match_type: Mapped[str] = mapped_column(String(20), default="none")
    match_confidence: Mapped[float] = mapped_column(Float, default=0.0)
    human_override_verdict: Mapped[Optional[str]] = mapped_column(String(20), nullable=True)
    human_note: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    candidate: Mapped["Candidate"] = relationship(back_populates="evaluations")
    criterion: Mapped["Criterion"] = relationship()


class IntegrityReport(Base):
    __tablename__ = "integrity_reports"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    candidate_id: Mapped[int] = mapped_column(
        ForeignKey("candidates.id", ondelete="CASCADE"), unique=True, index=True
    )
    pdf_anomalies_json: Mapped[str] = mapped_column(Text, default="{}")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    candidate: Mapped["Candidate"] = relationship(back_populates="integrity_report")


class GitHubProof(Base):
    __tablename__ = "github_proofs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    candidate_id: Mapped[int] = mapped_column(
        ForeignKey("candidates.id", ondelete="CASCADE"), unique=True, index=True
    )
    github_username: Mapped[Optional[str]] = mapped_column(String(120), nullable=True)
    status: Mapped[str] = mapped_column(String(40), default="pending")
    proof_json: Mapped[str] = mapped_column(Text, default="{}")
    checked_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    candidate: Mapped["Candidate"] = relationship(back_populates="github_proof")


class GapQuestion(Base):
    __tablename__ = "gap_questions"
    __table_args__ = (
        UniqueConstraint("candidate_id", "criterion_id", name="uq_gap_candidate_criterion"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    candidate_id: Mapped[int] = mapped_column(
        ForeignKey("candidates.id", ondelete="CASCADE"), index=True
    )
    criterion_id: Mapped[int] = mapped_column(
        ForeignKey("criteria.id", ondelete="CASCADE"), index=True
    )
    question: Mapped[str] = mapped_column(Text)
    what_good_looks_like: Mapped[str] = mapped_column(Text, default="")
    model_used: Mapped[Optional[str]] = mapped_column(String(80), nullable=True)
    answer_text: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    answer_verdict: Mapped[Optional[str]] = mapped_column(String(20), nullable=True)
    answer_quote: Mapped[str] = mapped_column(Text, default="")
    answer_quote_verified: Mapped[bool] = mapped_column(Boolean, default=False)
    answer_match_type: Mapped[str] = mapped_column(String(20), default="none")
    answer_note: Mapped[str] = mapped_column(Text, default="")
    answer_injection_hits_json: Mapped[str] = mapped_column(Text, default="[]")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    answered_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)

    candidate: Mapped["Candidate"] = relationship(back_populates="gap_questions")
    criterion: Mapped["Criterion"] = relationship()


class FairnessAudit(Base):
    __tablename__ = "fairness_audits"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    candidate_id: Mapped[int] = mapped_column(
        ForeignKey("candidates.id", ondelete="CASCADE"), index=True
    )
    persona_key: Mapped[str] = mapped_column(String(40), index=True)
    model_used: Mapped[str] = mapped_column(String(80), default="none")
    baseline_score_pct: Mapped[float] = mapped_column(Float, default=0.0)
    counterfactual_score_pct: Mapped[float] = mapped_column(Float, default=0.0)
    score_delta_pct: Mapped[float] = mapped_column(Float, default=0.0)
    knockout_flipped: Mapped[bool] = mapped_column(Boolean, default=False)
    verdict_flips_count: Mapped[int] = mapped_column(Integer, default=0)
    fairness_status: Mapped[str] = mapped_column(String(30), default="inconclusive")
    report_json: Mapped[str] = mapped_column(Text, default="{}")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    candidate: Mapped["Candidate"] = relationship(back_populates="fairness_audits")