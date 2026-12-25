import hashlib

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.models import Candidate, Criterion, Evaluation, Job
from app.verifier import verify_quote


def _hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def seed_demo_data(db: Session) -> None:
    # Skip if already seeded (safe across server reloads)
    if (db.scalar(select(func.count(Job.id))) or 0) > 0:
        return

    job = Job(
        title="Backend Python Engineer (Demo)",
        description=(
            "Looking for a backend engineer who builds Python REST APIs (FastAPI preferred), "
            "works with PostgreSQL and indexing, and has Docker experience."
        ),
    )
    db.add(job)
    db.flush()

    c_api = Criterion(job_id=job.id, name="Python REST APIs", is_knockout=True, weight=0.0, position=1)
    c_sql = Criterion(job_id=job.id, name="PostgreSQL & query tuning", is_knockout=False, weight=3.0, position=2)
    c_docker = Criterion(job_id=job.id, name="Docker containerization", is_knockout=False, weight=2.0, position=3)
    db.add_all([c_api, c_sql, c_docker])
    db.flush()

    samples = [
        (
            "Candidate A",
            "Built FastAPI microservices serving 4k req/s.\n"
            "Optimized PostgreSQL indexing and reduced p95 latency by 45%.\n"
            "Packaged services with Docker Compose for CI and local dev.",
            [
                (c_api, "met", "Built FastAPI microservices serving 4k req/s", "Direct FastAPI API work."),
                (c_sql, "met", "Optimized PostgreSQL indexing and reduced p95 latency by 45%", "Explicit DB tuning."),
                (c_docker, "met", "Packaged services with Docker Compose", "Direct Docker Compose use."),
            ],
        ),
        (
            "Candidate B",
            "Developed Flask APIs for internal reporting tools.\n"
            "Wrote PostgreSQL queries for monthly dashboards.\n"
            "Maintained Linux cron scripts on shared VM.",
            [
                (c_api, "met", "Developed Flask APIs for internal reporting tools", "Shows Python REST API work."),
                (c_sql, "partial", "Wrote PostgreSQL queries for monthly dashboards", "Uses Postgres, no tuning cited."),
                # Intentional fake quote so you can watch verifier.py catch it:
                (c_docker, "met", "Deployed 15 Docker containers on Kubernetes clusters", "AI hallucinated container work."),
            ],
        ),
        (
            "Candidate C",
            "Frontend developer focused on React, CSS Grid, and accessibility audits.\n"
            "Ran Docker Desktop briefly for local mock API testing.",
            [
                (c_api, "missing", "", "No Python backend API experience mentioned."),
                (c_sql, "missing", "", "No PostgreSQL evidence found."),
                (c_docker, "partial", "Ran Docker Desktop briefly for local mock API testing", "Light exposure only."),
            ],
        ),
    ]

    for label, text, rows in samples:
        cand = Candidate(
            job_id=job.id,
            label=label,
            resume_text=text,
            resume_hash=_hash_text(text),
        )
        db.add(cand)
        db.flush()
        for crit, verdict, quote, note in rows:
            check = verify_quote(quote, text)
            db.add(
                Evaluation(
                    candidate_id=cand.id,
                    criterion_id=crit.id,
                    ai_verdict=verdict,
                    quoted_evidence=quote,
                    ai_note=note,
                    quote_verified=check["verified"],
                    match_type=check["match_type"],
                    match_confidence=check["confidence"],
                )
            )

    db.commit()