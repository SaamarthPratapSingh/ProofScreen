# ProofScreen — Auditable AI Hiring Verification Engine

ProofScreen is a local-first, transparent alternative to opaque keyword/regex ATS filters. It separates **AI judgment** (Gemini structured outputs) from **deterministic verification** (plain Python quote checking, anti-gaming scans, GitHub artifact checks, skill-adjacency math, and counterfactual bias-drift audits).

Built to run comfortably on modest CPU-only hardware (FastAPI + SQLite + hosted Gemini/GitHub APIs, zero GPU required).

## Key Capabilities

1. **Quote-Verified Blind Rubric Scoring (`app/evaluator.py`, `app/verifier.py`, `app/scorer.py`)**
   - Weighted criteria + mandatory pass/fail knockout gates.
   - Verbatim quote verification collapses whitespace and checks every AI-cited claim against the redacted resume before awarding points. Unverified claims are automatically downgraded to `unclear` (`0.25×`).
   - Enforces strict evidence precedence: **Human override > Verified gap-interview reply > Original resume AI**.
   - Prefers project/work action bullets over bare `Skills:` lines so keyword-stuffed resumes don't tie hands-on builds.

2. **Integrity & Anti-Gaming Layer (`app/integrity.py`)**
   - Scans raw PDF content streams for tiny fonts (`<4.5 pt`) and near-white text spans (flagged strictly for human visual review, since colored banners can also contain white headings).
   - Regex prompt-injection scanner catches hidden instructions targeting LLM reviewers.
   - Flags reversed/future date ranges and computes a **Claim-Depth Ratio** (project-backed vs. skills-list-only claims).

3. **Claim-vs-Proof GitHub Cross-Check (`app/github_verifier.py`)**
   - Extracts GitHub handles separately from blinded AI prompts and queries the GitHub REST API (`2026-03-10`).
   - Inspects up to 4 most recently pushed non-fork repos and dependency manifests (`requirements.txt`, `pyproject.toml`, `package.json`, `Dockerfile`, `compose.yaml`, `pom.xml`, `build.gradle`), caching results in SQLite.
   - Never penalizes candidates without public repositories (`unconfirmed` instead of a score deduction).

4. **Skill-Adjacency & Cross-Job Rediscovery (`app/rediscovery.py`)**
   - Supports an `adjacent` verdict (`0.7×`) with bridge reasoning (e.g., Flask/Express → FastAPI, MySQL/Oracle → PostgreSQL). Knockouts stay fail-safe and surface `KO Adjacent Review` for human waiver.
   - Automatically matches candidates against other open roles in SQLite with one-click referral cloning.

5. **Targeted Gap-Closing Micro-Interview (`app/interview_agent.py`)**
   - Generates tailored, resume-specific verification questions (plus recruiter hints) only for `partial`, `adjacent`, `unclear`, `missing`, or unverified rows.
   - Re-evaluates candidate replies with verbatim quote checking against the answer itself and live prompt-injection scanning.

6. **Counterfactual Fairness Audit (`app/fairness_audit.py`)**
   - Clones a resume with swapped identifying proxies (name, URL slugs, header location, school/university names, pronouns, and graduation years), re-scores once against the saved baseline, and stores a **Bias Drift Report** (`pass`, `minor_drift`, `bias_flag`, or `inconclusive`) plus job-level aggregates.

## Architecture

```text
PDF / Text Resume
   ├─► pdf_parser.py       (PII email/phone redaction, SHA-256 dedupe, zero filename storage)
   ├─► integrity.py        (PDF white/tiny text, prompt injections, dates, claim depth)
   ├─► evaluator.py        (Gemini Interactions API structured rubric + model fallback chain)
   ├─► verifier.py         (Deterministic verbatim/normalized quote checking)
   ├─► github_verifier.py  (Out-of-band GitHub REST artifact check, cached in SQLite)
   ├─► rediscovery.py      (Deterministic skill-adjacency graph across open jobs)
   ├─► interview_agent.py  (Targeted gap questions & single-row reply re-evaluation)
   ├─► fairness_audit.py   (Counterfactual proxy swap & drift report)
   └─► scorer.py           (Single source of truth for points, knockouts & overrides)
   ## License & Usage

© 2026 Saamarth Pratap Singh. All rights reserved.

This repository is public for portfolio review and demonstration purposes only. Copying, redistributing, or deploying this codebase without explicit permission is prohibited.