import re
from typing import Optional

SKILL_ADJACENCY_GRAPH = {
    "python": {"aliases": ["python"], "adjacent": ["java", "javascript", "typescript", "c++", "go"]},
    "java": {"aliases": ["java"], "adjacent": ["c#", "kotlin", "python", "c++"]},
    "javascript": {"aliases": ["javascript", "js", "es6"], "adjacent": ["typescript", "python"]},
    "typescript": {"aliases": ["typescript", "ts"], "adjacent": ["javascript"]},
    "c++": {"aliases": ["c++", "cpp"], "adjacent": ["c", "embedded c", "java", "rust"]},
    "embedded_c": {"aliases": ["embedded c"], "adjacent": ["c++", "arduino", "nrf52"]},
    "fastapi": {"aliases": ["fastapi"], "adjacent": ["flask", "django", "express", "spring boot", "spring", "rest api", "rest apis", "restful"]},
    "flask": {"aliases": ["flask"], "adjacent": ["fastapi", "django", "express", "rest api", "rest apis", "restful"]},
    "django": {"aliases": ["django"], "adjacent": ["fastapi", "flask", "express", "spring boot", "rest api", "rest apis", "restful"]},
    "express": {"aliases": ["express", "express.js"], "adjacent": ["fastapi", "flask", "django", "node.js", "nestjs", "rest api", "rest apis"]},
    "node.js": {"aliases": ["node.js", "nodejs"], "adjacent": ["express", "python", "fastapi", "spring"]},
    "spring": {"aliases": ["spring", "spring boot"], "adjacent": ["fastapi", "django", "express", "rest api", "rest apis"]},
    "rest api": {"aliases": ["rest api", "rest apis", "restful", "restful api", "restful apis", "backend api", "backend apis"], "adjacent": ["fastapi", "flask", "django", "express", "spring", "graphql"]},
    "postgresql": {"aliases": ["postgresql", "postgres"], "adjacent": ["mysql", "oracle", "oracle sql", "sqlite", "sql", "pl/sql"]},
    "mysql": {"aliases": ["mysql"], "adjacent": ["postgresql", "oracle", "sqlite", "sql"]},
    "sqlite": {"aliases": ["sqlite"], "adjacent": ["postgresql", "mysql", "sql"]},
    "oracle": {"aliases": ["oracle", "oracle sql", "pl/sql"], "adjacent": ["postgresql", "mysql", "sql"]},
    "sql": {"aliases": ["sql", "relational database", "relational databases", "clustered indexing", "database", "databases"], "adjacent": ["postgresql", "mysql", "sqlite", "oracle"]},
    "docker": {"aliases": ["docker", "docker compose", "containerization", "containerized", "container", "containers"], "adjacent": ["kubernetes", "podman", "linux", "ci/cd"]},
    "kubernetes": {"aliases": ["kubernetes", "k8s"], "adjacent": ["docker", "containerization", "containerized"]},
    "git": {"aliases": ["git", "github", "version control", "pull request", "pull requests", "gitlab", "bitbucket"], "adjacent": ["ci/cd", "github actions"]},
    "react": {"aliases": ["react", "react.js", "reactjs"], "adjacent": ["angular", "vue", "next.js", "vite", "typescript", "javascript"]},
    "angular": {"aliases": ["angular"], "adjacent": ["react", "vue", "typescript"]},
    "tailwind": {"aliases": ["tailwind", "tailwind css"], "adjacent": ["css", "css3", "bootstrap", "shadcn"]},
    "html_css": {"aliases": ["html", "html5", "css", "css3"], "adjacent": ["tailwind", "react", "vite"]},
    "ml": {"aliases": ["machine learning", "ml", "scikit-learn", "sklearn"], "adjacent": ["pandas", "numpy", "data science", "pytorch", "tensorflow", "ai/ml"]},
    "data_science": {"aliases": ["data science", "pandas", "numpy"], "adjacent": ["machine learning", "scikit-learn", "sql", "python"]},
    "llm": {"aliases": ["llm", "prompt engineering", "genai", "generative ai"], "adjacent": ["machine learning", "python", "ai/ml", "fastapi"]},
    "testing": {"aliases": ["pytest", "unit test", "unit tests", "automated test", "automated tests", "postman", "jest"], "adjacent": ["ci/cd", "rest api", "rest apis"]},
    "iot": {"aliases": ["iot", "arduino", "nrf52", "rfid", "microcontroller", "microcontrollers", "sensor", "sensors"], "adjacent": ["embedded c", "c++", "python"]},
    "dsa": {"aliases": ["data structures", "algorithms", "dsa", "oop", "design patterns"], "adjacent": ["java", "c++", "python"]},
}

STOPWORDS = {
    "and", "or", "the", "with", "for", "from", "using", "based", "experience",
    "knowledge", "skills", "skill", "fundamentals", "workflow", "systems",
    "system", "development", "engineering", "core", "strong", "basic", "good",
    "must", "have", "required", "plus", "proficiency", "hands", "on", "in", "of",
}


def _term_in_text(term: str, text_lower: str) -> bool:
    return re.search(rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])", text_lower) is not None


def _extract_concepts(text: str) -> list[str]:
    lower = (text or "").lower()
    return [
        concept
        for concept, spec in SKILL_ADJACENCY_GRAPH.items()
        if any(_term_in_text(alias, lower) for alias in spec["aliases"])
    ]


def _resolve_alias_hit(concept: str, text_lower: str) -> Optional[str]:
    spec = SKILL_ADJACENCY_GRAPH.get(concept)
    if not spec:
        return None
    for alias in spec["aliases"]:
        if _term_in_text(alias, text_lower):
            return alias
    return None


def _evaluate_criterion_match(criterion_name: str, resume_lower: str) -> dict:
    crit_lower = criterion_name.lower()
    concepts = _extract_concepts(crit_lower)
    is_alternative_group = "/" in crit_lower or " or " in crit_lower

    if concepts:
        exact_notes = []
        adj_notes = []
        for concept in concepts:
            hit = _resolve_alias_hit(concept, resume_lower)
            if hit:
                exact_notes.append(hit)
                continue
            adj_hit = None
            for adj_term in SKILL_ADJACENCY_GRAPH[concept]["adjacent"]:
                if _term_in_text(adj_term, resume_lower):
                    adj_hit = adj_term
                    break
            if adj_hit:
                adj_notes.append(f"'{adj_hit}' → '{concept}'")

        if exact_notes and (is_alternative_group or len(exact_notes) == len(concepts)):
            uniq = list(dict.fromkeys(exact_notes))
            return {
                "match_type": "exact",
                "score": 1.0,
                "bridge": f"Direct match: {', '.join(uniq)}.",
            }
        if exact_notes and adj_notes:
            return {
                "match_type": "adjacent",
                "score": 0.8,
                "bridge": (
                    f"Direct ({', '.join(dict.fromkeys(exact_notes))}) "
                    f"+ transferable ({', '.join(adj_notes)})."
                ),
            }
        if exact_notes:
            ratio = round(len(exact_notes) / len(concepts), 2)
            return {
                "match_type": "adjacent",
                "score": max(0.5, ratio),
                "bridge": (
                    f"Partial match ({', '.join(dict.fromkeys(exact_notes))}); "
                    "remaining requested skill(s) not detected."
                ),
            }
        if adj_notes:
            return {
                "match_type": "adjacent",
                "score": 0.7,
                "bridge": f"Transferable skill(s): {', '.join(adj_notes[:3])}.",
            }
        return {
            "match_type": "missing",
            "score": 0.0,
            "bridge": "No direct or adjacent skill signal detected.",
        }

    # Lexical fallback for domain-specific criteria outside the skill graph
    tokens = [
        t for t in re.findall(r"[a-z0-9+#.]{3,}", crit_lower)
        if t not in STOPWORDS
    ]
    if not tokens:
        return {
            "match_type": "missing",
            "score": 0.0,
            "bridge": "Criterion too generic for auto-match.",
        }
    hits = [t for t in tokens if _term_in_text(t, resume_lower)]
    ratio = len(hits) / len(tokens)
    if ratio >= 0.75:
        return {"match_type": "exact", "score": 1.0, "bridge": f"Matched terms: {', '.join(hits)}."}
    if ratio >= 0.35:
        return {
            "match_type": "adjacent",
            "score": 0.5,
            "bridge": f"Partial term overlap: {', '.join(hits)}.",
        }
    return {"match_type": "missing", "score": 0.0, "bridge": "No matching terms detected."}


def find_rediscovery_matches(
    resume_text: str,
    current_job_id: int,
    all_jobs: list,
    min_pct: float = 40.0,
) -> list[dict]:
    resume_lower = (resume_text or "").lower()
    matches = []

    for job in all_jobs:
        if job.id == current_job_id or not job.criteria:
            continue

        total_w = 0.0
        earned_w = 0.0
        knockout_passed = True
        knockout_adjacent = False
        exact_hits = []
        adjacent_bridges = []
        missing = []

        for c in job.criteria:
            res = _evaluate_criterion_match(c.name, resume_lower)
            if c.is_knockout:
                if res["match_type"] == "exact":
                    exact_hits.append(c.name)
                elif res["match_type"] == "adjacent":
                    knockout_passed = False
                    knockout_adjacent = True
                    adjacent_bridges.append({"criterion": c.name, "bridge": res["bridge"]})
                else:
                    knockout_passed = False
                    missing.append(c.name)
            else:
                w = float(c.weight)
                total_w += w
                earned_w += round(w * res["score"], 2)
                if res["match_type"] == "exact":
                    exact_hits.append(c.name)
                elif res["match_type"] == "adjacent":
                    adjacent_bridges.append({"criterion": c.name, "bridge": res["bridge"]})
                else:
                    missing.append(c.name)

        if total_w > 0:
            pct = round((earned_w / total_w) * 100, 1)
        else:
            all_n = len(job.criteria)
            pct = (
                round(((len(exact_hits) + 0.7 * len(adjacent_bridges)) / all_n) * 100, 1)
                if all_n
                else 0.0
            )

        if pct < min_pct:
            continue

        if knockout_passed and pct >= 70:
            rec = "strong_rediscovery"
        elif pct >= 55 or (knockout_adjacent and pct >= 50):
            rec = "potential_fit"
        else:
            rec = "partial_fit"

        matches.append(
            {
                "job_id": job.id,
                "job_title": job.title,
                "estimated_match_pct": pct,
                "knockout_passed": knockout_passed,
                "knockout_adjacent_review": knockout_adjacent,
                "recommendation": rec,
                "exact_matches": exact_hits,
                "adjacent_bridges": adjacent_bridges,
                "missing_criteria": missing,
                "note": "Skill-graph pre-screen estimate — refer candidate to this role for full AI quote verification.",
            }
        )

    matches.sort(key=lambda m: (not m["knockout_passed"], -m["estimated_match_pct"], m["job_title"]))
    return matches