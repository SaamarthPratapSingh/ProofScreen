import base64
from datetime import datetime, timezone
import json
import os
import re
from typing import Optional
import urllib.error
import urllib.parse
import urllib.request

from dotenv import load_dotenv

load_dotenv()

GITHUB_API_BASE = "https://api.github.com"
GITHUB_API_VERSION = "2026-03-10"
USER_AGENT = "ProofScreen-Verifier/1.0"
MAX_REPOS_TO_INSPECT = 4
MAX_MANIFESTS_PER_REPO = 2
MAX_FILE_BYTES = 64 * 1024
REQUEST_TIMEOUT_SEC = 10

RESERVED_PATHS = {
    "topics", "features", "pricing", "explore", "about", "settings", "orgs",
    "marketplace", "sponsors", "login", "join", "search", "apps",
    "notifications", "pulls", "issues", "collections", "events", "trending",
    "security", "enterprise", "team", "customer-stories", "readme", "contact",
    "site", "fluidicon.png",
}

GITHUB_URL_RE = re.compile(
    r"(?:https?://)?(?:www\.)?github\.com/([A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?)(?:[/?#\s|),;]|$)",
    re.I,
)
GITHUB_IO_RE = re.compile(
    r"(?:https?://)?([A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?)\.github\.io\b",
    re.I,
)

# Priority order when fetching manifest content (max 2 API calls per repo)
MANIFEST_PRIORITY = [
    "requirements.txt",
    "pyproject.toml",
    "package.json",
    "compose.yaml",
    "compose.yml",
    "docker-compose.yaml",
    "docker-compose.yml",
    "pom.xml",
    "build.gradle",
    "build.gradle.kts",
    "pipfile",
]

SKILL_RULES = [
    {
        "key": "python",
        "criterion_terms": ["python"],
        "languages": ["python"],
        "files": ["requirements.txt", "pyproject.toml", "pipfile"],
        "deps": [],
        "dirs": [],
        "text_terms": ["python"],
    },
    {
        "key": "fastapi",
        "criterion_terms": ["fastapi"],
        "languages": [],
        "files": [],
        "deps": ["fastapi"],
        "dirs": [],
        "text_terms": ["fastapi"],
    },
    {
        "key": "flask",
        "criterion_terms": ["flask"],
        "languages": [],
        "files": [],
        "deps": ["flask"],
        "dirs": [],
        "text_terms": ["flask"],
    },
    {
        "key": "django",
        "criterion_terms": ["django"],
        "languages": [],
        "files": [],
        "deps": ["django"],
        "dirs": [],
        "text_terms": ["django"],
    },
    {
        "key": "rest_apis",
        "criterion_terms": ["rest api", "rest apis", "restful", "backend api", "apis"],
        "languages": [],
        "files": [],
        "deps": [
            "fastapi", "flask", "django", "express", "spring-boot",
            "spring-web", "fastify", "nestjs", "uvicorn",
        ],
        "dirs": [],
        "text_terms": ["rest api", "restful", "fastapi", "flask", "django", "express", "api"],
    },
    {
        "key": "postgresql",
        "criterion_terms": ["postgresql", "postgres"],
        "languages": [],
        "files": [],
        "deps": ["psycopg", "psycopg2", "psycopg2-binary", "asyncpg", "pg", "postgres", "postgresql"],
        "dirs": [],
        "text_terms": ["postgres", "postgresql"],
    },
    {
        "key": "sql",
        "criterion_terms": ["sql", "relational", "database", "mysql", "sqlite", "oracle", "pl/sql"],
        "languages": ["plpgsql", "tsql", "sql"],
        "files": ["schema.sql", "init.sql"],
        "deps": [
            "sqlalchemy", "psycopg", "psycopg2", "psycopg2-binary", "asyncpg",
            "pg", "postgres", "postgresql", "mysql", "mysql2", "pymysql",
            "sqlite", "sqlite3", "better-sqlite3", "prisma", "sequelize", "typeorm",
        ],
        "dirs": [],
        "text_terms": ["postgres", "postgresql", "mysql", "sqlite", "oracle", "sql", "sqlalchemy"],
    },
    {
        "key": "docker",
        "criterion_terms": ["docker", "container", "containerization"],
        "languages": ["dockerfile"],
        "files": [
            "dockerfile", "docker-compose.yml", "docker-compose.yaml",
            "compose.yml", "compose.yaml", ".dockerignore",
        ],
        "deps": [],
        "dirs": [],
        "text_terms": ["docker", "container"],
    },
    {
        "key": "git_github",
        "criterion_terms": ["git", "github", "version control", "ci/cd", "workflow"],
        "languages": [],
        "files": [],
        "deps": [],
        "dirs": [".github"],
        "text_terms": ["github actions", "ci/cd", "pull request", "workflow"],
    },
    {
        "key": "javascript_ts",
        "criterion_terms": ["javascript", "typescript", "node.js", "nodejs", "react", "vite", "express"],
        "languages": ["javascript", "typescript"],
        "files": ["package.json", "tsconfig.json"],
        "deps": ["react", "vite", "express", "typescript", "next", "tailwindcss"],
        "dirs": [],
        "text_terms": ["react", "vite", "node.js", "express", "typescript", "javascript"],
    },
    {
        "key": "java_spring",
        "criterion_terms": ["java", "spring"],
        "languages": ["java"],
        "files": ["pom.xml", "build.gradle", "build.gradle.kts"],
        "deps": ["spring-boot", "spring-web", "spring-data"],
        "dirs": [],
        "text_terms": ["java", "spring boot", "spring"],
    },
    {
        "key": "cpp_iot",
        "criterion_terms": ["c++", "embedded", "arduino", "iot", "nrf52", "rfid"],
        "languages": ["c++", "c"],
        "files": ["cmakelists.txt"],
        "deps": [],
        "dirs": [],
        "text_terms": ["arduino", "esp32", "nrf52", "rfid", "iot", "embedded"],
    },
    {
        "key": "ml_ds",
        "criterion_terms": ["machine learning", "ml", "data science", "scikit", "pandas", "numpy", "ai"],
        "languages": ["jupyter notebook"],
        "files": [],
        "deps": [
            "scikit-learn", "sklearn", "pandas", "numpy", "tensorflow",
            "torch", "pytorch", "xgboost", "transformers",
        ],
        "dirs": [],
        "text_terms": ["machine learning", "scikit-learn", "pandas", "numpy", "prediction", "classifier"],
    },
    {
        "key": "testing",
        "criterion_terms": ["testing", "pytest", "unit test", "automated test", "jest"],
        "languages": [],
        "files": ["pytest.ini", "jest.config.js", "jest.config.ts", "vitest.config.ts"],
        "deps": ["pytest", "jest", "vitest", "mocha", "cypress", "playwright"],
        "dirs": ["tests", "test", "__tests__"],
        "text_terms": ["pytest", "unit test", "test suite", "jest"],
    },
]


def _term_matches(term: str, text: str) -> bool:
    return re.search(rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])", text) is not None


def extract_github_username(resume_text: str) -> Optional[str]:
    text = resume_text or ""
    for m in GITHUB_URL_RE.finditer(text):
        handle = m.group(1).strip()
        if handle.lower() not in RESERVED_PATHS:
            return handle
    for m in GITHUB_IO_RE.finditer(text):
        handle = m.group(1).strip()
        if handle.lower() not in RESERVED_PATHS:
            return handle
    return None


def _format_reset_time(reset_header: Optional[str]) -> str:
    if not reset_header:
        return "soon"
    try:
        ts = int(reset_header)
        dt = datetime.fromtimestamp(ts, tz=timezone.utc)
        return dt.strftime("%Y-%m-%d %H:%M UTC")
    except (TypeError, ValueError):
        return "soon"


def _github_get_json(url: str, token: Optional[str]) -> tuple[Optional[object], dict, Optional[int], Optional[str]]:
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": USER_AGENT,
        "X-GitHub-Api-Version": GITHUB_API_VERSION,
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"

    req = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT_SEC) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            resp_headers = {k.lower(): v for k, v in resp.headers.items()}
            return json.loads(raw), resp_headers, resp.status, None
    except urllib.error.HTTPError as exc:
        resp_headers = {k.lower(): v for k, v in exc.headers.items()} if exc.headers else {}
        body = ""
        try:
            body = exc.read().decode("utf-8", errors="replace")[:300]
        except Exception:
            pass
        return None, resp_headers, exc.code, body
    except Exception as exc:
        return None, {}, None, str(exc)


def _parse_deps_from_manifest(filename: str, content: str) -> set[str]:
    lower_name = filename.lower()
    found: set[str] = set()
    if lower_name == "package.json":
        try:
            data = json.loads(content)
            for section in ("dependencies", "devDependencies", "peerDependencies"):
                deps = data.get(section)
                if isinstance(deps, dict):
                    for k in deps.keys():
                        found.add(k.lower().strip())
        except json.JSONDecodeError:
            pass
    elif lower_name == "requirements.txt":
        for line in content.splitlines():
            line = line.split("#", 1)[0].strip()
            if not line or line.startswith("-"):
                continue
            pkg = re.split(r"[=<>!~;\[\s]", line, maxsplit=1)[0].strip().lower()
            if pkg:
                found.add(pkg)
    elif lower_name in ("pyproject.toml", "pipfile"):
        for m in re.finditer(r'["\']?([A-Za-z0-9][A-Za-z0-9_.-]{1,40})["\']?(?:\s*[\[=<>~])', content):
            found.add(m.group(1).lower())
    elif lower_name in ("pom.xml", "build.gradle", "build.gradle.kts"):
        cl = content.lower()
        for token in ("spring-boot", "spring-web", "spring-data", "postgresql", "mysql", "sqlite", "junit"):
            if token in cl:
                found.add(token)
    elif lower_name in ("docker-compose.yml", "docker-compose.yaml", "compose.yml", "compose.yaml"):
        cl = content.lower()
        for token in ("postgres", "postgresql", "mysql", "redis", "mongo"):
            if token in cl:
                found.add(token)
    return found


def _match_criteria_to_artifacts(criteria: list, repos_summary: list[dict], repo_count: int) -> list[dict]:
    results = []
    for c in criteria:
        c_name = c["name"] if isinstance(c, dict) else c.name
        c_id = c["id"] if isinstance(c, dict) else c.id
        c_lower = c_name.lower()

        matched_rules = [
            r for r in SKILL_RULES
            if any(_term_matches(term, c_lower) for term in r["criterion_terms"])
        ]

        strong_hits = []
        weak_hits = []
        seen = set()

        def _add(target: list, repo_name: str, ev_type: str, detail: str) -> None:
            key = (repo_name, ev_type, detail)
            if key not in seen:
                seen.add(key)
                target.append({"repo": repo_name, "type": ev_type, "detail": detail})

        for rule in matched_rules:
            for r in repos_summary:
                rname = r["name"]
                lang = (r.get("language") or "").lower()
                files = {f.lower() for f in r.get("files", [])}
                dirs = {d.lower() for d in r.get("dirs", [])}
                deps = {d.lower() for d in r.get("dependencies", [])}
                blob = f"{rname} {r.get('description', '')} {' '.join(r.get('topics', []))}".lower()

                if lang and lang in rule["languages"]:
                    _add(strong_hits, rname, "language", f"Primary language: {r['language']}")
                for f in rule["files"]:
                    if f in files:
                        _add(strong_hits, rname, "config_file", f"Found {f}")
                for d in rule["dirs"]:
                    if d in dirs:
                        _add(strong_hits, rname, "directory", f"Found {d}/")
                for dep in rule["deps"]:
                    if dep in deps:
                        _add(strong_hits, rname, "dependency", f"Manifest includes {dep}")
                for term in rule["text_terms"]:
                    if _term_matches(term, blob):
                        _add(weak_hits, rname, "repo_metadata", f"Repo metadata mentions '{term}'")

            if rule["key"] == "git_github" and repo_count >= 2:
                _add(
                    weak_hits,
                    "account",
                    "repo_activity",
                    f"{repo_count} non-fork public repositories found (verify PR/branch history manually)",
                )

        if strong_hits:
            status = "verified_in_code"
            evidence = (strong_hits + weak_hits)[:5]
        elif weak_hits:
            status = "partial_signal"
            evidence = weak_hits[:4]
        else:
            status = "unconfirmed"
            evidence = []

        results.append(
            {
                "criterion_id": c_id,
                "criterion": c_name,
                "status": status,
                "evidence": evidence,
            }
        )
    return results


def verify_github_profile(criteria: list, username: Optional[str]) -> dict:
    if not username or not username.strip():
        return {
            "status": "no_github_link",
            "username": None,
            "repos_total_non_fork": 0,
            "repos_inspected": [],
            "criterion_proofs": [
                {
                    "criterion_id": c.id,
                    "criterion": c.name,
                    "status": "unconfirmed",
                    "evidence": [],
                }
                for c in criteria
            ],
            "note": "No public GitHub link detected. No score penalty applied — candidates may keep work in private repositories.",
        }

    handle = username.strip().lstrip("@")
    token = os.getenv("GITHUB_TOKEN", "").strip() or None
    api_calls = 0

    repos_url = f"{GITHUB_API_BASE}/users/{urllib.parse.quote(handle)}/repos?sort=pushed&per_page=15&type=owner"
    repos_data, headers, status_code, err = _github_get_json(repos_url, token)
    api_calls += 1

    if status_code == 404:
        return {
            "status": "user_not_found",
            "username": handle,
            "repos_total_non_fork": 0,
            "repos_inspected": [],
            "criterion_proofs": [],
            "api_calls_used": api_calls,
            "note": f"GitHub user '{handle}' was not found.",
        }

    if status_code in (403, 429) and headers.get("x-ratelimit-remaining") == "0":
        reset_at = _format_reset_time(headers.get("x-ratelimit-reset"))
        return {
            "status": "rate_limited",
            "username": handle,
            "repos_total_non_fork": 0,
            "repos_inspected": [],
            "criterion_proofs": [],
            "api_calls_used": api_calls,
            "note": f"GitHub API rate limit reached (resets {reset_at}). Add an optional GITHUB_TOKEN in .env for 5,000 req/hr.",
        }

    if status_code != 200 or not isinstance(repos_data, list):
        return {
            "status": "api_error",
            "username": handle,
            "repos_total_non_fork": 0,
            "repos_inspected": [],
            "criterion_proofs": [],
            "api_calls_used": api_calls,
            "note": f"GitHub API request failed (HTTP {status_code}): {err or 'unexpected response'}",
        }

    non_fork_repos = [r for r in repos_data if isinstance(r, dict) and not r.get("fork")]
    to_inspect = non_fork_repos[:MAX_REPOS_TO_INSPECT]

    repos_summary = []
    remaining_hint = headers.get("x-ratelimit-remaining")

    for repo in to_inspect:
        rname = repo.get("name", "")
        default_branch = repo.get("default_branch") or "main"
        owner = (repo.get("owner") or {}).get("login") or handle

        files: list[str] = []
        dirs: list[str] = []
        deps_found: set[str] = set()

        contents_url = (
            f"{GITHUB_API_BASE}/repos/{urllib.parse.quote(owner)}/"
            f"{urllib.parse.quote(rname)}/contents?ref={urllib.parse.quote(default_branch)}"
        )
        c_data, c_headers, c_code, _ = _github_get_json(contents_url, token)
        api_calls += 1
        remaining_hint = c_headers.get("x-ratelimit-remaining", remaining_hint)

        if c_code in (403, 429) and c_headers.get("x-ratelimit-remaining") == "0":
            # Stop fetching further repos cleanly and match with what we already have
            repos_summary.append(
                {
                    "name": rname,
                    "url": repo.get("html_url", ""),
                    "language": repo.get("language"),
                    "description": repo.get("description") or "",
                    "topics": repo.get("topics") or [],
                    "pushed_at": repo.get("pushed_at"),
                    "stars": repo.get("stargazers_count", 0),
                    "files": files,
                    "dirs": dirs,
                    "dependencies": sorted(deps_found),
                }
            )
            break

        if c_code == 200 and isinstance(c_data, list):
            for entry in c_data:
                if not isinstance(entry, dict):
                    continue
                etype = entry.get("type")
                ename = entry.get("name") or ""
                # Ignore "submodule" entries (API version 2026-03-10)
                if etype == "file":
                    files.append(ename)
                elif etype == "dir":
                    dirs.append(ename)

            # Inspect up to MAX_MANIFESTS_PER_REPO prioritized manifests
            lower_to_actual = {f.lower(): f for f in files}
            manifest_targets = [
                lower_to_actual[m] for m in MANIFEST_PRIORITY if m in lower_to_actual
            ][:MAX_MANIFESTS_PER_REPO]

            for mf in manifest_targets:
                mf_url = (
                    f"{GITHUB_API_BASE}/repos/{urllib.parse.quote(owner)}/"
                    f"{urllib.parse.quote(rname)}/contents/{urllib.parse.quote(mf)}"
                    f"?ref={urllib.parse.quote(default_branch)}"
                )
                mf_data, mf_headers, mf_code, _ = _github_get_json(mf_url, token)
                api_calls += 1
                remaining_hint = mf_headers.get("x-ratelimit-remaining", remaining_hint)
                if mf_code == 200 and isinstance(mf_data, dict):
                    size = mf_data.get("size") or 0
                    enc = mf_data.get("encoding")
                    raw_b64 = mf_data.get("content") or ""
                    if enc == "base64" and size <= MAX_FILE_BYTES and raw_b64:
                        try:
                            decoded = base64.b64decode(raw_b64).decode("utf-8", errors="replace")
                            deps_found.update(_parse_deps_from_manifest(mf, decoded))
                        except Exception:
                            pass

        repos_summary.append(
            {
                "name": rname,
                "url": repo.get("html_url", ""),
                "language": repo.get("language"),
                "description": repo.get("description") or "",
                "topics": repo.get("topics") or [],
                "pushed_at": repo.get("pushed_at"),
                "stars": repo.get("stargazers_count", 0),
                "files": files,
                "dirs": dirs,
                "dependencies": sorted(deps_found),
            }
        )

    criterion_proofs = _match_criteria_to_artifacts(criteria, repos_summary, len(non_fork_repos))
    verified_count = sum(1 for p in criterion_proofs if p["status"] == "verified_in_code")

    return {
        "status": "checked",
        "username": handle,
        "profile_url": f"https://github.com/{handle}",
        "repos_total_non_fork": len(non_fork_repos),
        "repos_inspected": repos_summary,
        "verified_criteria_count": verified_count,
        "criterion_proofs": criterion_proofs,
        "api_calls_used": api_calls,
        "rate_limit_remaining": remaining_hint,
        "note": "Public repository signals supplement — never penalize — blinded rubric scores.",
    }