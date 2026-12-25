from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse

ROBOTS_TXT = """User-agent: Googlebot
Allow: /

User-agent: Bingbot
Allow: /

User-agent: DuckDuckBot
Allow: /

User-agent: OAI-SearchBot
Allow: /

User-agent: PerplexityBot
Allow: /

User-agent: GPTBot
Disallow: /

User-agent: Google-Extended
Disallow: /

User-agent: ClaudeBot
Disallow: /

User-agent: CCBot
Disallow: /

User-agent: Bytespider
Disallow: /

User-agent: Meta-ExternalAgent
Disallow: /

User-agent: Applebot-Extended
Disallow: /

User-agent: Amazonbot
Disallow: /

User-agent: *
Disallow: /student/review
Disallow: /candidates/
Disallow: /jobs/
"""

BLOCKED_BOTS = (
    "gptbot",
    "google-extended",
    "ccbot",
    "claudebot",
    "bytespider",
    "meta-externalagent",
    "applebot-extended",
    "amazonbot",
    "diffbot",
    "scrapy",
    "httrack",
)


def register_crawler_guard(app: FastAPI) -> None:
    @app.middleware("http")
    async def block_scraper_bots(request: Request, call_next):
        ua = (request.headers.get("user-agent") or "").lower()
        if any(bot in ua for bot in BLOCKED_BOTS):
            return JSONResponse({"detail": "Blocked"}, status_code=403)
        response = await call_next(request)
        response.headers["X-Robots-Tag"] = "noai, noimageai"
        return response

    @app.get("/robots.txt", response_class=PlainTextResponse, include_in_schema=False)
    def robots_txt():
        return ROBOTS_TXT