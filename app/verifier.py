import re
from difflib import SequenceMatcher


def normalize_text(text: str) -> str:
    text = text.lower()
    text = text.replace("\u2018", "'").replace("\u2019", "'")
    text = text.replace("\u201c", '"').replace("\u201d", '"')
    text = text.replace("\u2013", "-").replace("\u2014", "-")
    text = text.replace("\u2022", " ")  # bullet symbol
    # Rejoin PDF line-break hyphenations like "micro-\nservices"
    text = re.sub(r"-\s*\n\s*", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip(" \t\r\n.,;:-")


def verify_quote(quote: str, resume_text: str, threshold: float = 0.88) -> dict:
    if not quote or not quote.strip():
        return {"verified": False, "match_type": "none", "confidence": 0.0}

    norm_quote = normalize_text(quote)
    norm_resume = normalize_text(resume_text)

    if len(norm_quote) < 6:
        return {"verified": False, "match_type": "too_short", "confidence": 0.0}

    if norm_quote in norm_resume:
        return {"verified": True, "match_type": "exact", "confidence": 1.0}

    q_len = len(norm_quote)
    if len(norm_resume) < q_len:
        score = SequenceMatcher(None, norm_quote, norm_resume).ratio()
        return {
            "verified": score >= threshold,
            "match_type": "fuzzy" if score >= threshold else "unverified",
            "confidence": round(score, 3),
        }

    best = 0.0
    step = max(1, q_len // 12)
    for start in range(0, len(norm_resume) - q_len + 1, step):
        window = norm_resume[start : start + q_len]
        score = SequenceMatcher(None, norm_quote, window).ratio()
        if score > best:
            best = score
            if best >= threshold:
                break

    verified = best >= threshold
    return {
        "verified": verified,
        "match_type": "fuzzy" if verified else "unverified",
        "confidence": round(best, 3),
    }