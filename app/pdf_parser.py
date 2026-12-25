import hashlib
import io
import re

from pypdf import PdfReader
from pypdf.errors import PdfReadError

MAX_PDF_BYTES = 5 * 1024 * 1024  # 5 MB

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_RE = re.compile(
    r"(?<!\w)(?:"
    r"(?:\+?\d{1,3}[\s.-]?)?\d{5}[\s.-]\d{5}"                    # +91 98765 43210 / 98765-43210
    r"|(?:\+?\d{1,3}[\s.-]?)?\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}"  # +1-800-555-0199 / (415) 555-0199
    r"|(?:\+\d{1,3}[\s.-]?)?[6-9]\d{9}"                          # 9876543210 / +919876543210
    r")(?!\w)"
)


def hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def redact_pii(text: str) -> tuple[str, int]:
    count = 0

    def _sub_email(match: re.Match) -> str:
        nonlocal count
        count += 1
        return "[REDACTED_EMAIL]"

    def _sub_phone(match: re.Match) -> str:
        nonlocal count
        val = match.group(0)
        digits = re.sub(r"\D", "", val)
        if len(digits) < 10 or len(digits) > 13:
            return val
        count += 1
        return "[REDACTED_PHONE]"

    text = EMAIL_RE.sub(_sub_email, text)
    text = PHONE_RE.sub(_sub_phone, text)
    return text, count


def clean_extracted_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Rejoin PDF line-break hyphenations like "micro-\nservices"
    text = re.sub(r"-\s*\n\s*", "", text)
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    cleaned = "\n".join(lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def extract_pdf_text(data: bytes) -> dict:
    if not data:
        raise ValueError("Uploaded file is empty.")
    if len(data) > MAX_PDF_BYTES:
        raise ValueError("PDF exceeds the 5 MB limit.")
    if not data.lstrip().startswith(b"%PDF"):
        raise ValueError("File is not a valid PDF.")

    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            raise ValueError("Password-protected PDFs are not supported.")
        pages = [(page.extract_text() or "").strip() for page in reader.pages]
    except ValueError:
        raise
    except (PdfReadError, Exception) as exc:
        raise ValueError(f"Could not read PDF: {exc}") from exc

    raw = "\n\n".join(p for p in pages if p)
    cleaned = clean_extracted_text(raw)
    if len(cleaned) < 20:
        raise ValueError(
            "No selectable text found in this PDF (it may be a scanned image)."
        )

    redacted, redacted_count = redact_pii(cleaned)
    return {
        "text": redacted,
        "page_count": len(reader.pages),
        "redacted_items": redacted_count,
    }


def next_candidate_label(existing_labels: set[str]) -> str:
    idx = 0
    while True:
        label = f"Candidate {chr(65 + idx)}" if idx < 26 else f"Candidate {idx + 1}"
        if label not in existing_labels:
            return label
        idx += 1