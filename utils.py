"""
NextHire AI — Utility Belt
===========================
Shared, stateless helper functions used across the application.
None of these functions call external services or hold mutable state.
"""

from __future__ import annotations

import logging
import logging.handlers
import os
import re
import json
import hashlib
from pathlib import Path
from datetime import datetime
from typing import Any, Union

from config import LOG_LEVEL, LOG_FILE, APP_NAME


# ─────────────────────────────────────────────────────────────────────────────
# Logging setup
# ─────────────────────────────────────────────────────────────────────────────

def setup_logging() -> logging.Logger:
    """
    Configure the root / application logger.

    - Console handler  : always active, INFO+ by default
    - Rotating file handler : writes to logs/nexthire.log, 5 MB × 3 backups
    - Returns the named logger for ``APP_NAME``

    Call once from ``app.py`` before the first request is handled.
    """
    # Ensure the log directory exists
    log_path = Path(LOG_FILE)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger(APP_NAME)
    logger.setLevel(getattr(logging, LOG_LEVEL, logging.INFO))

    if logger.handlers:
        # Avoid adding duplicate handlers when Flask reloads in debug mode
        return logger

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # ── Console handler ──────────────────────────────────────────────────────
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    console_handler.setLevel(logging.DEBUG)
    logger.addHandler(console_handler)

    # ── Rotating file handler ────────────────────────────────────────────────
    try:
        file_handler = logging.handlers.RotatingFileHandler(
            log_path,
            maxBytes=5 * 1024 * 1024,   # 5 MB per file
            backupCount=3,
            encoding="utf-8",
        )
        file_handler.setFormatter(formatter)
        file_handler.setLevel(getattr(logging, LOG_LEVEL, logging.INFO))
        logger.addHandler(file_handler)
    except OSError as exc:
        logger.warning("Could not open log file %s: %s", log_path, exc)

    return logger


# Convenience accessor — use  utils.log  anywhere in the codebase
log: logging.Logger = setup_logging()


# ─────────────────────────────────────────────────────────────────────────────
# File / Upload helpers
# ─────────────────────────────────────────────────────────────────────────────

def allowed_file(filename: str, allowed_extensions: frozenset | set) -> bool:
    """
    Return ``True`` when *filename* has an extension that is in
    *allowed_extensions* (case-insensitive, dot-stripped).

    Example::

        allowed_file("resume.PDF", {"pdf", "txt"})  # True
    """
    if "." not in filename:
        return False
    ext = filename.rsplit(".", 1)[1].lower().strip()
    return ext in {e.lower().strip() for e in allowed_extensions}


def safe_remove(path: str | Path) -> None:
    """
    Delete a file silently.  Used to remove uploaded files after parsing so
    that user data is never stored on disk longer than needed.
    """
    try:
        os.remove(path)
    except OSError:
        pass


# ─────────────────────────────────────────────────────────────────────────────
# Text helpers
# ─────────────────────────────────────────────────────────────────────────────

def truncate(text: str, max_chars: int = 500, suffix: str = "…") -> str:
    """
    Truncate *text* to at most *max_chars* characters, appending *suffix*
    when truncation occurs.  Safe to call on ``None`` (returns ``""``).
    """
    if not text:
        return ""
    text = str(text)
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip() + suffix


def clean_whitespace(text: str) -> str:
    """Collapse runs of whitespace and strip leading/trailing blanks."""
    if not text:
        return ""
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_json_block(text: str) -> dict | None:
    """
    Find the first ``{…}`` JSON object embedded in *text* and parse it.
    Returns ``None`` when no valid JSON is found.

    Useful for extracting structured evaluation data from LLM responses
    that may wrap JSON in prose or markdown code fences.
    """
    # Try direct parse first
    try:
        return json.loads(text.strip())
    except (json.JSONDecodeError, ValueError):
        pass

    # Extract from markdown code fence  ```json … ```
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fence_match:
        try:
            return json.loads(fence_match.group(1))
        except (json.JSONDecodeError, ValueError):
            pass

    # Extract raw  { … }  block
    brace_match = re.search(r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)?\}", text, re.DOTALL)
    if brace_match:
        try:
            return json.loads(brace_match.group(0))
        except (json.JSONDecodeError, ValueError):
            pass

    return None


# ─────────────────────────────────────────────────────────────────────────────
# Interview / scoring helpers
# ─────────────────────────────────────────────────────────────────────────────

def compute_word_count(text: str) -> int:
    """Return the number of words in *text*."""
    return len(text.split()) if text and text.strip() else 0


def clamp(value: float, lo: float = 0.0, hi: float = 100.0) -> float:
    """Clamp *value* to the inclusive range [*lo*, *hi*]."""
    return max(lo, min(hi, value))


def average(values: list[float | int]) -> float:
    """Return the arithmetic mean of *values*, or 0.0 for an empty list."""
    if not values:
        return 0.0
    return round(sum(values) / len(values), 2)


def score_to_grade(score: float) -> str:
    """
    Convert a 0–100 numeric score to a letter grade label.

    ==========  =====
    Score       Grade
    ==========  =====
    90 – 100    A+
    80 – 89     A
    70 – 79     B
    60 – 69     C
    50 – 59     D
    < 50        F
    ==========  =====
    """
    if score >= 90:
        return "A+"
    elif score >= 80:
        return "A"
    elif score >= 70:
        return "B"
    elif score >= 60:
        return "C"
    elif score >= 50:
        return "D"
    return "F"


def build_resume_summary(resume_data: dict) -> str:
    """
    Produce a concise plain-text summary of *resume_data* (as returned by
    ``ResumeParser``) for injection into agent prompts.

    Keeps the summary under ~600 characters to fit within prompt budgets.
    """
    if not resume_data:
        return ""

    lines: list[str] = []

    # Skills — flatten the category dict into a single comma list
    skills_dict: dict = resume_data.get("skills", {})
    all_skills: list[str] = []
    for kws in skills_dict.values():
        all_skills.extend(kws)
    if all_skills:
        lines.append("Skills: " + ", ".join(all_skills[:20]))

    # Education
    education = truncate(resume_data.get("education", ""), 120)
    if education:
        lines.append(f"Education: {education}")

    # Experience
    experience = truncate(resume_data.get("experience", ""), 150)
    if experience:
        lines.append(f"Experience: {experience}")

    # Projects
    projects = truncate(resume_data.get("projects", ""), 120)
    if projects:
        lines.append(f"Projects: {projects}")

    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# Misc
# ─────────────────────────────────────────────────────────────────────────────

def now_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""
    return datetime.utcnow().isoformat() + "Z"


def anonymise(text: str) -> str:
    """
    Replace email addresses and phone numbers in *text* with placeholders.
    Used in log messages to avoid accidentally logging PII.
    """
    text = re.sub(r"[\w.+-]+@[\w-]+\.[a-zA-Z]{2,}", "[EMAIL]", text)
    text = re.sub(r"\b(\+?\d[\d\s\-().]{7,}\d)\b", "[PHONE]", text)
    return text


def fingerprint(text: str) -> str:
    """Return a short SHA-256 hex digest of *text* for de-duplication."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
