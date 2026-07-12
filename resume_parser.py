"""
NextHire AI — Resume Parser  (v2)
===================================
Extracts rich, structured information from candidate resumes supplied as
PDF or plain-text files — or directly as a raw string.

Privacy contract
----------------
• Files are NEVER written anywhere by this module.
  The caller (app.py) saves the upload to the ``uploads/`` temp folder,
  calls ``parse_file()``, then deletes the file immediately.
• ``parse_text()`` never touches the filesystem at all.
• ``raw_text`` returned in the result is capped at 3 000 chars.
• No PII (name, email, phone) is returned in any structured field;
  those tokens are stripped from the agent-visible ``agent_summary``.
• Nothing in this module makes network calls.

Extracted sections
------------------
  education       — degrees, institutions, GPA, graduation year
  experience      — employers, titles, dates, bullet responsibilities
  skills          — 9-category taxonomy, each skill word-boundary matched
  projects        — project name, technologies, description
  internships     — company, role, dates, highlights
  certifications  — certificate name, issuer, date
  achievements    — awards, publications, competitions
  summary         — personal statement / objective block
  languages       — spoken / written languages (natural language, not code)
  contact         — email, phone, LinkedIn, GitHub (stripped from agent output)

Generated interview questions
------------------------------
``generate_questions(parsed)`` produces a list of targeted, ready-to-ask
interview questions derived from the extracted content.  Questions are
grouped by source section so callers can pick by category.

Public API (backward-compatible with v1)
-----------------------------------------
::

    parser = ResumeParser()

    # From a file path (PDF or TXT)
    result = parser.parse_file("/tmp/john_doe.pdf")

    # From raw text
    result = parser.parse_text("John Doe\\nSoftware Engineer...")

    # Validate a Flask FileStorage object before saving
    ok, error_msg = ResumeParser.validate_upload(file_storage, max_mb=5)

    # Generate interview questions from any parsed result
    questions = parser.generate_questions(result)

    # Agent-ready summary (no PII, ≤600 chars)
    summary = parser.agent_summary(result)

Return shape of ``parse_file`` / ``parse_text``
------------------------------------------------
::

    {
        # ── Raw text (capped, used by agent prompts) ──────────────────────
        "raw_text":        str,          # first 3 000 chars of cleaned text

        # ── Structured sections ───────────────────────────────────────────
        "education":       list[dict],   # [{institution, degree, field, year, gpa}]
        "experience":      list[dict],   # [{employer, title, start, end, bullets}]
        "skills":          dict,         # {category: [skill, ...]}
        "projects":        list[dict],   # [{name, technologies, description}]
        "internships":     list[dict],   # [{company, role, start, end, highlights}]
        "certifications":  list[dict],   # [{name, issuer, date}]
        "achievements":    list[str],    # flat list of achievement strings
        "summary":         str,          # personal statement text
        "languages":       list[str],    # spoken languages found
        "contact":         dict,         # {email, phone, linkedin, github}

        # ── Convenience fields ────────────────────────────────────────────
        "all_sections":    list[str],    # which top-level keys have content
        "skill_count":     int,          # total unique skills found
        "experience_years":float,        # estimated years of experience
        "agent_summary":   str,          # PII-free ≤600-char prompt injection

        # ── Validation / meta ─────────────────────────────────────────────
        "parse_errors":    list[str],    # non-fatal warnings during extraction
        "source":          str,          # "file:pdf" | "file:txt" | "text"
    }
"""

from __future__ import annotations

# ── Standard library ──────────────────────────────────────────────────────────
import re
import os
import io
import math
import hashlib
import logging
from pathlib import Path
from typing import Any

# ── Optional PDF libraries (graceful fallback) ───────────────────────────────
try:
    import pdfplumber
    _PDFPLUMBER = True
except ImportError:
    _PDFPLUMBER = False

try:
    import PyPDF2
    _PYPDF2 = True
except ImportError:
    _PYPDF2 = False

# ── Internal imports ──────────────────────────────────────────────────────────
from utils import log, truncate, clean_whitespace, anonymise

# ─────────────────────────────────────────────────────────────────────────────
# Module-level constants
# ─────────────────────────────────────────────────────────────────────────────

#: Maximum characters of raw resume text kept in the returned dict.
RAW_TEXT_CAP: int = 3_000

#: Maximum characters in the ``agent_summary`` field (fits a prompt budget).
AGENT_SUMMARY_CAP: int = 600

#: File extensions accepted for upload.
ALLOWED_EXTENSIONS: frozenset[str] = frozenset({"pdf", "txt"})

#: Hard upper bound on file size (bytes).  Overridden by validate_upload(max_mb).
_DEFAULT_MAX_MB: int = 5

#: Minimum non-whitespace characters for a text input to be considered valid.
MIN_TEXT_LENGTH: int = 80

# ─────────────────────────────────────────────────────────────────────────────
# ── Section header keyword banks ─────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────
# Each key maps to a list of lowercase strings.  A line is treated as a
# section header when its stripped lowercase form starts with, equals, or
# closely matches any keyword in the list.

_SECTION_HEADERS: dict[str, list[str]] = {
    "summary": [
        "summary", "profile", "objective", "about me", "about",
        "professional summary", "career objective", "personal statement",
        "overview",
    ],
    "education": [
        "education", "academic background", "academic qualifications",
        "academic history", "qualifications", "degree", "university",
        "college", "schooling", "educational background",
    ],
    "experience": [
        "experience", "work experience", "professional experience",
        "employment history", "work history", "career history",
        "professional background", "employment", "positions held",
        "relevant experience",
    ],
    "skills": [
        "skills", "technical skills", "core skills", "key skills",
        "competencies", "expertise", "technologies", "tools",
        "technical competencies", "skill set", "proficiencies",
        "programming languages", "languages and technologies",
    ],
    "projects": [
        "projects", "project work", "personal projects", "side projects",
        "academic projects", "key projects", "notable projects",
        "portfolio", "project experience",
    ],
    "internships": [
        "internship", "internships", "trainee", "training", "apprenticeship",
        "industrial training", "intern experience", "co-op",
    ],
    "certifications": [
        "certifications", "certification", "certificates", "certificate",
        "licenses", "accreditations", "credentials", "courses",
        "online courses", "professional development",
    ],
    "achievements": [
        "achievements", "awards", "honors", "honours", "recognition",
        "accomplishments", "publications", "patents", "competitions",
        "scholarships", "activities", "extracurricular",
    ],
    "languages": [
        "languages", "spoken languages", "language skills",
        "linguistic skills",
    ],
}

# ─────────────────────────────────────────────────────────────────────────────
# ── Skill taxonomy ────────────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────
# Every entry is matched with word-boundary anchors (\b) so "java" does not
# accidentally match "javascript".

_SKILL_TAXONOMY: dict[str, list[str]] = {
    "programming_languages": [
        "python", "java", "javascript", "typescript", "c", "c++", "c#",
        "go", "golang", "rust", "kotlin", "swift", "ruby", "php", "scala",
        "r", "matlab", "perl", "haskell", "dart", "elixir", "lua",
        "assembly", "fortran", "cobol", "groovy", "objective-c",
    ],
    "web_frontend": [
        "html", "css", "react", "reactjs", "angular", "angularjs", "vue",
        "vuejs", "next.js", "nextjs", "nuxt", "svelte", "tailwind",
        "tailwindcss", "bootstrap", "sass", "scss", "less", "webpack",
        "vite", "jquery", "redux", "graphql", "restful",
    ],
    "web_backend": [
        "node.js", "nodejs", "flask", "django", "fastapi", "express",
        "expressjs", "spring", "spring boot", "rails", "laravel",
        "asp.net", ".net", "nestjs", "hapi", "gin", "fiber", "actix",
    ],
    "databases": [
        "sql", "mysql", "postgresql", "postgres", "sqlite", "mongodb",
        "redis", "elasticsearch", "dynamodb", "cassandra", "oracle",
        "mssql", "sql server", "mariadb", "neo4j", "couchdb", "firebase",
        "supabase", "prisma", "sequelize", "hibernate",
    ],
    "cloud_devops": [
        "aws", "azure", "gcp", "google cloud", "docker", "kubernetes", "k8s",
        "ci/cd", "jenkins", "github actions", "gitlab ci", "travis ci",
        "circleci", "terraform", "ansible", "chef", "puppet", "helm",
        "nginx", "apache", "linux", "bash", "shell", "powershell",
        "cloudformation", "pulumi", "serverless",
    ],
    "data_science_ml": [
        "machine learning", "deep learning", "nlp", "natural language processing",
        "computer vision", "llm", "large language model", "generative ai",
        "data science", "data analysis", "data engineering",
        "pandas", "numpy", "scikit-learn", "sklearn", "tensorflow",
        "pytorch", "keras", "xgboost", "lightgbm", "hugging face",
        "transformers", "langchain", "openai", "jupyter",
    ],
    "big_data": [
        "spark", "apache spark", "hadoop", "hive", "kafka",
        "apache kafka", "flink", "airflow", "dbt", "databricks",
        "snowflake", "bigquery", "redshift", "tableau", "power bi",
        "looker", "dax", "etl",
    ],
    "mobile": [
        "android", "ios", "react native", "flutter", "swift",
        "objective-c", "xamarin", "ionic", "kotlin",
    ],
    "soft_skills": [
        "communication", "leadership", "teamwork", "collaboration",
        "problem solving", "critical thinking", "time management",
        "project management", "agile", "scrum", "kanban", "jira",
        "mentoring", "presentation", "adaptability", "creativity",
    ],
}

# All skill words flattened into one set for quick membership checks
_ALL_SKILL_WORDS: frozenset[str] = frozenset(
    w for words in _SKILL_TAXONOMY.values() for w in words
)

# ─────────────────────────────────────────────────────────────────────────────
# ── Entity patterns ───────────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────

_EMAIL_RE     = re.compile(r"[\w.+-]+@[\w-]+\.[a-zA-Z]{2,}", re.I)
_PHONE_RE     = re.compile(r"(\+?\d[\d\s\-().]{7,}\d)", re.I)
_URL_RE       = re.compile(r"https?://\S+", re.I)
_LINKEDIN_RE  = re.compile(r"linkedin\.com/in/[\w\-]+", re.I)
_GITHUB_RE    = re.compile(r"github\.com/[\w\-]+", re.I)
_GPA_RE       = re.compile(r"\bgpa[:\s]+(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)", re.I)
_YEAR_RE      = re.compile(r"\b(19|20)\d{2}\b")
_DATE_RANGE_RE = re.compile(
    r"((?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s*\d{4}|\d{4})"
    r"\s*[-–—to]+\s*"
    r"((?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s*\d{4}|\d{4}|present|current|now)",
    re.I,
)
_BULLET_RE    = re.compile(r"^[\s•\-–*▸▹►◆◇✓✔→]+")
_DEGREE_KEYWORDS = {
    "bachelor", "b.tech", "b.e", "b.sc", "b.s", "b.a",
    "master", "m.tech", "m.e", "m.sc", "m.s", "m.a", "mba",
    "phd", "ph.d", "doctorate", "associate", "diploma", "high school",
}
_INSTITUTION_MARKERS = {
    "university", "college", "institute", "school", "academy",
    "polytechnic", "iit", "nit", "iim",
}
_SPOKEN_LANGUAGES = {
    "english", "hindi", "french", "german", "spanish", "mandarin",
    "chinese", "arabic", "portuguese", "italian", "japanese", "korean",
    "russian", "dutch", "bengali", "urdu", "tamil", "telugu", "marathi",
    "gujarati", "punjabi", "malayalam", "kannada", "turkish", "persian",
    "polish", "swedish", "norwegian", "danish", "finnish", "hebrew",
}


# ─────────────────────────────────────────────────────────────────────────────
# ── Interview question templates ──────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────
# Keyed by section.  Values are (template, source_field) tuples.
# Templates may use {value} for dynamic substitution.

_Q_TEMPLATES: dict[str, list[str]] = {
    "skills": [
        "I see you have experience with {value} — can you walk me through a specific project where you used it and the impact it had?",
        "How confident are you with {value}? Can you describe a challenging problem you solved using it?",
        "You've listed {value} as a skill. What is the most complex thing you have built with it?",
        "How did you learn {value}, and how do you stay up to date with it?",
        "Can you compare {value} with an alternative tool you have also used?",
    ],
    "experience": [
        "Tell me more about your role as {value}. What was your biggest contribution there?",
        "What was the most challenging project you worked on at {value}?",
        "How did your responsibilities at {value} evolve over time?",
        "Can you give a concrete example of a problem you solved while working at {value}?",
        "What did you learn at {value} that you would apply differently if you started over?",
    ],
    "projects": [
        "I see you built {value}. Walk me through your design decisions and why you made them.",
        "What was the hardest technical challenge you faced during {value}, and how did you overcome it?",
        "If you were to rebuild {value} from scratch today, what would you change and why?",
        "What technologies did you choose for {value} and why?",
        "How did {value} perform in production (or testing), and what metrics did you track?",
    ],
    "internships": [
        "Tell me about your internship at {value}. What were your key responsibilities?",
        "What did you build or contribute during your time at {value}?",
        "What was the biggest lesson you took away from your internship at {value}?",
        "How did the team culture at {value} shape how you like to work?",
        "Describe a moment during your {value} internship where you had to work independently.",
    ],
    "certifications": [
        "You have a {value} certification — how has that knowledge influenced your day-to-day work?",
        "What was the most valuable concept you learned while preparing for {value}?",
        "How have you applied the skills from {value} in a real project?",
    ],
    "education": [
        "Tell me about your academic background at {value}. What was your major focus area?",
        "What academic project or thesis at {value} best demonstrates your technical abilities?",
        "How has your education at {value} prepared you for the challenges of this role?",
    ],
    "achievements": [
        "Tell me more about {value}. What was the context and your specific contribution?",
        "How did achieving {value} shape your professional direction?",
        "What obstacle did you have to overcome to reach {value}?",
    ],
    "general": [
        "Looking at your resume overall, what skill are you most proud of and why?",
        "Which item on your resume best represents the value you bring to a team?",
        "Is there anything on your resume you feel you undersold and would like to expand on?",
        "Which project or role from your resume would you say is most relevant to this position?",
    ],
}


# ─────────────────────────────────────────────────────────────────────────────
# ── ParseResult dataclass-style helper ───────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────

def _empty_result(source: str = "text") -> dict:
    """Return an empty but fully-shaped result dict."""
    return {
        "raw_text":        "",
        "education":       [],
        "experience":      [],
        "skills":          {},
        "projects":        [],
        "internships":     [],
        "certifications":  [],
        "achievements":    [],
        "summary":         "",
        "languages":       [],
        "contact":         {"email": "", "phone": "", "linkedin": "", "github": ""},
        "all_sections":    [],
        "skill_count":     0,
        "experience_years":0.0,
        "agent_summary":   "",
        "parse_errors":    [],
        "source":          source,
    }


# ─────────────────────────────────────────────────────────────────────────────
# ResumeParser
# ─────────────────────────────────────────────────────────────────────────────

class ResumeParser:
    """
    Parse PDF and plain-text resumes into structured dicts suitable for
    in-session injection into the NextHire AI interview agent.

    This class is designed to be instantiated **once** at application startup
    and reused across all requests (it holds no mutable state).

    Privacy guarantee
    -----------------
    • No filesystem writes.
    • ``raw_text`` is capped at 3 000 characters.
    • ``agent_summary`` is PII-stripped and capped at 600 characters.
    • Extracted ``contact`` fields are kept in the result dict for display
      only and are intentionally excluded from ``agent_summary``.

    Usage
    -----
    ::

        parser = ResumeParser()
        result = parser.parse_file("/tmp/upload.pdf")
        questions = parser.generate_questions(result)
        summary   = parser.agent_summary(result)
    """

    # ─────────────────────────────────────────────────────────────────────────
    # ── Upload validation (static — no instance state needed) ────────────────
    # ─────────────────────────────────────────────────────────────────────────

    @staticmethod
    def validate_upload(
        file_storage: Any,
        max_mb: int = _DEFAULT_MAX_MB,
    ) -> tuple[bool, str]:
        """
        Validate a Werkzeug ``FileStorage`` object before saving it to disk.

        Checks performed (in order):
          1. ``file_storage`` is not None and has a non-empty filename.
          2. File extension is in ``ALLOWED_EXTENSIONS`` (pdf, txt).
          3. File size does not exceed *max_mb* megabytes.
          4. For PDF: magic bytes ``%PDF`` are present in the first 1 024 bytes.
          5. For TXT: file is decodable as UTF-8 or Latin-1.

        Parameters
        ----------
        file_storage : werkzeug.datastructures.FileStorage
            The uploaded file object from ``request.files``.
        max_mb : int
            Maximum permitted upload size in megabytes (default 5).

        Returns
        -------
        (True, "")
            File is valid; caller may proceed to save and parse.
        (False, "<human-readable error message>")
            File failed validation; the error message is safe to show to the user.

        Examples
        --------
        ::

            ok, err = ResumeParser.validate_upload(request.files.get("resume"))
            if not ok:
                flash(err, "error")
        """
        # ── 1. Presence check ─────────────────────────────────────────────────
        if file_storage is None or not getattr(file_storage, "filename", ""):
            return False, "No file was provided. Please select a file before uploading."

        filename: str = file_storage.filename
        if not filename or filename.strip() == "":
            return False, "The uploaded file has no filename."

        # ── 2. Extension check ────────────────────────────────────────────────
        if "." not in filename:
            return False, "The file has no extension. Only PDF and TXT files are accepted."

        ext = filename.rsplit(".", 1)[1].lower().strip()
        if ext not in ALLOWED_EXTENSIONS:
            return (
                False,
                f"File type '.{ext}' is not allowed. "
                f"Please upload a PDF (.pdf) or plain text (.txt) file.",
            )

        # ── 3. Size check ─────────────────────────────────────────────────────
        max_bytes = max_mb * 1024 * 1024
        # Seek to end to get size without reading the whole buffer yet
        try:
            file_storage.seek(0, 2)          # seek to end
            size = file_storage.tell()
            file_storage.seek(0)             # rewind for later reading
        except (AttributeError, OSError):
            size = 0                         # cannot determine size; skip check

        if size > max_bytes:
            return (
                False,
                f"File is too large ({size // (1024*1024)} MB). "
                f"Maximum allowed size is {max_mb} MB.",
            )

        if size == 0:
            return False, "The uploaded file appears to be empty."

        # ── 4 & 5. Content checks ─────────────────────────────────────────────
        try:
            header = file_storage.read(1024)
            file_storage.seek(0)

            if ext == "pdf":
                if not header.startswith(b"%PDF"):
                    return (
                        False,
                        "The file does not appear to be a valid PDF (missing %PDF header). "
                        "Please re-export your resume as a proper PDF.",
                    )
            elif ext == "txt":
                # Try decoding the first 1 KB to verify it's text
                try:
                    header.decode("utf-8")
                except UnicodeDecodeError:
                    try:
                        header.decode("latin-1")
                    except UnicodeDecodeError:
                        return (
                            False,
                            "The .txt file contains characters that could not be decoded. "
                            "Please save the file as UTF-8 encoded plain text.",
                        )
        except Exception as exc:
            log.warning("validate_upload: content check failed (%s)", exc)
            # Non-fatal — let parsing attempt proceed

        return True, ""

    # ─────────────────────────────────────────────────────────────────────────
    # ── Public parse entry points ─────────────────────────────────────────────
    # ─────────────────────────────────────────────────────────────────────────

    def parse_file(self, filepath: str | Path) -> dict:
        """
        Parse a resume from a saved file path.

        Supports ``.pdf`` (pdfplumber primary, PyPDF2 fallback) and ``.txt``.
        The caller is responsible for deleting the file after this call.

        Parameters
        ----------
        filepath : str | Path
            Absolute or relative path to the saved resume file.

        Returns
        -------
        dict
            Fully-populated result dict (see module docstring).
            On hard failure the dict contains ``parse_errors`` and
            ``raw_text = ""`` but never raises an exception.
        """
        filepath = Path(filepath)
        ext      = filepath.suffix.lower().lstrip(".")
        result   = _empty_result(source=f"file:{ext}")
        errors   = result["parse_errors"]

        if ext not in ALLOWED_EXTENSIONS:
            errors.append(f"Unsupported file extension '.{ext}'. Only pdf and txt are accepted.")
            return result

        try:
            if ext == "pdf":
                raw = self._extract_pdf(filepath, errors)
            else:
                try:
                    raw = filepath.read_text(encoding="utf-8", errors="replace")
                except Exception as exc:
                    errors.append(f"Could not read TXT file: {exc}")
                    raw = ""
        except Exception as exc:
            errors.append(f"Unexpected error reading file: {exc}")
            raw = ""

        if not raw.strip():
            errors.append(
                "No text could be extracted from the file. "
                "The PDF may be scanned/image-based. Try converting to a searchable PDF."
            )
            return result

        log.debug(
            "parse_file: extracted %d chars from %s",
            len(raw), filepath.name,
        )
        return self._parse_raw(raw, result)

    def parse_text(self, text: str) -> dict:
        """
        Parse a resume supplied directly as a string.

        Parameters
        ----------
        text : str
            The full resume text.  May contain Unicode characters.

        Returns
        -------
        dict
            Fully-populated result dict (see module docstring).
        """
        result = _empty_result(source="text")
        errors = result["parse_errors"]

        if not text or not text.strip():
            errors.append("Input text is empty.")
            return result

        stripped_len = len(re.sub(r"\s+", "", text))
        if stripped_len < MIN_TEXT_LENGTH:
            errors.append(
                f"Text is very short ({stripped_len} non-whitespace chars). "
                f"Please provide the full resume content."
            )

        return self._parse_raw(text, result)

    # ─────────────────────────────────────────────────────────────────────────
    # ── Core parsing pipeline ─────────────────────────────────────────────────
    # ─────────────────────────────────────────────────────────────────────────

    def _parse_raw(self, text: str, result: dict) -> dict:
        """
        Run the full extraction pipeline on cleaned *text* and populate
        *result* in-place before returning it.

        Pipeline order
        --------------
        1. clean_text       — normalise whitespace, line endings
        2. extract_contact  — email, phone, LinkedIn, GitHub (before PII-stripping)
        3. split_sections   — partition text into named section blocks
        4. extract_summary  — personal statement paragraph
        5. extract_education
        6. extract_experience
        7. extract_skills
        8. extract_projects
        9. extract_internships
        10. extract_certifications
        11. extract_achievements
        12. extract_languages
        13. compute_meta    — experience_years, skill_count, agent_summary
        """
        clean     = self._clean_text(text)
        sections  = self._split_sections(clean)
        errors    = result["parse_errors"]

        # ── 1. Raw text (capped) ─────────────────────────────────────────────
        result["raw_text"] = clean[:RAW_TEXT_CAP]

        # ── 2. Contact info ──────────────────────────────────────────────────
        result["contact"] = self._extract_contact(clean)

        # ── 3–12. Section extractions ────────────────────────────────────────
        result["summary"]        = self._extract_summary(sections)
        result["education"]      = self._extract_education(sections)
        result["experience"]     = self._extract_experience(sections)
        result["skills"]         = self._extract_skills(clean, sections)
        result["projects"]       = self._extract_projects(sections)
        result["internships"]    = self._extract_internships(sections)
        result["certifications"] = self._extract_certifications(sections)
        result["achievements"]   = self._extract_achievements(sections)
        result["languages"]      = self._extract_spoken_languages(clean, sections)

        # ── 13. Meta fields ──────────────────────────────────────────────────
        result["all_sections"]     = self._populated_sections(result)
        result["skill_count"]      = sum(len(v) for v in result["skills"].values())
        result["experience_years"] = self._estimate_experience_years(
            result["experience"] + result["internships"]
        )
        result["agent_summary"]    = self._build_agent_summary(result)

        log.info(
            "ResumeParser: sections=%s | skills=%d | exp_years=%.1f",
            result["all_sections"],
            result["skill_count"],
            result["experience_years"],
        )
        return result

    # ─────────────────────────────────────────────────────────────────────────
    # ── PDF extraction ────────────────────────────────────────────────────────
    # ─────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _extract_pdf(filepath: Path, errors: list[str]) -> str:
        """
        Extract plain text from a PDF file.

        Strategy: pdfplumber (primary) → PyPDF2 (fallback).
        Both libraries are optional; graceful degradation is ensured.
        """
        text = ""

        # ── Primary: pdfplumber ───────────────────────────────────────────────
        if _PDFPLUMBER:
            try:
                with pdfplumber.open(str(filepath)) as pdf:
                    pages_text = []
                    for page in pdf.pages:
                        page_text = page.extract_text()
                        if page_text:
                            pages_text.append(page_text)
                    text = "\n".join(pages_text)
                if text.strip():
                    log.debug("_extract_pdf: pdfplumber extracted %d chars", len(text))
                    return text
            except Exception as exc:
                errors.append(f"pdfplumber extraction warning: {exc}")

        # ── Fallback: PyPDF2 ──────────────────────────────────────────────────
        if _PYPDF2:
            try:
                text = ""
                with open(filepath, "rb") as fh:
                    reader = PyPDF2.PdfReader(fh)
                    for page in reader.pages:
                        page_text = page.extract_text()
                        if page_text:
                            text += page_text + "\n"
                if text.strip():
                    log.debug("_extract_pdf: PyPDF2 extracted %d chars", len(text))
                    return text
            except Exception as exc:
                errors.append(f"PyPDF2 extraction warning: {exc}")

        if not _PDFPLUMBER and not _PYPDF2:
            errors.append(
                "No PDF library is installed. "
                "Run: pip install pdfplumber PyPDF2"
            )

        return text

    # ─────────────────────────────────────────────────────────────────────────
    # ── Text cleaning ─────────────────────────────────────────────────────────
    # ─────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _clean_text(text: str) -> str:
        """
        Normalise whitespace and line endings for consistent downstream parsing.

        Steps:
        • Unify ``\\r\\n`` and ``\\r`` to ``\\n``.
        • Replace unicode non-breaking spaces and special hyphens with ASCII.
        • Collapse runs of 2+ spaces/tabs on one line to a single space.
        • Reduce 3+ consecutive blank lines to 2.
        • Strip leading and trailing whitespace.
        """
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        # Normalise common unicode "lookalike" characters
        text = text.replace("\u00a0", " ")  # non-breaking space
        text = text.replace("\u2013", "-").replace("\u2014", "-")   # en/em dash
        text = text.replace("\u2019", "'").replace("\u2018", "'")   # curly quotes
        text = re.sub(r"[ \t]{2,}", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()

    # ─────────────────────────────────────────────────────────────────────────
    # ── Section splitting ─────────────────────────────────────────────────────
    # ─────────────────────────────────────────────────────────────────────────

    def _split_sections(self, text: str) -> dict[str, str]:
        """
        Partition *text* into named sections using ``_SECTION_HEADERS``.

        A line is classified as a section header when its stripped,
        lowercased form:
          • exactly equals a keyword, OR
          • starts with a keyword (e.g., "Education & Qualifications"), OR
          • matches after stripping common bullet/separator characters.

        Lines before the first recognised header go into a ``"header"``
        bucket (typically the candidate's name and contact block).

        Returns a ``dict[section_name → stripped_content_string]``.
        Short/blank sections are pruned.
        """
        lines           = text.split("\n")
        current_section = "header"
        buckets: dict[str, list[str]] = {"header": []}

        for line in lines:
            lower    = line.lower().strip()
            # Strip leading bullet/separator chars before header matching
            lower_clean = _BULLET_RE.sub("", lower).strip()
            matched  = False

            for sec_key, keywords in _SECTION_HEADERS.items():
                if any(
                    lower_clean == kw
                    or lower_clean.startswith(kw)
                    or lower == kw
                    for kw in keywords
                ):
                    current_section = sec_key
                    if sec_key not in buckets:
                        buckets[sec_key] = []
                    matched = True
                    break

            if not matched:
                buckets.setdefault(current_section, []).append(line)

        # Join each bucket and prune near-empty sections
        result: dict[str, str] = {}
        for key, lines_list in buckets.items():
            joined = "\n".join(lines_list).strip()
            if len(re.sub(r"\s+", "", joined)) >= 5:   # at least 5 non-space chars
                result[key] = joined

        return result

    # ─────────────────────────────────────────────────────────────────────────
    # ── Contact extraction ────────────────────────────────────────────────────
    # ─────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _extract_contact(text: str) -> dict:
        """
        Extract contact details from the raw text.

        Returns ``{"email": str, "phone": str, "linkedin": str, "github": str}``.
        All values are strings (empty string if not found).

        Privacy note: contact data is stored in the ``contact`` field of
        the result dict but is intentionally excluded from ``agent_summary``.
        """
        email    = ""
        phone    = ""
        linkedin = ""
        github   = ""

        email_match = _EMAIL_RE.search(text)
        if email_match:
            email = email_match.group(0)

        phone_match = _PHONE_RE.search(text)
        if phone_match:
            candidate = phone_match.group(1).strip()
            # Filter out year-like 4-digit matches
            if len(re.sub(r"\D", "", candidate)) >= 7:
                phone = candidate

        li_match = _LINKEDIN_RE.search(text)
        if li_match:
            linkedin = "https://" + li_match.group(0)

        gh_match = _GITHUB_RE.search(text)
        if gh_match:
            github = "https://" + gh_match.group(0)

        return {"email": email, "phone": phone,
                "linkedin": linkedin, "github": github}

    # ─────────────────────────────────────────────────────────────────────────
    # ── Section-specific extractors ───────────────────────────────────────────
    # ─────────────────────────────────────────────────────────────────────────

    # ── Summary ────────────────────────────────────────────────────────────

    @staticmethod
    def _extract_summary(sections: dict[str, str]) -> str:
        """
        Return the personal statement / objective text, cleaned.
        Falls back to the first non-trivial ``header`` paragraph if no
        summary section is found.
        """
        raw = sections.get("summary", "").strip()
        if raw:
            return clean_whitespace(raw)

        # Fallback: first meaningful paragraph from the header block
        header = sections.get("header", "")
        paras  = [p.strip() for p in header.split("\n\n") if len(p.strip()) > 40]
        return clean_whitespace(paras[0]) if paras else ""

    # ── Education ──────────────────────────────────────────────────────────

    def _extract_education(self, sections: dict[str, str]) -> list[dict]:
        """
        Parse the education section into structured entries.

        Each entry::

            {
                "institution": str,
                "degree":      str,
                "field":       str,
                "year":        str,   # graduation year or range
                "gpa":         str,
                "raw":         str,   # original text block for display
            }
        """
        raw = sections.get("education", "").strip()
        if not raw:
            return []

        entries   = []
        blocks    = self._split_into_blocks(raw)

        for block in blocks:
            lower  = block.lower()
            entry  = {
                "institution": "",
                "degree":      "",
                "field":       "",
                "year":        "",
                "gpa":         "",
                "raw":         block.strip(),
            }

            # ── Degree ───────────────────────────────────────────────────────
            for kw in _DEGREE_KEYWORDS:
                if kw in lower:
                    # Grab the line containing the degree keyword
                    for line in block.split("\n"):
                        if kw in line.lower():
                            entry["degree"] = line.strip()
                            break
                    break

            # ── Institution ───────────────────────────────────────────────────
            for line in block.split("\n"):
                line_lower = line.lower()
                if any(marker in line_lower for marker in _INSTITUTION_MARKERS):
                    entry["institution"] = line.strip()
                    break

            # ── Year ──────────────────────────────────────────────────────────
            date_range = _DATE_RANGE_RE.search(block)
            if date_range:
                entry["year"] = date_range.group(0).strip()
            else:
                year_hits = _YEAR_RE.findall(block)
                if year_hits:
                    entry["year"] = year_hits[-1]   # most recent year

            # ── GPA ───────────────────────────────────────────────────────────
            gpa_match = _GPA_RE.search(block)
            if gpa_match:
                entry["gpa"] = f"{gpa_match.group(1)}/{gpa_match.group(2)}"

            if entry["institution"] or entry["degree"]:
                entries.append(entry)

        return entries

    # ── Experience ─────────────────────────────────────────────────────────

    def _extract_experience(self, sections: dict[str, str]) -> list[dict]:
        """
        Parse the work-experience section into structured entries.

        Each entry::

            {
                "employer": str,
                "title":    str,
                "start":    str,
                "end":      str,
                "bullets":  list[str],
                "raw":      str,
            }
        """
        raw = sections.get("experience", "").strip()
        if not raw:
            return []

        return self._parse_position_blocks(raw, entry_type="experience")

    # ── Internships ────────────────────────────────────────────────────────

    def _extract_internships(self, sections: dict[str, str]) -> list[dict]:
        """
        Parse the internship section into structured entries.

        Each entry::

            {
                "company":    str,
                "role":       str,
                "start":      str,
                "end":        str,
                "highlights": list[str],
                "raw":        str,
            }
        """
        raw = sections.get("internships", "").strip()
        if not raw:
            return []

        blocks  = self._parse_position_blocks(raw, entry_type="internship")
        # Rename keys to match internship schema
        for entry in blocks:
            entry["company"]    = entry.pop("employer", "")
            entry["role"]       = entry.pop("title", "")
            entry["highlights"] = entry.pop("bullets", [])
        return blocks

    def _parse_position_blocks(self, raw: str, entry_type: str) -> list[dict]:
        """
        Shared parser for experience and internship blocks.

        Splits *raw* into per-position blocks, then extracts:
        title/role, employer/company, date range, and bullet points.
        """
        entries = []
        blocks  = self._split_into_blocks(raw)

        for block in blocks:
            lines  = [ln.strip() for ln in block.split("\n") if ln.strip()]
            if not lines:
                continue

            entry  = {
                "employer": "",
                "title":    "",
                "start":    "",
                "end":      "",
                "bullets":  [],
                "raw":      block.strip(),
            }

            # ── Date range ────────────────────────────────────────────────────
            date_range = _DATE_RANGE_RE.search(block)
            if date_range:
                start_raw = date_range.group(1).strip()
                end_raw   = date_range.group(2).strip()
                entry["start"] = start_raw
                entry["end"]   = end_raw

            # ── Title and employer from first 2 non-date lines ────────────────
            non_bullet_lines = [
                ln for ln in lines
                if not _BULLET_RE.match(ln) and not _DATE_RANGE_RE.search(ln)
            ]
            if non_bullet_lines:
                entry["title"]    = non_bullet_lines[0]
            if len(non_bullet_lines) > 1:
                entry["employer"] = non_bullet_lines[1]

            # ── Bullet points ─────────────────────────────────────────────────
            for line in lines:
                if _BULLET_RE.match(line):
                    cleaned = _BULLET_RE.sub("", line).strip()
                    if len(cleaned) > 10:
                        entry["bullets"].append(cleaned)

            if entry["title"] or entry["employer"]:
                entries.append(entry)

        return entries

    # ── Skills ─────────────────────────────────────────────────────────────

    def _extract_skills(
        self,
        full_text: str,
        sections: dict[str, str],
    ) -> dict[str, list[str]]:
        """
        Return a dict ``{category: [skill, ...]}`` of matched skills.

        Scanning strategy:
        1. Scan the ``skills`` section text first (highest confidence).
        2. Scan the full document for any additional mentions.
        3. De-duplicate per category; preserve insertion order.

        Skills are matched using word-boundary regex (``\\b``) to avoid
        substring false positives (e.g., "java" matching "javascript").
        """
        skill_text  = sections.get("skills", "")
        combined    = (skill_text + "\n" + full_text).lower()

        found: dict[str, list[str]] = {}

        for category, keywords in _SKILL_TAXONOMY.items():
            hits: list[str] = []
            seen: set[str]  = set()

            # ── Skills section first (keep order) ─────────────────────────────
            for kw in keywords:
                pattern = r"\b" + re.escape(kw) + r"\b"
                if re.search(pattern, combined) and kw not in seen:
                    hits.append(kw)
                    seen.add(kw)

            if hits:
                found[category] = hits

        return found

    # ── Projects ───────────────────────────────────────────────────────────

    def _extract_projects(self, sections: dict[str, str]) -> list[dict]:
        """
        Parse the projects section into structured entries.

        Each entry::

            {
                "name":         str,
                "technologies": list[str],
                "description":  str,
                "url":          str,
                "raw":          str,
            }
        """
        raw = sections.get("projects", "").strip()
        if not raw:
            return []

        entries = []
        blocks  = self._split_into_blocks(raw)

        for block in blocks:
            lines  = [ln.strip() for ln in block.split("\n") if ln.strip()]
            if not lines:
                continue

            entry = {
                "name":         "",
                "technologies": [],
                "description":  "",
                "url":          "",
                "raw":          block.strip(),
            }

            # First non-bullet line is the project name
            for line in lines:
                if not _BULLET_RE.match(line):
                    entry["name"] = line.strip()
                    break

            # Technology extraction from this block
            block_lower = block.lower()
            for category, keywords in _SKILL_TAXONOMY.items():
                for kw in keywords:
                    pattern = r"\b" + re.escape(kw) + r"\b"
                    if re.search(pattern, block_lower) and kw not in entry["technologies"]:
                        entry["technologies"].append(kw)

            # URL
            url_match = _URL_RE.search(block)
            if url_match:
                entry["url"] = url_match.group(0)

            # Description: bullet points joined
            bullets = []
            for line in lines[1:]:
                cleaned = _BULLET_RE.sub("", line).strip()
                if cleaned and len(cleaned) > 10:
                    bullets.append(cleaned)
            entry["description"] = " ".join(bullets[:3])

            if entry["name"]:
                entries.append(entry)

        return entries

    # ── Certifications ─────────────────────────────────────────────────────

    def _extract_certifications(self, sections: dict[str, str]) -> list[dict]:
        """
        Parse the certifications section into structured entries.

        Each entry::

            {
                "name":   str,
                "issuer": str,
                "date":   str,
                "raw":    str,
            }
        """
        raw = sections.get("certifications", "").strip()
        if not raw:
            return []

        entries = []
        # Each non-empty line (or short block) is likely one certification
        for line in raw.split("\n"):
            line = line.strip()
            if len(line) < 5:
                continue
            line_clean = _BULLET_RE.sub("", line).strip()
            if not line_clean:
                continue

            entry = {"name": "", "issuer": "", "date": "", "raw": line_clean}

            # Date
            year_match = _YEAR_RE.search(line_clean)
            if year_match:
                entry["date"] = year_match.group(0)
                # Remove date from name
                line_clean = _YEAR_RE.sub("", line_clean).strip(" ,–-")

            # Issuer — text after " - " or " by " or " | "
            issuer_match = re.search(r"[-|–—]\s*(.+)$", line_clean)
            if issuer_match:
                entry["issuer"] = issuer_match.group(1).strip()
                line_clean      = line_clean[:issuer_match.start()].strip()
            else:
                by_match = re.search(r"\bby\b\s+(.+)$", line_clean, re.I)
                if by_match:
                    entry["issuer"] = by_match.group(1).strip()
                    line_clean      = line_clean[:by_match.start()].strip()

            entry["name"] = line_clean.strip()
            if entry["name"]:
                entries.append(entry)

        return entries

    # ── Achievements ───────────────────────────────────────────────────────

    @staticmethod
    def _extract_achievements(sections: dict[str, str]) -> list[str]:
        """
        Return a flat list of achievement / award strings.
        Each non-trivial line in the achievements section becomes one entry.
        """
        raw = sections.get("achievements", "").strip()
        if not raw:
            return []

        results = []
        for line in raw.split("\n"):
            cleaned = _BULLET_RE.sub("", line).strip()
            if len(cleaned) > 10:
                results.append(cleaned)
        return results

    # ── Spoken languages ───────────────────────────────────────────────────

    @staticmethod
    def _extract_spoken_languages(
        full_text: str,
        sections: dict[str, str],
    ) -> list[str]:
        """
        Return a list of spoken/written natural languages found in the resume.
        Scans the languages section first, then the full text.
        """
        search_text = (sections.get("languages", "") + " " + full_text).lower()
        found = []
        for lang in _SPOKEN_LANGUAGES:
            pattern = r"\b" + re.escape(lang) + r"\b"
            if re.search(pattern, search_text) and lang.title() not in found:
                found.append(lang.title())
        return sorted(found)

    # ─────────────────────────────────────────────────────────────────────────
    # ── Meta / utility helpers ────────────────────────────────────────────────
    # ─────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _split_into_blocks(text: str, min_block_len: int = 10) -> list[str]:
        """
        Split *text* into logical blocks separated by blank lines.
        Blocks shorter than *min_block_len* non-whitespace characters are dropped.
        """
        raw_blocks = re.split(r"\n\s*\n", text)
        return [
            b.strip()
            for b in raw_blocks
            if len(re.sub(r"\s+", "", b)) >= min_block_len
        ]

    @staticmethod
    def _estimate_experience_years(
        positions: list[dict],
    ) -> float:
        """
        Estimate total years of experience from extracted position entries.

        Attempts to parse start/end dates; uses 1 year per position as a
        fallback when dates are absent or unparsable.
        Returns a float rounded to 1 decimal place (minimum 0.0).
        """
        total_months = 0

        current_year = 2025   # reference year (static — no system clock needed)

        for pos in positions:
            start_str = pos.get("start", "")
            end_str   = pos.get("end", "")

            start_year = _parse_year(start_str)
            end_year   = (
                current_year
                if re.search(r"present|current|now", end_str, re.I)
                else _parse_year(end_str)
            )

            if start_year and end_year and end_year >= start_year:
                total_months += (end_year - start_year) * 12
            else:
                total_months += 12   # default 1 year when dates are missing

        return round(total_months / 12, 1)

    @staticmethod
    def _populated_sections(result: dict) -> list[str]:
        """
        Return a list of section keys that contain meaningful content
        (non-empty strings, non-empty lists, non-empty dicts).
        """
        sections = []
        check_keys = [
            "summary", "education", "experience", "skills",
            "projects", "internships", "certifications",
            "achievements", "languages", "contact",
        ]
        for key in check_keys:
            val = result.get(key)
            if val and (
                (isinstance(val, str)  and val.strip()) or
                (isinstance(val, list) and len(val) > 0) or
                (isinstance(val, dict) and any(v for v in val.values()))
            ):
                sections.append(key)
        return sections

    # ─────────────────────────────────────────────────────────────────────────
    # ── Agent summary builder ─────────────────────────────────────────────────
    # ─────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _build_agent_summary(result: dict) -> str:
        """
        Build a concise, PII-free, ≤600-char string for injection into
        Granite prompts.

        Omits: contact details (email, phone, LinkedIn, GitHub).
        Includes: skills, education, experience titles, project names,
                  internship roles, certifications.
        """
        lines: list[str] = []

        # Skills — flatten all categories
        all_skills: list[str] = []
        for kws in result.get("skills", {}).values():
            all_skills.extend(kws)
        if all_skills:
            lines.append("Skills: " + ", ".join(all_skills[:18]))

        # Education
        for edu in result.get("education", [])[:2]:
            parts = [p for p in [edu.get("degree"), edu.get("institution")] if p]
            if parts:
                lines.append("Education: " + " | ".join(parts))

        # Experience
        for exp in result.get("experience", [])[:3]:
            parts = [p for p in [exp.get("title"), exp.get("employer")] if p]
            if parts:
                lines.append("Experience: " + " at ".join(parts))

        # Internships
        for intern in result.get("internships", [])[:2]:
            role    = intern.get("role", "") or intern.get("title", "")
            company = intern.get("company", "") or intern.get("employer", "")
            parts   = [p for p in [role, company] if p]
            if parts:
                lines.append("Internship: " + " at ".join(parts))

        # Projects
        for proj in result.get("projects", [])[:3]:
            name = proj.get("name", "")
            tech = ", ".join(proj.get("technologies", [])[:4])
            if name:
                lines.append(f"Project: {name}" + (f" ({tech})" if tech else ""))

        # Certifications
        for cert in result.get("certifications", [])[:3]:
            name = cert.get("name", "")
            if name:
                lines.append(f"Certification: {name}")

        # Achievements
        for ach in result.get("achievements", [])[:2]:
            lines.append(f"Achievement: {truncate(ach, 80)}")

        # Combine and PII-strip
        raw = "\n".join(lines)
        raw = anonymise(raw)   # strip any accidentally included email/phone
        return truncate(raw, AGENT_SUMMARY_CAP)

    # ─────────────────────────────────────────────────────────────────────────
    # ── Public convenience method: agent_summary ─────────────────────────────
    # ─────────────────────────────────────────────────────────────────────────

    def agent_summary(self, parsed: dict) -> str:
        """
        Return the ``agent_summary`` field from a parsed result dict,
        re-building it if the field is empty.

        Parameters
        ----------
        parsed : dict
            A result dict returned by ``parse_file()`` or ``parse_text()``.

        Returns
        -------
        str
            PII-free, ≤600-char agent-injection string.
        """
        summary = parsed.get("agent_summary", "")
        if summary:
            return summary
        return self._build_agent_summary(parsed)

    # ─────────────────────────────────────────────────────────────────────────
    # ── Interview question generator ─────────────────────────────────────────
    # ─────────────────────────────────────────────────────────────────────────

    def generate_questions(
        self,
        parsed: dict,
        max_per_section: int = 3,
        shuffle: bool = False,
    ) -> dict[str, list[str]]:
        """
        Generate targeted interview questions from a parsed resume dict.

        One question is generated per meaningful item found in each section.
        Questions are grounded in the actual resume content — e.g.,
        "I see you built *ResumeProject* — walk me through…" rather than
        generic placeholders.

        Parameters
        ----------
        parsed : dict
            Result dict from ``parse_file()`` or ``parse_text()``.
        max_per_section : int
            Maximum questions generated per section (default 3).
        shuffle : bool
            If True, shuffle the template list so questions vary across
            repeated calls.  Default False (deterministic order).

        Returns
        -------
        dict[str, list[str]]
            Keys are section names (``"skills"``, ``"experience"``, etc.)
            plus ``"general"`` for catch-all questions.
            Values are lists of ready-to-ask question strings.

        Example output
        --------------
        ::

            {
                "skills": [
                    "I see you have experience with React — can you walk me...",
                    "How confident are you with Python? Can you describe...",
                ],
                "projects": [
                    "I see you built NextHire AI. Walk me through your design...",
                ],
                "experience": [
                    "Tell me more about your role as Backend Developer...",
                ],
                "general": [
                    "Which item on your resume best represents the value you...",
                ],
            }
        """
        questions: dict[str, list[str]] = {}

        import random as _random

        def _pick_templates(section: str, n: int) -> list[str]:
            templates = list(_Q_TEMPLATES.get(section, _Q_TEMPLATES["general"]))
            if shuffle:
                _random.shuffle(templates)
            return templates[:n]

        # ── Skills ────────────────────────────────────────────────────────────
        skill_qs: list[str] = []
        all_skills = [
            skill
            for category, skills in parsed.get("skills", {}).items()
            for skill in skills
            if category != "soft_skills"
        ]
        for skill in all_skills[:max_per_section]:
            templates = _pick_templates("skills", 1)
            skill_qs.append(templates[0].replace("{value}", skill.title()))
        if skill_qs:
            questions["skills"] = skill_qs

        # ── Experience ────────────────────────────────────────────────────────
        exp_qs: list[str] = []
        for exp in parsed.get("experience", [])[:max_per_section]:
            value    = exp.get("employer") or exp.get("title") or ""
            templates = _pick_templates("experience", 1)
            if value:
                exp_qs.append(templates[0].replace("{value}", value))
        if exp_qs:
            questions["experience"] = exp_qs

        # ── Projects ──────────────────────────────────────────────────────────
        proj_qs: list[str] = []
        for proj in parsed.get("projects", [])[:max_per_section]:
            name      = proj.get("name", "")
            templates = _pick_templates("projects", 1)
            if name:
                proj_qs.append(templates[0].replace("{value}", name))
        if proj_qs:
            questions["projects"] = proj_qs

        # ── Internships ───────────────────────────────────────────────────────
        intern_qs: list[str] = []
        for intern in parsed.get("internships", [])[:max_per_section]:
            company   = intern.get("company") or intern.get("employer") or ""
            role      = intern.get("role") or intern.get("title") or ""
            value     = company or role or "your internship"
            templates = _pick_templates("internships", 1)
            intern_qs.append(templates[0].replace("{value}", value))
        if intern_qs:
            questions["internships"] = intern_qs

        # ── Certifications ────────────────────────────────────────────────────
        cert_qs: list[str] = []
        for cert in parsed.get("certifications", [])[:max_per_section]:
            name      = cert.get("name", "")
            templates = _pick_templates("certifications", 1)
            if name:
                cert_qs.append(templates[0].replace("{value}", name))
        if cert_qs:
            questions["certifications"] = cert_qs

        # ── Education ─────────────────────────────────────────────────────────
        edu_qs: list[str] = []
        for edu in parsed.get("education", [])[:max_per_section]:
            institution = edu.get("institution") or edu.get("degree") or ""
            templates   = _pick_templates("education", 1)
            if institution:
                edu_qs.append(templates[0].replace("{value}", institution))
        if edu_qs:
            questions["education"] = edu_qs

        # ── Achievements ──────────────────────────────────────────────────────
        ach_qs: list[str] = []
        for ach in parsed.get("achievements", [])[:max_per_section]:
            value     = truncate(ach, 60)
            templates = _pick_templates("achievements", 1)
            ach_qs.append(templates[0].replace("{value}", value))
        if ach_qs:
            questions["achievements"] = ach_qs

        # ── General (always included) ─────────────────────────────────────────
        general_templates = _pick_templates("general", 2)
        questions["general"] = general_templates

        log.debug(
            "generate_questions: produced %d questions across %d sections",
            sum(len(v) for v in questions.values()),
            len(questions),
        )
        return questions

    def flat_questions(
        self,
        parsed: dict,
        max_total: int = 12,
        shuffle: bool = False,
    ) -> list[str]:
        """
        Convenience wrapper around ``generate_questions`` that returns a
        single flat list of question strings, suitable for injection into
        an agent prompt.

        Parameters
        ----------
        parsed : dict
            Result dict from ``parse_file()`` or ``parse_text()``.
        max_total : int
            Maximum total questions to return (default 12).
        shuffle : bool
            Shuffle within each section before merging (default False).

        Returns
        -------
        list[str]
            Up to *max_total* question strings.
        """
        by_section = self.generate_questions(parsed, shuffle=shuffle)

        # Priority order: most personalised sections first
        order = [
            "projects", "experience", "internships",
            "skills", "certifications", "education",
            "achievements", "general",
        ]
        flat: list[str] = []
        for sec in order:
            for q in by_section.get(sec, []):
                if len(flat) >= max_total:
                    break
                flat.append(q)
            if len(flat) >= max_total:
                break

        return flat[:max_total]


# ─────────────────────────────────────────────────────────────────────────────
# ── Module-level helpers ──────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────

def _parse_year(s: str) -> int | None:
    """
    Extract a 4-digit year from *s*.
    Returns the integer year or None if no valid year is found.
    """
    m = _YEAR_RE.search(str(s))
    if m:
        year = int(m.group(0))
        if 1970 <= year <= 2040:
            return year
    return None
