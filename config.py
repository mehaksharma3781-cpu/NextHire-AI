"""
NextHire AI — Centralised Configuration
========================================
All application settings are read **once** from environment variables
(loaded by python-dotenv before this module is imported) and exposed
as typed constants.  Downstream modules import from here — never from
os.getenv() directly — so there is a single source of truth.
"""

from __future__ import annotations   # Python 3.9 — enables list[str] etc.

import os
import secrets
from pathlib import Path

# ── Base directory ─────────────────────────────────────────────────────────────
BASE_DIR: Path = Path(__file__).resolve().parent

# ─────────────────────────────────────────────────────────────────────────────
# IBM watsonx.ai
# ─────────────────────────────────────────────────────────────────────────────

#: IBM Cloud API key (IAM authentication)
IBM_API_KEY: str = os.getenv("IBM_API_KEY", "")

#: watsonx.ai project ID
IBM_PROJECT_ID: str = os.getenv("IBM_PROJECT_ID", "")

#: Regional REST endpoint for watsonx.ai
IBM_WATSONX_URL: str = os.getenv(
    "IBM_WATSONX_URL", "https://us-south.ml.cloud.ibm.com"
)

# ─────────────────────────────────────────────────────────────────────────────
# Granite model parameters
# ─────────────────────────────────────────────────────────────────────────────

#: Fully-qualified model ID in the watsonx model registry
GRANITE_MODEL_ID: str = os.getenv(
    "GRANITE_MODEL_ID", "ibm/granite-3-3-8b-instruct"
)

#: Maximum tokens the model may generate per call
GRANITE_MAX_NEW_TOKENS: int = int(os.getenv("GRANITE_MAX_NEW_TOKENS", 1024))

#: Sampling temperature — higher = more creative, lower = more deterministic
GRANITE_TEMPERATURE: float = float(os.getenv("GRANITE_TEMPERATURE", 0.7))

#: Nucleus sampling probability mass
GRANITE_TOP_P: float = float(os.getenv("GRANITE_TOP_P", 0.95))

#: Top-K candidates to sample from at each step
GRANITE_TOP_K: int = int(os.getenv("GRANITE_TOP_K", 50))

#: Penalise token repetition (1.0 = no penalty)
GRANITE_REPETITION_PENALTY: float = float(
    os.getenv("GRANITE_REPETITION_PENALTY", 1.1)
)

# ─────────────────────────────────────────────────────────────────────────────
# Flask / server
# ─────────────────────────────────────────────────────────────────────────────

#: Secret key for Flask session signing — falls back to a random value so the
#: app always starts, but sessions will not survive a restart without a fixed key.
FLASK_SECRET_KEY: str = os.getenv(
    "FLASK_SECRET_KEY", secrets.token_hex(32)
)

FLASK_ENV: str = os.getenv("FLASK_ENV", "development")
FLASK_DEBUG: bool = os.getenv("FLASK_DEBUG", "True").lower() == "true"

# ─────────────────────────────────────────────────────────────────────────────
# File uploads
# ─────────────────────────────────────────────────────────────────────────────

UPLOAD_FOLDER: Path = BASE_DIR / os.getenv("UPLOAD_FOLDER", "uploads")
MAX_UPLOAD_SIZE_MB: int = int(os.getenv("MAX_UPLOAD_SIZE_MB", 5))
MAX_CONTENT_LENGTH: int = MAX_UPLOAD_SIZE_MB * 1024 * 1024
ALLOWED_EXTENSIONS: frozenset = frozenset(
    os.getenv("ALLOWED_EXTENSIONS", "pdf,txt").split(",")
)

# ─────────────────────────────────────────────────────────────────────────────
# Session
# ─────────────────────────────────────────────────────────────────────────────

SESSION_LIFETIME_MINUTES: int = int(os.getenv("SESSION_LIFETIME_MINUTES", 120))

# ─────────────────────────────────────────────────────────────────────────────
# Logging
# ─────────────────────────────────────────────────────────────────────────────

LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO").upper()
LOG_FILE: Path = BASE_DIR / os.getenv("LOG_FILE", "logs/nexthire.log")

# ─────────────────────────────────────────────────────────────────────────────
# Application metadata
# ─────────────────────────────────────────────────────────────────────────────

APP_NAME: str = os.getenv("APP_NAME", "NextHire AI")
APP_VERSION: str = os.getenv("APP_VERSION", "1.0.0")

# ─────────────────────────────────────────────────────────────────────────────
# Startup validation — warn loudly if critical keys are missing
# ─────────────────────────────────────────────────────────────────────────────

def validate() -> list[str]:
    """
    Return a list of human-readable warnings for missing/default credentials.
    Called once at application start-up; warnings are logged but do NOT crash
    the server so the app can still run in demo / offline mode.
    """
    warnings: list[str] = []
    if not IBM_API_KEY:
        warnings.append(
            "IBM_API_KEY is not set — watsonx.ai calls will fail. "
            "Set it in your .env file."
        )
    if not IBM_PROJECT_ID:
        warnings.append(
            "IBM_PROJECT_ID is not set — watsonx.ai calls will fail. "
            "Set it in your .env file."
        )
    if FLASK_SECRET_KEY == secrets.token_hex(32):
        warnings.append(
            "FLASK_SECRET_KEY is using a random fallback — sessions will "
            "not persist across restarts. Set a fixed key in your .env file."
        )
    return warnings
