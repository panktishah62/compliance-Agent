import os
from pathlib import Path

from dotenv import load_dotenv

# Resolve env files next to this package, not the shell CWD (fixes missing key when
# running `python …/agent.py` from elsewhere). `load_dotenv` does not override
# variables already set in the environment.
_BASE_DIR = Path(__file__).resolve().parent
load_dotenv(_BASE_DIR / ".env")
load_dotenv(_BASE_DIR / ".env.example")


def _gemini_api_key() -> str | None:
    for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        value = os.getenv(name)
        if value and value.strip():
            return value.strip()
    return None


GEMINI_API_KEY = _gemini_api_key()
GEMINI_MODEL = "gemini-2.0-flash"

CHUNK_SIZE = 3
CHUNK_OVERLAP = 1
LLM_TEMPERATURE = 0.1
LLM_MAX_RETRIES = 3
LLM_RETRY_DELAY = 2

JARO_WINKLER_THRESHOLD = 0.88
