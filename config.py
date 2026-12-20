"""Shared project configuration: single source of truth for the Gemini model ID."""
import os
import sys
from dotenv import load_dotenv

load_dotenv()

MODEL_NAME = "gemini-3.5-flash-lite"


def require_config() -> tuple[str, str]:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "paste_your_key_here":
        sys.exit("ERROR: Set GEMINI_API_KEY in your .env file first.")
    if not MODEL_NAME:
        sys.exit("ERROR: Set MODEL_NAME in config.py.")
    return api_key, MODEL_NAME