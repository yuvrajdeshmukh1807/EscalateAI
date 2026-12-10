"""Project paths are independent of the launch directory."""

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")


def _setting(key, default=""):
    value = os.getenv(key)
    if value is not None and value != "":
        return value
    try:
        import streamlit as st

        secret = st.secrets.get(key)
        if secret is not None and str(secret) != "":
            return str(secret)
    except Exception:
        pass
    return default


STATE = Path(os.environ.get("ESCALATEAI_STATE_DIR", ROOT / "runtime")).expanduser().resolve()
KB = ROOT / "kb"
SEED_ORDERS = ROOT / "data" / "orders.json"
MODEL = _setting("GEMINI_MODEL", "gemini-2.5-flash")


def api_key():
    key = _setting("GEMINI_API_KEY")
    if not key:
        raise KeyError("GEMINI_API_KEY")
    return key


def model_name():
    return _setting("GEMINI_MODEL", MODEL) or MODEL


def demo_mode():
    return _setting("ESCALATEAI_MODE", "auto").lower() == "demo" or not _setting("GEMINI_API_KEY")


def embedding_mode():
    value = _setting("ESCALATEAI_EMBEDDINGS", "auto").strip().lower()
    if value == "auto":
        return "local" if demo_mode() else "minilm"
    if value not in {"local", "minilm"}:
        raise ValueError("ESCALATEAI_EMBEDDINGS must be auto, local or minilm.")
    return value
