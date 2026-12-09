"""Project paths are independent of the launch directory."""

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")
STATE = Path(os.environ.get("ESCALATEAI_STATE_DIR", ROOT / "runtime")).expanduser().resolve()
KB = ROOT / "kb"
SEED_ORDERS = ROOT / "data" / "orders.json"
MODEL = os.environ.get("GEMINI_MODEL") or "gemini-3.8-flash"


def demo_mode():
    return os.getenv("ESCALATEAI_MODE", "auto").lower() == "demo" or not os.getenv("GEMINI_API_KEY")


def embedding_mode():
    value = os.getenv("ESCALATEAI_EMBEDDINGS", "auto").strip().lower()
    if value == "auto":
        return "local" if demo_mode() else "minilm"
    if value not in {"local", "minilm"}:
        raise ValueError("ESCALATEAI_EMBEDDINGS must be auto, local or minilm.")
    return value
