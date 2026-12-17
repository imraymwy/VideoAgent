"""Local visual input budgets; provider limits can be lower."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[1] / ".env", override=False)

MAX_SIDE = int(os.getenv("VQA_MAX_SIDE", "960"))
MAX_CLIP_SECONDS = float(os.getenv("VQA_MAX_CLIP_SECONDS", "30"))
MAX_CLIP_BYTES = int(os.getenv("VQA_MAX_CLIP_BYTES", "6500000"))

if not (32 <= MAX_SIDE <= 4096 and 2 <= MAX_CLIP_SECONDS <= 3600 and
        1024 <= MAX_CLIP_BYTES <= 7400000):
    raise ValueError("Invalid visual input budget")
