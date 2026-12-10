import re
import hashlib
import json
from pathlib import Path

METHODS = {"task_success", "trajectory", "arguments", "grounding", "context"}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    cases = []
    ids = set()
    for n, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            c = json.loads(line)
            for k in ("case_id", "description", "category", "reference_type"):
                if not isinstance(c[k], str) or not c[k].strip():
                    raise ValueError(k)
            for k in ("reference", "expected_behavior", "constraints"):
                if not isinstance(c[k], dict):
                    raise ValueError(k)
            for k in ("fixtures", "tags", "turns", "evaluation_methods"):
                if not isinstance(c[k], list):
                    raise ValueError(k)
            if not re.fullmatch(r"[A-Za-z0-9_-]+",c["case_id"]) or c["case_id"] in ids or not c["turns"] or set(c["evaluation_methods"]) - METHODS:
                raise ValueError("duplicate ID, empty turns or unknown method")
            if any(not isinstance(f,str) or Path(f).name!=f or f in (".","..") for f in c["fixtures"]):
                raise ValueError("invalid fixture")
            for t in c["turns"]:
                if not isinstance(t["query"], str) or not t["query"].strip():
                    raise ValueError("empty query")
                if not isinstance(t.get("expected_behavior", {}), dict):
                    raise ValueError("expected_behavior")
            ids.add(c["case_id"])
            cases.append(c)
        except (KeyError, ValueError, TypeError) as exc:
            raise ValueError(f"{path}:{n}: invalid case ({exc})") from exc
    if not cases:
        raise ValueError("empty dataset")
    return cases
