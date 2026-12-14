"""Small checkpointable cache for pure observations with local provenance."""
import json
import os
from pathlib import Path

from tools.path_utils import OUTPUT_ROOT, PROJECT_ROOT, resolve_video_path

CACHEABLE = {"get_video_info", "extract_frames", "extract_frame_at_timestamp",
             "search_video", "visual_question_answer"}


def fingerprint(path):
    stat = path.stat()
    return [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns]


def artifact_version(value):
    path = (PROJECT_ROOT / value).resolve()
    if path.is_relative_to(OUTPUT_ROOT) and path.is_file():
        return fingerprint(path)
    raise ValueError("Artifact is absent or outside the output directory")


def request_key(name, args, active):
    if name not in CACHEABLE or not isinstance(args, dict):
        return None
    try:
        source = resolve_video_path(args.get("video_path") or active)
        params = dict(args)
        if "video_path" in params:
            params["video_path"] = str(source)
        inputs = {}
        if name == "visual_question_answer":
            inputs = {p: artifact_version(p) for p in args["image_paths"]}
            inputs["model"] = os.getenv("VLM_MODEL", "")
        if name == "search_video":
            index = OUTPUT_ROOT / "indexes" / args["index_id"]
            inputs = {f: artifact_version(index / f) for f in ("metadata.json", "vectors.faiss")}
        return json.dumps([1, name, str(source), fingerprint(source), params, inputs], sort_keys=True)
    except (OSError, ValueError, TypeError, KeyError):
        return None


def cache_entry(name, result, content):
    if not result or result.get("error") or result.get("status") in {"partial", "error"}:
        return None
    if name == "get_video_info" and not result.get("video_path"):
        return None
    if name == "visual_question_answer" and not any(o.get("answer") for o in result.get("observations", [])):
        return None
    rows = result.get("frames", result.get("results", [result]))
    try:
        artifacts = {row["image_path"]: artifact_version(row["image_path"]) for row in rows if row.get("image_path")}
        if name.startswith("extract_") and not artifacts:
            return None
        return {"content":content, "artifacts":artifacts}
    except (TypeError, OSError, ValueError):
        return None


def valid(entry):
    try:
        return entry and all(artifact_version(p) == v for p, v in entry["artifacts"].items())
    except (OSError, ValueError):
        return False
