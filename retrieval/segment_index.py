"""Persistent fixed-window video documents and segment-level rank fusion."""
import fcntl
import hashlib
import json
import math
import os
import re
import time
from contextlib import contextmanager

import faiss

from config.visual import MAX_CLIP_BYTES, MAX_CLIP_SECONDS, MAX_SIDE
from models.text_encoder import TextEncoder
from observability.resource_tracker import ResourceTracker
from retrieval.video_index import INDEX_ROOT, build_video_index
from tools.path_utils import OUTPUT_ROOT, PROJECT_ROOT, resolve_video_path
from tools.video_qa import video_question_answer
from tools.video_tools import extract_frames, get_video_info
from tools.vision_tools import visual_question_answer

ROOT = OUTPUT_ROOT / "segment_indexes"
SCHEMA = 1
PROMPT = ("Describe the visible scene, objects and observable movements in this interval in concise English. "
          "Do not infer identities, motives, causes or precise event times. State uncertainty.")
PROMPT_VERSION = "visual-description-v1"


def key(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def file_hash(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False))
    tmp.replace(path)


@contextmanager
def build_lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def caption(segment, path, calls):
    def invoke(mode, fn, *args):
        event = {"mode": mode}
        calls.append(event)
        started = time.monotonic()
        try:
            result = fn(*args)
            event.update(usage=result.get("usage"), status=result.get("status"), model=result.get("model"),
                         request_id=result.get("request_id"))
            return result
        except Exception as exc:
            event["error"] = type(exc).__name__
            raise
        finally:
            event["seconds"] = time.monotonic() - started

    start, end = segment["start_seconds"], segment["end_seconds"]
    if 2 <= end-start <= MAX_CLIP_SECONDS:
        try:
            r = invoke("native", video_question_answer, path, start, end, PROMPT)
            if r["status"] == "success":
                return r["evidence"]["observation"], [r["clip_path"]], r["model"], "native"
        except Exception:
            pass
    frames = extract_frames(path, max_frames=8, start_seconds=start, end_seconds=end, sampling_mode="uniform")["frames"]
    refs = [f["image_path"] for f in frames]
    r = invoke("multi_frame", visual_question_answer, refs, [f["timestamp_seconds"] for f in frames], PROMPT)
    if r["status"] != "success" or not r["visual_answer"]:
        raise ValueError("Incomplete fallback caption")
    return r["visual_answer"], refs, r["model"], "multi_frame"


def build_segment_index(video_path: str, window_seconds: float = 10, interval_seconds: float = 2,
                        max_frames: int = 300, mode: str = "hybrid", max_caption_segments: int = 8):
    if mode not in ("visual", "text", "hybrid") or not math.isfinite(window_seconds) or window_seconds <= 0:
        raise ValueError("Invalid segment configuration")
    if not 1 <= max_caption_segments <= 1000 or not 1 <= max_frames <= 600 or not math.isfinite(interval_seconds) or interval_seconds <= 0:
        raise ValueError("Invalid build budget")
    started = time.monotonic()
    source = resolve_video_path(video_path)
    rel = str(source.relative_to(PROJECT_ROOT))
    source_version = source.stat()
    identity = {"path": rel, "sha256": file_hash(source)}
    video_id = key(identity)
    info = get_video_info(rel)
    duration = info["frame_count"] / info["fps"]
    window_seconds = int(window_seconds) if float(window_seconds).is_integer() else window_seconds
    count = math.ceil(duration/window_seconds)
    if not 1 <= count <= 100000:
        raise ValueError("Invalid segment count")
    doc_config = dict(video_id=video_id, schema=SCHEMA, window=window_seconds,
                      model=os.getenv("VLM_MODEL", "qwen3-vl-plus"), prompt=[PROMPT_VERSION, key(PROMPT)],
                      limits=[MAX_SIDE, MAX_CLIP_BYTES, MAX_CLIP_SECONDS], fallback_frames=8)
    doc_id = key(doc_config)
    embed_config = [os.getenv("TOOL_EMBEDDING_MODEL", "text-embedding-v4"), int(os.getenv("TOOL_EMBEDDING_DIM", "512"))]
    visual_started = time.monotonic()
    visual = None
    if mode != "text":
        with build_lock(ROOT / "locks" / (video_id + ".lock")):
            visual = build_video_index(rel, interval_seconds, max_frames, source_digest=identity["sha256"])
    visual_seconds = time.monotonic() - visual_started if visual else None
    index_id = key([doc_id, embed_config, visual["index_id"] if visual else None, mode])
    folder = ROOT / doc_id
    folder.mkdir(parents=True, exist_ok=True)
    catalog = ROOT / (index_id + ".json")
    vector_path = None
    calls, failures = [], []
    embedding_error = None
    # A visual-only reader does not consume the document being captioned.
    # Publish its catalog without waiting for the text builder's model calls.
    lock = ROOT / "locks" / (index_id + ".lock") if mode == "visual" else folder / "build.lock"
    with build_lock(lock):
        segments = []
        pending = []
        for i in range(count):
            segment_id = f"{video_id}:{window_seconds!r}s:{i:06}"
            row = dict(video_id=video_id, segment_id=segment_id, start_seconds=i*window_seconds,
                       end_seconds=min(duration, (i+1)*window_seconds), caption=None, source_artifact_refs=[],
                       caption_model=None, observation_status="unobserved", index_version=SCHEMA)
            item = folder / f"{i}.json"
            if mode != "visual" and item.exists():
                cached = json.loads(item.read_text())
                if all((PROJECT_ROOT / ref).is_file() for ref in cached["source_artifact_refs"]):
                    row = {**cached, "segment_id": segment_id, "end_seconds": row["end_seconds"]}
            segments.append(row)
            if mode != "visual" and not row["caption"]:
                pending.append((row.get("failure_count", 0), i))
        # Visit untouched intervals before retrying persistent failures.
        for _, i in sorted(pending)[:max_caption_segments]:
            row = segments[i]
            item = folder / f"{i}.json"
            offset = len(calls)
            try:
                text, refs, model, method = caption(row, rel, calls)
                row.update(caption=text, source_artifact_refs=refs, caption_model=model,
                           observation_status="candidate", caption_method=method)
                row.pop("failure_count", None)
                row.pop("last_error", None)
            except Exception as exc:
                row.update(failure_count=row.get("failure_count", 0) + 1, last_error=type(exc).__name__)
                failures.append({"segment_id": row["segment_id"], "error": row["last_error"]})
            if source.stat().st_ctime_ns != source_version.st_ctime_ns:
                raise RuntimeError("Video changed during caption generation")
            save(item, row)
            with (folder / "caption_calls.jsonl").open("a") as journal:
                for call in calls[offset:]:
                    call["segment_id"] = row["segment_id"]
                    journal.write(json.dumps(call) + "\n")
        complete = mode == "visual" or all(row["caption"] for row in segments)
        embedding_started = time.monotonic()
        embedded = False
        embedding_usage = []
        # Bind the vector row order to the exact successful caption contents.
        if complete and mode != "visual":
            vector_path = folder / (key([embed_config, [r["caption"] for r in segments]]) + ".faiss")
        if complete and mode != "visual" and not vector_path.exists():
            try:
                encoder = TextEncoder()
                vectors = encoder.encode([r["caption"] for r in segments], usage_log=embedding_usage)
                index = faiss.IndexFlatIP(vectors.shape[1])
                index.add(vectors)
                tmp = vector_path.with_suffix(".tmp")
                faiss.write_index(index, str(tmp))
                tmp.replace(vector_path)
                embedded = True
            except Exception as exc:
                embedding_error = type(exc).__name__
                complete = False
        embedding_seconds = time.monotonic() - embedding_started if embedded or embedding_error else None
        if file_hash(source) != identity["sha256"]:
            raise RuntimeError("Video changed while building")
        hit = complete and catalog.exists() and not calls and not embedded and (not visual or visual["cache_hit"])
        if complete:
            save(catalog, dict(source=rel, identity=identity, config=doc_config, embedding=embed_config,
                               visual=visual["index_id"] if visual else None, mode=mode, segments=segments,
                               vector=str(vector_path.relative_to(ROOT)) if mode != "visual" else None))
    usage_events = [{"usage": ResourceTracker.normalize_usage(call.get("usage")),
                     "latency_seconds": call.get("seconds")} for call in calls]
    confirmed_responses = sum(bool(call.get("request_id") or call.get("usage")) for call in calls)
    return dict(index_id=index_id, status="success" if complete else "partial", cache_hit=bool(hit),
                visual_cache_hit=visual["cache_hit"] if visual else None, embedding_built=embedded,
                visual_build_seconds=visual_seconds, embedding_seconds=embedding_seconds,
                caption_responses_confirmed=confirmed_responses,
                caption_usage=ResourceTracker.aggregate_model_events(usage_events),
                embedding_usage=embedding_usage, embedding_error=embedding_error,
                caption_attempts=calls, failed_segments=failures,
                segment_count=count, caption_count=sum(bool(r["caption"]) for r in segments),
                seconds=time.monotonic()-started)


def search_segments(index_id: str, query: str, mode: str = "hybrid", top_k: int = 5):
    started = time.monotonic()
    if not re.fullmatch("[0-9a-f]{64}", index_id) or not query.strip() or top_k < 1:
        raise ValueError("Invalid segment search")
    data = json.loads((ROOT / (index_id+".json")).read_text())
    if mode not in ("visual", "text", "hybrid") or data["mode"] not in ("hybrid", mode):
        raise ValueError("Requested branch is unavailable")
    if file_hash(resolve_video_path(data["source"])) != data["identity"]["sha256"]:
        raise RuntimeError("Stale video index")
    segments = data["segments"]
    scores, refs, usage = {}, {}, []
    if mode != "text":
        from models.clip_encoder import get_clip_encoder
        folder = INDEX_ROOT / data["visual"]
        metadata = json.loads((folder / "metadata.json").read_text())
        idx = faiss.read_index(str(folder / "vectors.faiss"))
        if idx.ntotal != len(metadata["frames"]):
            raise RuntimeError("Incomplete visual index")
        values, ids = idx.search(get_clip_encoder().encode_text([query]), idx.ntotal)
        best = {}
        for value, j in zip(values[0], ids[0]):
            frame = metadata["frames"][int(j)]
            stamp = frame["frame_index"] / metadata["fps"]
            i = int(stamp / data["config"]["window"])
            if i < len(segments) and i not in best:
                best[i] = float(value)
                refs[i] = frame["image_path"]
        scores["visual"] = best
    if mode != "visual":
        encoder = TextEncoder()
        encoder.model, encoder.dimension = data["embedding"]
        idx = faiss.read_index(str(ROOT / data["vector"]))
        if idx.ntotal != len(segments):
            raise RuntimeError("Incomplete text index")
        values, ids = idx.search(encoder.encode([query], usage_log=usage), idx.ntotal)
        scores["text"] = {int(i): float(v) for i,v in zip(ids[0], values[0])}
    ranks = {}
    for branch, values in scores.items():
        for rank,i in enumerate(sorted(values, key=lambda i: (-values[i], i)), 1):
            ranks.setdefault(i, {})[branch] = rank
    def score(i):
        if mode == "hybrid":
            return sum(1/(60+r) for r in ranks[i].values())
        return scores[mode][i]
    result = []
    for rank,i in enumerate(sorted(ranks, key=lambda i: (-score(i), i))[:top_k], 1):
        row = segments[i]
        result.append({**row, "retrieval_source": list(ranks[i]), "branch_ranks": ranks[i],
                       "retrieval_rank": rank, "retrieval_score": score(i), "status": "candidate",
                       "artifact_refs": row["source_artifact_refs"] + ([refs[i]] if i in refs else [])})
    if any(not (PROJECT_ROOT / ref).is_file() for row in result for ref in row["artifact_refs"]):
        raise RuntimeError("Missing candidate artifact; rebuild the index")
    return dict(index_id=index_id, mode=mode, results=result, embedding_usage=usage, seconds=time.monotonic()-started)
