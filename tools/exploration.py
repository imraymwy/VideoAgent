"""Bounded, task-scoped exploration operations for the existing controller."""
import json
import math
import os
import re
import time
from fractions import Fraction
from uuid import uuid4

import av

from config.visual import MAX_SIDE
from retrieval.segment_index import build_lock, file_hash, key, save
from tools.path_utils import OUTPUT_ROOT, PROJECT_ROOT, resolve_video_path
from memory.video import VideoMemory
from tools.video_qa import video_question_answer
from tools.video_tools import plan_frame_indices
from tools.vision_tools import visual_question_answer

ROOT = OUTPUT_ROOT / "exploration"
PROMPT = ("Assess whether the supplied visual evidence supports this target: {query}. "
          "Begin each answer (for video, the observation) with exactly one label followed by | "
          "and a brief visual reason: relevant, rejected, or uncertain. Reject only for the "
          "visible sample. For ambiguous motion or missing detail choose uncertain.")


def subdivisions(start, end, count):
    if not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end and 1 <= count <= 128):
        raise ValueError("Invalid subdivision")
    edges = [start + (end-start)*i/count for i in range(count)] + [end]
    return list(zip(edges, edges[1:]))


def merge_candidates(video_id, branches):
    merged = {}
    for branch in branches:
        for row in branch["results"]:
            if row["video_id"] != video_id:
                raise ValueError("Candidate belongs to another video")
            interval = row["start_seconds"], row["end_seconds"]
            item = merged.setdefault(interval, dict(start_seconds=interval[0], end_seconds=interval[1], sources=[]))
            item["sources"].append(dict(mode=branch["mode"], rank=row["retrieval_rank"],
                                        score=row["retrieval_score"], branch_ranks=row["branch_ranks"],
                                        index_id=branch["index_id"], segment_id=row["segment_id"]))
    return list(merged.values())


def identity(path):
    return key(dict(path=str(path.relative_to(PROJECT_ROOT)), sha256=file_hash(path)))


def begin(video_path, query, branches, max_frames, max_calls):
    if not query.strip() or not (1 <= max_frames <= 600 and 1 <= max_calls <= 100):
        raise ValueError("Invalid query or budget")
    path = resolve_video_path(video_path)
    video_id = identity(path)
    task = uuid4().hex
    ROOT.mkdir(parents=True, exist_ok=True)
    state = dict(task_id=task, video_id=video_id, video_path=str(path.relative_to(PROJECT_ROOT)), query=query,
                 candidate_intervals=merge_candidates(video_id, branches), explored_intervals=[],
                 relevant_intervals=[], rejected_intervals=[], uncertain_intervals=[], evidence_refs=[],
                 sampled_frames=0, visual_calls=0, elapsed_seconds=0, max_frames=max_frames, max_calls=max_calls)
    save(ROOT / (task+".json"), state)
    return state


def sample_pts(path, start, end, interval, limit, video_id):
    """Seek on the PTS timeline and select a nearby decoded frame inside each window."""
    if not math.isfinite(interval) or interval <= 0 or not 1 <= limit <= 8:
        raise ValueError("Invalid frame budget")
    subdivisions(start, end, 1)
    cache = OUTPUT_ROOT / "frames" / ("pts_" + video_id)
    cache.mkdir(parents=True, exist_ok=True)
    rows = []
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        base = stream.time_base
        origin = stream.start_time or 0
        if stream.duration is not None:
            end = min(end, float(stream.duration * base))
        if end <= start:
            return []
        first, stop = math.ceil(Fraction(str(start))/base), math.ceil(Fraction(str(end))/base)
        if first >= stop:
            return []
        targets, _ = plan_frame_indices(first, stop, 1/float(base), interval, limit, "budget_full")
        for target in targets:
            container.seek(origin + target, stream=stream)
            selected = None
            for frame in container.decode(stream):
                if frame.pts is None:
                    continue
                tick = frame.pts - origin
                if tick >= stop:
                    break
                if tick < first:
                    continue
                if selected is None or abs(tick-target) < abs(selected.pts-origin-target):
                    selected = frame
                if tick >= target:
                    break
            if selected is None:
                continue
            pts = selected.pts - origin
            if rows and pts == rows[-1]["pts"]:
                continue
            dest = cache / f"{pts}.jpg"
            if not dest.exists():
                temp = dest.with_name(uuid4().hex+".jpg")
                selected.to_image().save(temp)
                temp.replace(dest)
            rows.append(dict(pts=pts, timestamp_seconds=float(pts*base), image_path=str(dest.relative_to(PROJECT_ROOT))))
    return rows


def label(answer):
    value, sep, reason = (answer or "").partition("|")
    value = value.strip().lower()
    return value if sep and reason.strip() and value in ("relevant", "rejected") else "uncertain"


def reserve_call(dest, state, config):
    # Persist before dispatch so a killed worker cannot silently repeat a billed call.
    state["visual_calls"] += 1
    state["pending_observation"] = config
    save(dest, state)


def observe(task_id, start, end, interval=1., frames=4, mode="frames", refine=False, reuse=False):
    if not re.fullmatch("[0-9a-f]{32}", task_id) or mode not in ("frames","native"):
        raise ValueError("Invalid observation")
    subdivisions(start, end, 1)
    with build_lock(ROOT / (task_id+".lock")):
        dest = ROOT / (task_id+".json")
        state = json.loads(dest.read_text())
        if state.get("pending_observation"):
            return dict(status="partial", reason="Interrupted observation; provider outcome unknown", state=state)
        path = resolve_video_path(state["video_path"])
        if identity(path) != state["video_id"]:
            raise ValueError("Source video changed")
        config = dict(start=start, end=end, interval=interval, frames=frames, mode=mode,
                      model=os.getenv("VLM_MODEL","qwen3-vl-plus"), max_side=MAX_SIDE)
        for row in state["explored_intervals"]:
            if row["config"] == config:
                return dict(cached=True, observation=row, state=state)
        if refine:
            for candidate in state["candidate_intervals"]:
                bounds = [candidate["start_seconds"],candidate["end_seconds"]]
                if bounds not in [r["bounds"] for r in state["explored_intervals"]]:
                    raise ValueError("Verify remaining candidates first")
            if not any(a <= start < end <= b for a,b in state["relevant_intervals"]):
                raise ValueError("Refinement needs a relevant parent")
        memory = VideoMemory(ROOT.parent)
        started_lookup = time.monotonic()
        match_args = (state["video_id"], task_id, "observe_interval", state["query"],
                      [start,end], config["model"], config)
        eid = memory.lookup(*match_args) if reuse else None
        state["memory_lookup_seconds"] = state.get("memory_lookup_seconds", 0) + time.monotonic()-started_lookup
        if eid:
            record = memory.read(state["video_id"], eid)
            previous = memory.artifact(state["video_id"], record["raw_ref"])
            if all((PROJECT_ROOT / ref).is_file() for ref in record["artifact_refs"]):
                row = dict(previous["row"], evidence_id=eid, reused=True, usage=None, seconds=0)
                state["explored_intervals"].append(row)
                state["relevant_intervals"].append([start,end])
                state["evidence_refs"].extend(record["artifact_refs"])
                state["avoided_visual_calls"] = state.get("avoided_visual_calls",0)+1
                save(dest,state)
                return dict(cached=True, status="success", observation=row, state=state, evidence_id=eid)
        if reuse:
            state["memory_misses"] = state.get("memory_misses",0)+1
        if state["visual_calls"] >= state["max_calls"] or (
            mode == "frames" and frames > state["max_frames"] - state["sampled_frames"]
        ):
            return dict(status="partial", reason="Observation budget exhausted", state=state)
        started = time.monotonic()
        result, evidence = {}, []
        samples = []
        row = dict(config=config, bounds=[start,end])
        try:
            question = PROMPT.format(query=state["query"])
            if mode == "frames":
                samples = sample_pts(path,start,end,interval,frames,state["video_id"])
                if samples:
                    state["sampled_frames"] += len(samples)
                    reserve_call(dest, state, config)
                    result = visual_question_answer([s["image_path"] for s in samples],
                                                    [s["timestamp_seconds"] for s in samples],question)
                    for obs in result["observations"]:
                        verdict = label(obs["answer"]) if obs["status"] == "answered" else "uncertain"
                        evidence.append(dict(**obs, verdict=verdict))
            else:
                reserve_call(dest, state, config)
                result = video_question_answer(str(path),start,end,question)
                if result.get("evidence"):
                    obs = result["evidence"]
                    evidence.append(dict(**obs, verdict=label(obs["observation"]) if result["status"]=="success" else "uncertain"))
        except Exception as exc:
            row["error_type"] = type(exc).__name__
        verdicts = [item["verdict"] for item in evidence]
        verdict = "uncertain"
        if "relevant" in verdicts:
            verdict = "relevant"
        elif verdicts and all(v=="rejected" for v in verdicts) and result.get("status")=="success":
            verdict = "rejected"
        state.pop("pending_observation", None)
        row.update(model=result.get("model", config["model"]), verdict=verdict, samples=samples, evidence=evidence, usage=result.get("usage"),
                   request_id=result.get("request_id"), seconds=time.monotonic()-started)
        media = [s["image_path"] for s in samples]
        if result.get("clip_path"):
            media.append(result["clip_path"])
        status = "error" if row.get("error_type") else {"relevant":"observed"}.get(verdict,verdict)
        eid = memory.put(*match_args, status, evidence, media, {"row":row,"response":result})
        row["evidence_id"] = eid
        state["explored_intervals"].append(row)
        state[verdict+"_intervals"].append([start,end])
        state["evidence_refs"].extend(item.get("image_path") or item.get("artifact_path") for item in evidence)
        state["elapsed_seconds"] += row["seconds"]
        save(dest,state)
        response = dict(cached=False, status="partial" if verdict == "uncertain" else "success",
                        observation=row, state=state)
        if result.get("usage"):
            response.update(usage=result["usage"], model=row["model"], request_id=row["request_id"],
                            model_latency_seconds=result.get("model_latency_seconds"),
                            evidence=evidence, image_paths=[s["image_path"] for s in samples])
        return response
