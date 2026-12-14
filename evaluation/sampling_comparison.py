"""Offline sampling comparison. Reference timestamps enter only arm D."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from retrieval.video_index import build_video_index
from tools.path_utils import PROJECT_ROOT
from tools.video_tools import FrameSampler, extract_frame_at_timestamp, get_video_info


def run(args):
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    info = get_video_info(args.video)
    duration = info["frame_count"] / info["fps"]
    log = []

    def call(fn, **kwargs):
        start = perf_counter()
        record = dict(operation=fn.__name__, arguments=kwargs)
        try:
            record["result"] = fn(**kwargs)
            return record["result"]
        except Exception as exc:
            record["error"] = str(exc)
            raise
        finally:
            record["seconds"] = perf_counter() - start
            log.append(record)
            (out / "calls.json").write_text(json.dumps(log, ensure_ascii=False, indent=2))

    def extract(mode, count, **kwargs):
        return call(FrameSampler.extract, video_path=args.video, sampling_mode=mode,
                    max_frames=count, **kwargs)["frames"]

    index = None
    for arm in "ABCD":
        if arm == "D" and args.manual is None:
            (out / "D.json").write_text(json.dumps({"status": "missing human labels"}))
            continue
        if arm == "B":
            index = call(build_video_index, video_path=args.video, sampling_mode="uniform",
                         max_frames=args.candidates)
            build_seconds = log[-1]["seconds"]
        start = perf_counter()
        if arm == "A":
            frames = extract("uniform", args.frames)
        elif arm in "BC":
            count = args.frames if arm == "B" else max(1, args.frames // 2)
            try:
                frames = call(FrameSampler.semantic, index_id=index["index_id"], queries=args.query,
                              top_k=count, diversity=0.35 if arm == "C" else 0)["results"][:]
            except (RuntimeError, OSError):
                if arm == "B":
                    (out / "B.json").write_text(json.dumps({"status": "retrieval failed"}))
                    continue
                frames = []
            if arm == "C" and frames:
                frames += extract("local_dense", 1, center_seconds=frames[0]["timestamp_seconds"],
                                  exclude_frame_indices=[f["frame_index"] for f in frames])
            if arm == "C" and len(frames) < args.frames:
                frames += extract("change_aware", args.frames - len(frames),
                                  exclude_frame_indices=[f["frame_index"] for f in frames])
        else:
            times = json.loads(args.manual.read_text())
            if len(times) != args.frames:
                raise ValueError("Manual selection must match the frame budget")
            frames = [call(extract_frame_at_timestamp, video_path=args.video,
                           timestamp_seconds=t) for t in times]
        frames = sorted(frames, key=lambda f: f["timestamp_seconds"])
        vqa = None
        if args.vqa:
            from tools.vision_tools import visual_question_answer
            vqa = call(visual_question_answer, image_paths=[f["image_path"] for f in frames],
                       timestamps=[f["timestamp_seconds"] for f in frames], question=args.question)
        elapsed = perf_counter() - start
        bins = set()
        thumbs = []
        fingerprints = set()
        redundant = 0
        for f in frames:
            bins.add(min(args.frames - 1, int(f["timestamp_seconds"] / duration * args.frames)))
            path = PROJECT_ROOT / f["image_path"]
            fingerprints.add(hashlib.sha256(path.read_bytes()).digest())
            thumb = cv2.resize(cv2.imread(str(path)), (48, 32), interpolation=cv2.INTER_AREA)
            redundant += any(np.mean(cv2.absdiff(thumb, other)) < 8 for other in thumbs)
            thumbs.append(thumb)
        metrics = dict(frames=frames, time_bin_coverage=len(bins)/args.frames,
                       visual_redundancy=redundant/len(frames) if frames else None,
                       duplicate_ratio=1-len(fingerprints)/len(frames) if frames else None,
                       vqa_calls=int(args.vqa), usage=vqa["usage"] if vqa else {"total_tokens": 0},
                       evidence_coverage=None, accuracy=None, seconds=elapsed,
                       cold_seconds=elapsed + (build_seconds if arm in "BC" else 0))
        (out / f"{arm}.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("video")
    p.add_argument("output", type=Path)
    p.add_argument("--frames", type=int, choices=range(3, 9), default=6)
    p.add_argument("--candidates", type=int, default=24)
    p.add_argument("--query", action="append", required=True)
    p.add_argument("--manual", type=Path, help="Independent human-selected timestamps (JSON list)")
    p.add_argument("--vqa", action="store_true")
    p.add_argument("--question", default="Describe the visible changes in chronological order.")
    args = p.parse_args()
    if not args.frames <= args.candidates <= 100:
        p.error("candidate budget must be between frame budget and 100")
    run(args)
