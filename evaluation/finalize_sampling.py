"""Measure one density or VQA case per process. Keep offline probes outside Agent code."""
import argparse
import json
import resource
import time
from pathlib import Path

from tools.video_tools import extract_frames

VIDEO = "big_buck_bunny.mp4"
TARGETS = Path(__file__).resolve().parents[1] / "tests/gt/retrieval_target_human.json"


def measure(directory, budget):
    from retrieval.video_index import build_video_index, search_video
    import cv2
    import torch
    start = time.monotonic()
    result = build_video_index(VIDEO, max_frames=budget)
    built = time.monotonic()
    reuse = build_video_index(VIDEO, max_frames=budget)
    warm = time.monotonic()
    report = dict(index=result, seconds=built-start, reuse_seconds=warm-built,
                  reused=reuse["cache_hit"] and reuse["index_id"] == result["index_id"])
    rows = []
    for target in json.loads(TARGETS.read_text())["targets"]:
        query = target["query"]
        t = time.monotonic()
        hits = search_video(result["index_id"], query, top_k=6)["results"]
        elapsed = time.monotonic()-t
        thumbs = []
        redundant = 0
        for hit in hits:
            thumb = cv2.resize(cv2.imread(hit["image_path"]), (48, 32), interpolation=cv2.INTER_AREA)
            redundant += any(cv2.absdiff(other, thumb).mean() < 8 for other in thumbs)
            thumbs.append(thumb)
        rows.append(dict(**target, results=hits, seconds=elapsed,
                         hit_at_6=any(target["start_seconds"] <= h["timestamp_seconds"] <=
                                      target["end_seconds"] for h in hits),
                         redundancy=redundant/len(hits)))
    report.update(searches=rows, peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  torch_gpu_peak_bytes=torch.cuda.max_memory_allocated())
    (directory / f"density-{budget}.json").write_text(json.dumps(report, indent=2))


def verify(directory):
    info = json.loads((directory / "density-18.json").read_text())
    hits = info["searches"][-1]["results"]
    cases = dict(single=hits[:1], joint=hits[:3],
                 interval=extract_frames(VIDEO, start_seconds=480, end_seconds=505,
                                         sampling_mode="uniform", max_frames=3)["frames"],
                 dense=extract_frames(VIDEO, sampling_mode="local_dense", max_frames=3,
                                      center_seconds=hits[0]["timestamp_seconds"],
                                      exclude_frame_indices=[hits[0]["frame_index"]])["frames"])
    for name, frames in cases.items():
        record = ask_frames(frames, "For each image say whether written credits are visible, "
                                    "and describe the background.")
        (directory / f"vqa-sdk-{name}.json").write_text(json.dumps(record, indent=2, ensure_ascii=False))


def ask_frames(frames, question):
    from tools.vision_tools import visual_question_answer
    from openai.resources.chat.completions import Completions
    from unittest.mock import patch
    original = Completions.create
    payload = []

    def traced(client, **kwargs):
        content = kwargs["messages"][-1]["content"]
        payload.extend(x["text"] if x["type"] == "text" else x["type"] for x in content)
        return original(client, **kwargs)

    frames = sorted(frames, key=lambda f: f["frame_index"])
    start = time.monotonic()
    with patch.object(Completions, "create", traced):
        response = visual_question_answer([f["image_path"] for f in frames],
            [f["timestamp_seconds"] for f in frames],
            question)
    return dict(frames=frames, sdk_payload=payload, response=response, seconds=time.monotonic()-start)


def verify_density(directory, budget):
    density = json.loads((directory / f"density-{budget}.json").read_text())
    record = ask_frames(density["searches"][-1]["results"],
                        "For each image, is written credit text visible? Begin each answer with Yes or No.")
    (directory / f"vqa-density-{budget}.json").write_text(json.dumps(record, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("operation", choices=["18", "100", "300", "600", "vqa"])
    parser.add_argument("--verify-density", action="store_true")
    args = parser.parse_args()
    args.directory.mkdir(exist_ok=True, parents=True)
    if args.verify_density:
        verify_density(args.directory, int(args.operation))
    elif args.operation == "vqa":
        verify(args.directory)
    else:
        measure(args.directory, int(args.operation))
