"""Bounded silent clips with a source-relative presentation timeline."""
import math
from fractions import Fraction
from uuid import uuid4

import av
from openai import APIStatusError

from config.visual import MAX_CLIP_BYTES, MAX_CLIP_SECONDS, MAX_SIDE
from models.vlm import VLMClient
from tools.path_utils import OUTPUT_ROOT, PROJECT_ROOT, resolve_video_path


def extract_video_clip(video_path: str, start_seconds: float, end_seconds: float) -> dict:
    if not (0 <= start_seconds < end_seconds and
            end_seconds - start_seconds <= MAX_CLIP_SECONDS and math.isfinite(end_seconds)):
        raise ValueError("Interval exceeds the clip budget or is invalid")
    source = resolve_video_path(video_path)
    root = OUTPUT_ROOT / "clips"
    root.mkdir(parents=True, exist_ok=True)
    path = root / (uuid4().hex + ".mp4")
    first = last = None
    try:
        with av.open(str(source)) as src, av.open(str(path), "w") as dst:
            stream = src.streams.video[0]
            origin = stream.start_time or 0
            if stream.duration is not None and end_seconds > float(stream.duration * stream.time_base) + 1e-6:
                raise ValueError("Interval exceeds the video duration")
            src.seek(origin + int(start_seconds / stream.time_base), stream=stream)
            encoder = dst.add_stream("libx264", rate=stream.average_rate or 25)
            scale = min(1, MAX_SIDE / max(stream.width, stream.height))
            encoder.width = max(2, int(stream.width * scale) // 2 * 2)
            encoder.height = max(2, int(stream.height * scale) // 2 * 2)
            encoder.pix_fmt = "yuv420p"
            encoder.time_base = Fraction(1, 90000)
            encoder.options = {"preset": "veryfast"}
            for frame in src.decode(stream):
                if frame.pts is None:
                    continue
                stamp = float((frame.pts - origin) * stream.time_base)
                if stamp < start_seconds:
                    continue
                if stamp >= end_seconds:
                    break
                if first is None:
                    first = stamp
                last = stamp
                frame = frame.reformat(encoder.width, encoder.height, format=encoder.pix_fmt)
                frame.time_base = encoder.time_base
                frame.pts = round((stamp - first) / encoder.time_base)
                for packet in encoder.encode(frame):
                    dst.mux(packet)
                if path.exists() and path.stat().st_size > MAX_CLIP_BYTES:
                    raise ValueError("Clip exceeds the byte budget")
            if first is None:
                raise ValueError("No decodable frames in interval")
            for packet in encoder.encode():
                dst.mux(packet)
        size = path.stat().st_size
        if size > MAX_CLIP_BYTES:
            raise ValueError("Clip exceeds the byte budget")
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return {"clip_path": path.relative_to(PROJECT_ROOT).as_posix(),
            "video_path": source.relative_to(PROJECT_ROOT).as_posix(),
            "source_start_seconds": first, "source_last_frame_seconds": last,
            "requested_end_seconds": end_seconds, "size_bytes": size}


def video_question_answer(video_path: str, start_seconds: float, end_seconds: float, question: str) -> dict:
    if not question.strip():
        raise ValueError("Missing question")
    clip = extract_video_clip(video_path, start_seconds, end_seconds)
    fallback = {"tools": ["extract_frames", "visual_question_answer"],
                "video_path": video_path, "start_seconds": start_seconds, "end_seconds": end_seconds}
    if end_seconds - start_seconds < 2:
        return {**clip, "status": "partial", "mode": "native_video_unavailable",
                "reason": "Video input requires at least two seconds", "fallback": fallback}
    try:
        result = VLMClient().analyze_clip(PROJECT_ROOT / clip["clip_path"], question)
    except APIStatusError as exc:
        if exc.status_code not in (400, 413, 415, 422):
            raise
        return {**clip, "status": "partial", "mode": "native_video_unavailable",
                "reason": "Provider rejected video input", "http_status": exc.status_code,
                "usage": {}, "request_id": exc.request_id, "fallback": fallback}
    record = result.pop("structured_answer") or {}
    answer = record.get("observation")
    supported = (record.get("status") == "observed" and isinstance(answer, str)
                 and bool(answer.strip()) and result["finish_reason"] == "stop")
    return {**clip, **result, "mode": "native_video", "status": "success" if supported else "partial",
            "evidence": {"artifact_path": clip["clip_path"], "observation": answer if isinstance(answer, str) else "",
                         "verification_status": "observed" if supported else "uncertain",
                         "source_interval_seconds": [clip["source_start_seconds"], clip["source_last_frame_seconds"]],
                         "scope": "whole supplied clip; exact event time unknown"}, "fallback": fallback}
