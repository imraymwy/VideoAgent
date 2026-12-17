"""Task-local candidate recovery and bounded VQA dispatch."""
import asyncio
import os
import shlex
from pathlib import Path
from uuid import uuid4

from langchain_core.messages import HumanMessage, ToolMessage

from agent.state_manager import parse_tool_result
from tools.path_utils import PROJECT_ROOT, VQA_BATCH_SIZE


def verified_inputs(messages):
    frames = {}
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            break
        if not isinstance(message, ToolMessage) or message.status == "error":
            continue
        result = parse_tool_result(message.content) or {}
        if message.name == "search_video":
            rows = result.get("results", [])
        elif message.name == "retrieve_video_frames":
            for row in result.get("candidates", []):
                if row.get("image_path") and row.get("seconds") is not None:
                    frames.setdefault(row["image_path"], row["seconds"])
            continue
        elif message.name == "extract_frames":
            rows = result.get("frames", [])
        elif message.name == "extract_frame_at_timestamp":
            rows = [result]
        else:
            continue
        for row in rows:
            if row.get("image_path") and row.get("timestamp_seconds") is not None:
                frames.setdefault(row["image_path"], row["timestamp_seconds"])
    return frames


def prepare_calls(calls, frames, output_root):
    prepared = []
    for call in calls:
        if call["name"] != "visual_question_answer":
            prepared.append(call)
            continue
        args = dict(call["args"])
        paths = args.get("image_paths")
        if paths is None and isinstance(args.get("image_path"), str):
            paths = [args.pop("image_path")]
        times = args.get("timestamps")
        if not isinstance(paths, list) or not paths or not all(isinstance(p, str) for p in paths):
            prepared.append(call)
            continue
        resolved = []
        for i, path in enumerate(paths):
            stamp = times[i] if isinstance(times, list) and i < len(times) else None
            equivalents = [p for p, t in frames.items() if Path(p).name == Path(path).name
                           and (stamp is None or t == stamp)
                           and (PROJECT_ROOT / p).resolve().is_relative_to(output_root / "frames")]
            if len(equivalents) == 1:
                path = equivalents[0]
            resolved.append(path)
        if all(p in frames for p in resolved):
            times = [frames[p] for p in resolved]
        if not isinstance(times, list) or len(times) != len(resolved):
            prepared.append(call)
            continue
        for start in range(0, len(resolved), VQA_BATCH_SIZE):
            batch = dict(args, image_paths=resolved[start:start+VQA_BATCH_SIZE],
                         timestamps=times[start:start+VQA_BATCH_SIZE])
            prepared.append({**call, "id": call["id"] if start == 0 else uuid4().hex, "args": batch})
    return prepared


async def approved_paths(paths, frames, output_root, deadline_seconds):
    """An operator may explicitly stage one JPEG. Never open the denied source."""
    result = []
    roots = [(output_root / kind).resolve() for kind in ("frames", "crops")]
    loop = asyncio.get_running_loop()
    deadline = loop.time() + deadline_seconds
    for path in paths:
        if not isinstance(path, str):
            raise ValueError("image_paths requires strings returned by frame tools")
        source = (PROJECT_ROOT / path).resolve()
        allowed = any(source.is_relative_to(root) for root in roots)
        if allowed and (not source.exists() or os.access(source, os.R_OK)):
            result.append(path)
            continue
        if path not in frames:
            raise ValueError("Unrecognized image path. Use exact image_path and timestamp_seconds returned by search_video or frame extraction.")
        token = uuid4().hex
        stage = roots[0] / "approved" / token
        stage.mkdir(parents=True, mode=0o700)
        target = stage / "approved.jpg"
        deny = stage / "deny"
        print(f"[需要人工授权] 仅当允许将以下图片发送给配置的视觉模型时，"
              f"请在另一终端执行 cp -- {shlex.quote(str(source))} {shlex.quote(str(stage / 'upload.tmp'))}"
              f" && mv -- {shlex.quote(str(stage / 'upload.tmp'))} {shlex.quote(str(target))}；"
              f"拒绝请执行 touch {shlex.quote(str(deny))}", flush=True)
        while not deny.exists() and loop.time() < deadline:
            if target.is_file() and not target.is_symlink() and target.resolve().is_relative_to(roots[0]):
                result.append(str(target))
                break
            await asyncio.sleep(min(0.5, max(0, deadline-loop.time())))
        else:
            raise PermissionError(f"未获人工授权读取 {path}（拒绝或等待超时）")
    return result
