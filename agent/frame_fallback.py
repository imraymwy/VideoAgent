"""Handle a single unavailable video timestamp using task-local frame evidence."""
import re
from uuid import uuid4

from langchain_core.messages import AIMessage, HumanMessage

from agent.state_manager import parse_tool_result
from agent.task_control import REFERENCE


def frame_request(query):
    query = REFERENCE.sub("", query).strip()
    return re.fullmatch(
        r"(?:请(?:问|描述|查看)?\s*)?(?:这个视频|视频)?\s*第?\s*(\d+(?:\.\d+)?)\s*秒"
        r"(?:钟)?(?:处|时)?(?:的)?(?:画面|场景|截图)(?:中)?(?:是什么|有什么|是什么样的|内容)?[？?。！!\s]*",
        query,
    )


def fallback_frame_step(state):
    """Format a single out-of-range frame request from versioned tool evidence."""
    request = frame_request(state.get("current_query", ""))
    if not request:
        return None
    record = state.get("video_records", {}).get(state.get("active_video"), {})
    metadata = record.get("metadata", {})
    fps, count = metadata.get("fps"), metadata.get("frame_count")
    if not (fps and fps > 0 and count and count > 0 and state.get("resource_version")
            and record.get("metadata_version") == state["resource_version"]):
        last = state["messages"][-1]
        result = parse_tool_result(last.content) or {}
        if (getattr(last, "name", None) == "extract_frame_at_timestamp"
                and "时间戳超出视频范围" in str(result.get("error", last.content))
                and state.get("active_video") and "get_video_info" in state.get("selected_tool_names", [])):
            for message in reversed(state["messages"]):
                if isinstance(message, HumanMessage):
                    break
                if any(c["name"] == "get_video_info" for c in getattr(message, "tool_calls", [])):
                    return None
            call = {"id": uuid4().hex, "name": "get_video_info", "args": {"video_path": state["active_video"]}}
            return {"messages": [AIMessage(content="", tool_calls=[call])], "completion_status": "running"}
        return None
    seconds = float(request[1])
    duration = count / fps
    if seconds < duration:
        return None
    answer = f"视频时长约 {duration:.2f} 秒，第 {seconds:g} 秒超出视频范围。"
    frames = {(frame.get("image_path"), frame.get("timestamp_seconds")) for frame in record.get("frames", [])
              if frame.get("image_path") and frame.get("frame_index") == count - 1}
    evidence = state.get("evidence_bank", {})
    frames.intersection_update((row.get("path"), row.get("seconds")) for row in evidence.values()
                               if row.get("tool") == "extract_frame_at_timestamp")
    for key, row in evidence.items():
        path = row.get("source_path") or row.get("path")
        stamp = row.get("seconds")
        if (row.get("tool") == "visual_question_answer" and row.get("status") == "answered"
                and row.get("observation") and (path, stamp) in frames and stamp is not None):
            return {"messages":[AIMessage(content=f"{answer}\n最后一帧（{stamp:g} 秒，[{key}]）的观察：{row['observation']}")],
                    "completion_status":"completed"}

    if frames:
        path, stamp = sorted(frames)[0]
        name = "visual_question_answer"
        args = {"image_paths":[path], "timestamps":[stamp], "question":"请仅描述这张图中可见的内容。"}
    else:
        name = "extract_frame_at_timestamp"
        args = {"video_path":state["active_video"], "timestamp_seconds":(count - 1) / fps}

    for message in reversed(state["messages"]):
        if isinstance(message, HumanMessage):
            break
        for call in getattr(message, "tool_calls", []):
            if call["name"] == name and call["args"] == args:
                return {"messages":[AIMessage(content=answer + "未取得最后一帧的有效视觉观察。")],
                        "completion_status":"partially_completed"}
    if name in state.get("selected_tool_names", []):
        call = {"id":uuid4().hex, "name":name, "args":args}
        return {"messages":[AIMessage(content="", tool_calls=[call])], "completion_status":"running"}
    return None
