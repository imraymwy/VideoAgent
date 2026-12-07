
import json
import time

from langchain_core.tools import tool

from tools.video_tools import (
    get_video_info as _get_video_info,
    extract_frames as _extract_frames
)


def execute_with_logging(name, func, **kwargs):

    start = time.perf_counter()

    print(f"\n[Tool Call] {name}")
    print(f"[Arguments] {kwargs}")

    try:

        result = func(**kwargs)

    except Exception as exc:

        result = {
            "error": str(exc),
            "error_type": type(exc).__name__
        }

    elapsed = time.perf_counter() - start

    print(f"[Observation] {result}")
    print(f"[Tool Latency] {elapsed:.3f}s")

    return json.dumps(
        result,
        ensure_ascii=False
    )


@tool
def get_video_info(video_path: str) -> str:
    """
    获取视频的基本信息，包括帧率、分辨率、
    总帧数和视频时长。
    支持文件名或视频路径。
    """

    return execute_with_logging(
        "get_video_info",
        _get_video_info,
        video_path=video_path
    )


@tool
def extract_frames(
    video_path: str,
    interval_seconds: float = 1.0,
    max_frames: int = 20
) -> str:
    """
    按照指定时间间隔提取视频帧并保存。
    返回图片路径、帧索引和时间戳。
    该工具不具备图像理解和目标检测能力。

    Args:
        video_path: 视频文件名或路径。
        interval_seconds: 抽帧间隔，单位秒。
        max_frames: 最大抽帧数量，范围1到100。
    """

    return execute_with_logging(
        "extract_frames",
        _extract_frames,
        video_path=video_path,
        interval_seconds=interval_seconds,
        max_frames=max_frames
    )


TOOLS = [
    get_video_info,
    extract_frames
]
