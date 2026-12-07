
import json
import time
from tools.vision_tools import (
    visual_question_answer as _visual_question_answer
)
from tools.detection_tools import (
    detect_objects as _detect_objects
)

from tools.tracking_tools import (
    track_objects as _track_objects
)
from langchain_core.tools import tool

from tools.video_tools import (
    get_video_info as _get_video_info,
    extract_frames as _extract_frames
)
from tools.video_tools import (
    extract_frame_at_timestamp as _extract_frame_at_timestamp
)

from tools.artifact_tools import (
    read_detection_details as _read_detection_details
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
def visual_question_answer(
    image_paths: list[str],
    timestamps: list[float],
    question: str
) -> str:
    """
    使用多模态大模型分析视频帧的视觉内容。

    支持物体识别、颜色分析、场景理解、
    位置变化分析、跨帧视觉问答。

    必须先使用extract_frames获得真实图片路径
    和对应时间戳，不得凭空生成图片路径。

    单次最多分析8张图片。

    Args:
        image_paths: 已提取的视频帧图片路径列表。
        timestamps: 每张图片对应的时间戳列表。
        question: 需要视觉模型回答的问题。
    """

    return execute_with_logging(
        "visual_question_answer",
        _visual_question_answer,
        image_paths=image_paths,
        timestamps=timestamps,
        question=question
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


@tool
def detect_objects(
    image_path: str,
    conf: float = 0.25,
    target_class: str = "all"
) -> str:
    """
    使用YOLO检测图片中的物体。

    返回目标类别、数量、置信度、
    精确边界框坐标和可视化图片路径。

    必须使用extract_frames返回的真实图片路径。

    支持COCO预训练类别。
    不支持行为理解或跨帧目标去重。

    Args:
        image_path: 已提取的视频帧路径。
        conf: 检测置信度阈值。
        target_class: 英文COCO类别名称，
            如car、person、truck，all代表全部类别。
    """

    return execute_with_logging(
        "detect_objects",
        _detect_objects,
        image_path=image_path,
        conf=conf,
        target_class=target_class
    )


@tool
def track_objects(
    video_path: str,
    target_class: str = "all",
    max_seconds: float = 10.0,
    conf: float = 0.1
) -> str:
    """
    使用YOLO和ByteTrack进行视频多目标跟踪。

    支持跨帧目标关联、Track ID去重、
    目标数量估计、位置变化及轨迹分析。

    从视频起始位置连续分析指定时长。
    不需要提前调用extract_frames。

    Args:
        video_path: 视频文件名或路径。
        target_class: 英文COCO类别，
            如car、person、truck或all。
        max_seconds: 分析时长，最多30秒。
        conf: 检测置信度阈值。
    """

    return execute_with_logging(
        "track_objects",
        _track_objects,
        video_path=video_path,
        target_class=target_class,
        max_seconds=max_seconds,
        conf=conf
    )

@tool
def extract_frame_at_timestamp(
    video_path: str,
    timestamp_seconds: float
) -> str:
    """
    提取视频指定时间戳对应的单帧图像。

    当用户要求分析第几秒、某一时刻的目标数量、
    目标位置或视觉内容时，优先使用此工具。

    Args:
        video_path: 视频文件名或路径。
        timestamp_seconds: 指定时间，单位秒。
    """

    return execute_with_logging(
        "extract_frame_at_timestamp",
        _extract_frame_at_timestamp,
        video_path=video_path,
        timestamp_seconds=timestamp_seconds
    )


@tool
def read_detection_details(
    result_file: str,
    offset: int = 0,
    limit: int = 20
) -> str:
    """
    按需读取目标检测的详细结果。

    当用户明确需要每个目标的边界框、
    置信度等详细信息时使用。

    只需要数量和空间分布时不需要调用。

    Args:
        result_file: 目标检测返回的JSON文件路径。
        offset: 读取起始位置。
        limit: 最大读取数量。
    """

    return execute_with_logging(
        "read_detection_details",
        _read_detection_details,
        result_file=result_file,
        offset=offset,
        limit=limit
    )


TOOLS = [
    get_video_info,
    extract_frames,
    visual_question_answer,
    detect_objects,
    track_objects,
    extract_frame_at_timestamp,
    read_detection_details
]
