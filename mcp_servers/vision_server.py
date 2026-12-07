
from mcp.server.fastmcp import FastMCP

from tools.video_tools import (
    get_video_info as _get_video_info,
    extract_frames as _extract_frames,
    extract_frame_at_timestamp as _extract_frame_at_timestamp
)

from tools.vision_tools import (
    visual_question_answer as _visual_question_answer
)

from tools.detection_tools import (
    detect_objects as _detect_objects
)

from tools.tracking_tools import (
    track_objects as _track_objects
)

from tools.artifact_tools import (
    read_detection_details as _read_detection_details
)


mcp = FastMCP("Video Intelligence Tools")


@mcp.tool()
def get_video_info(video_path: str) -> dict:
    """获取指定视频的帧率、时长、总帧数和分辨率。"""

    return _get_video_info(video_path)


@mcp.tool()
def extract_frames(
    video_path: str,
    interval_seconds: float = 1.0,
    max_frames: int = 8
) -> dict:
    """按照指定时间间隔提取视频帧，返回路径和时间戳。"""

    return _extract_frames(
        video_path=video_path,
        interval_seconds=interval_seconds,
        max_frames=max_frames
    )


@mcp.tool()
def extract_frame_at_timestamp(
    video_path: str,
    timestamp_seconds: float
) -> dict:
    """提取指定时间戳的视频帧，用于某一时刻的视觉分析。"""

    return _extract_frame_at_timestamp(
        video_path=video_path,
        timestamp_seconds=timestamp_seconds
    )


@mcp.tool()
def visual_question_answer(
    image_paths: list[str],
    timestamps: list[float],
    question: str
) -> dict:
    """
    调用多模态大模型进行视觉问答。
    支持场景、颜色、形状和行为语义分析。
    单次最多分析8张图片。
    """

    return _visual_question_answer(
        image_paths=image_paths,
        timestamps=timestamps,
        question=question
    )


@mcp.tool()
def detect_objects(
    image_path: str,
    conf: float = 0.25,
    target_class: str = "all"
) -> dict:
    """
    使用YOLO进行单帧目标检测。
    返回目标数量、空间分布和详细结果文件。
    target_class使用英文COCO类别名称。
    """

    return _detect_objects(
        image_path=image_path,
        conf=conf,
        target_class=target_class
    )


@mcp.tool()
def track_objects(
    video_path: str,
    target_class: str = "all",
    max_seconds: float = 10.0,
    conf: float = 0.1
) -> dict:
    """
    使用YOLO和ByteTrack进行多目标跟踪。
    返回轨迹数量和运动信息。
    单次最多处理视频开头30秒。
    """

    return _track_objects(
        video_path=video_path,
        target_class=target_class,
        max_seconds=max_seconds,
        conf=conf
    )


@mcp.tool()
def read_detection_details(
    result_file: str,
    offset: int = 0,
    limit: int = 20
) -> dict:
    """分页读取目标检测结果中的边界框和置信度。"""

    return _read_detection_details(
        result_file=result_file,
        offset=offset,
        limit=limit
    )


if __name__ == "__main__":
    mcp.run(transport="stdio")
