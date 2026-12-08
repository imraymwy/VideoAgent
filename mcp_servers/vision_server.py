
from mcp.server.fastmcp import FastMCP
from typing import Annotated
from pydantic import Field
mcp = FastMCP("Video Intelligence Tools")


@mcp.tool()
def get_video_info(video_path: str) -> dict:
    """获取指定视频的帧率、时长、总帧数和分辨率。"""

    from tools.video_tools import get_video_info as _get_video_info

    return _get_video_info(video_path)


@mcp.tool()
def extract_frames(
    video_path: str,
    interval_seconds: float = 1.0,
    max_frames: int = 8
) -> dict:
    """按照指定时间间隔提取视频帧，返回路径和时间戳。"""

    from tools.video_tools import extract_frames as _extract_frames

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

    from tools.video_tools import (
        extract_frame_at_timestamp as _extract_frame_at_timestamp
    )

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

    from tools.vision_tools import (
        visual_question_answer as _visual_question_answer
    )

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

    from tools.detection_tools import detect_objects as _detect_objects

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

    from tools.tracking_tools import track_objects as _track_objects

    return _track_objects(
        video_path=video_path,
        target_class=target_class,
        max_seconds=max_seconds,
        conf=conf
    )



@mcp.tool()
def read_detection_details(
    result_file: Annotated[
        str,
        Field(
            description="已有检测结果JSON文件路径"
        )
    ],
    offset: Annotated[
        int,
        Field(
            ge=0,
            description="分页起始位置"
        )
    ] = 0,
    limit: Annotated[
        int,
        Field(
            ge=1,
            le=50,
            description="单页读取数量，最大50"
        )
    ] = 20
) -> dict:
    """
    读取已有检测结果的详细边界框及置信度。

    bbox格式为[x1, y1, x2, y2]。

    如果has_more为true，继续分页读取，
    直到获取用户需要的全部结果。
    """

    from tools.artifact_tools import (
        read_detection_details as _read_detection_details
    )

    return _read_detection_details(
        result_file=result_file,
        offset=offset,
        limit=limit
    )



@mcp.tool()
def build_video_index(
    video_path: str,
    interval_seconds: float = 1.0,
    max_frames: int = 100
) -> dict:
    """
    使用CLIP和FAISS为视频构建多模态向量索引。

    适用于后续文本到视频帧的语义检索。
    返回index_id，可用于多次检索。
    单次最多索引100帧。
    """

    from retrieval.video_index import build_video_index as _build_video_index

    return _build_video_index(
        video_path=video_path,
        interval_seconds=interval_seconds,
        max_frames=max_frames
    )


@mcp.tool()
def search_video(
    index_id: str,
    query: str,
    top_k: int = 5
) -> dict:
    """
    根据自然语言语义检索相关视频帧。

    query应使用简洁的英文视觉描述。
    例如a red car或people walking。

    返回相似度、图片路径和时间戳。
    检索结果只是候选视觉证据，
    必须进一步验证才能确认目标存在。
    """

    from retrieval.video_index import search_video as _search_video

    return _search_video(
        index_id=index_id,
        query=query,
        top_k=top_k
    )


if __name__ == "__main__":
    mcp.run(transport="stdio")
