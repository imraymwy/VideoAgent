
import json

from tools.path_utils import (
    PROJECT_ROOT,
    OUTPUT_ROOT
)


def read_detection_details(
    result_file: str,
    offset: int = 0,
    limit: int = 20
) -> dict:

    if offset < 0:
        raise ValueError("offset不能小于0")

    if not 1 <= limit <= 50:
        raise ValueError("单次最多读取50个目标")

    path = (PROJECT_ROOT / result_file).resolve()

    root = (OUTPUT_ROOT / "detections").resolve()

    if not path.is_relative_to(root):
        raise ValueError("非法结果文件路径")

    if path.suffix != ".json":
        raise ValueError("只支持JSON结果文件")

    if not path.is_file():
        raise FileNotFoundError("检测结果文件不存在")

    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    detections = data["detections"]

    return {
        "total_objects": len(detections),
        "offset": offset,
        "returned_count": len(
            detections[offset:offset + limit]
        ),
        "detections": detections[
            offset:offset + limit
        ],
        "has_more": (
            offset + limit < len(detections)
        )
    }
