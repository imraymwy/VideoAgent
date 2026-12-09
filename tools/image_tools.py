
import math
from pathlib import Path
from uuid import uuid4

import cv2

from tools.path_utils import (
    PROJECT_ROOT,
    OUTPUT_ROOT
)


FRAME_ROOT = (
    OUTPUT_ROOT / "frames"
).resolve()

CROP_ROOT = (
    OUTPUT_ROOT / "crops"
).resolve()

ALLOWED_IMAGE_ROOTS = (
    FRAME_ROOT,
    CROP_ROOT
)

MAX_IMAGE_SIZE = 5 * 1024 * 1024


def resolve_image_path(
    image_path: str
) -> Path:

    path = Path(image_path)

    if not path.is_absolute():
        path = PROJECT_ROOT / path

    path = path.resolve()

    if not any(
        path.is_relative_to(root)
        for root in ALLOWED_IMAGE_ROOTS
    ):
        raise ValueError(
            "图片不在允许访问的目录中"
        )

    if not path.is_file():
        raise FileNotFoundError(
            f"图片不存在: {image_path}"
        )

    if path.suffix.lower() not in {
        ".jpg", ".jpeg"
    }:
        raise ValueError(
            "当前仅支持JPEG图片"
        )

    if path.stat().st_size > MAX_IMAGE_SIZE:
        raise ValueError(
            "单张图片不能超过5MB"
        )

    return path


def crop_image(
    image_path: str,
    bbox: list[float],
    padding: int = 0
) -> dict:

    """
    Crop a rectangular region from an image
    using pixel coordinates [x1, y1, x2, y2].
    """

    if (
        not isinstance(bbox, (list, tuple))
        or len(bbox) != 4
    ):
        raise ValueError(
            "bbox必须包含4个坐标"
        )

    for value in bbox:

        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise ValueError(
                "bbox必须包含有限数值"
            )

    if (
        type(padding) is not int
        or padding < 0
        or padding > 512
    ):
        raise ValueError(
            "padding必须为0至512之间的整数"
        )

    x1, y1, x2, y2 = bbox

    if x2 <= x1 or y2 <= y1:
        raise ValueError(
            "bbox必须满足x2>x1且y2>y1"
        )

    source_path = resolve_image_path(
        image_path
    )

    image = cv2.imread(
        str(source_path)
    )

    if image is None:
        raise ValueError(
            "无法读取输入图片"
        )

    height, width = image.shape[:2]

    # 原始边界框必须与图片存在有效交集。
    if (
        x2 <= 0
        or y2 <= 0
        or x1 >= width
        or y1 >= height
    ):
        raise ValueError(
            "bbox完全位于图片范围之外"
        )

    # 向外取整，保留完整目标区域。
    left = max(
        0,
        math.floor(x1) - padding
    )

    top = max(
        0,
        math.floor(y1) - padding
    )

    right = min(
        width,
        math.ceil(x2) + padding
    )

    bottom = min(
        height,
        math.ceil(y2) + padding
    )

    if right <= left or bottom <= top:
        raise ValueError(
            "裁剪区域为空"
        )

    cropped = image[
        top:bottom,
        left:right
    ]

    CROP_ROOT.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = CROP_ROOT / (
        f"{source_path.stem}_"
        f"{uuid4().hex[:12]}.jpg"
    )

    success = cv2.imwrite(
        str(output_path),
        cropped,
        [
            cv2.IMWRITE_JPEG_QUALITY,
            95
        ]
    )

    if not success:
        raise RuntimeError(
            "裁剪图片保存失败"
        )

    crop_height, crop_width = (
        cropped.shape[:2]
    )

    return {
        "status": "success",

        "source_image_path": (
            source_path.relative_to(
                PROJECT_ROOT.resolve()
            ).as_posix()
        ),

        "cropped_image_path": (
            output_path.relative_to(
                PROJECT_ROOT.resolve()
            ).as_posix()
        ),

        "requested_bbox": [
            float(value)
            for value in bbox
        ],

        "actual_bbox": [
            left,
            top,
            right,
            bottom
        ],

        "padding": padding,

        "source_size": {
            "width": width,
            "height": height
        },

        "crop_size": {
            "width": crop_width,
            "height": crop_height
        }
    }
