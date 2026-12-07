
from pathlib import Path

from models.vlm import VLMClient
from tools.path_utils import PROJECT_ROOT, OUTPUT_ROOT


MAX_IMAGES = 8

FRAME_ROOT = (
    OUTPUT_ROOT / "frames"
).resolve()


def visual_question_answer(
    image_paths: list[str],
    timestamps: list[float],
    question: str
) -> dict:
    """
    对提取的视频帧进行多模态视觉理解。
    """

    if not image_paths:
        raise ValueError("图片列表不能为空")

    if len(image_paths) > MAX_IMAGES:
        raise ValueError(
            f"单次最多分析 {MAX_IMAGES} 张图片"
        )

    if len(image_paths) != len(timestamps):
        raise ValueError(
            "图片数量和时间戳数量必须一致"
        )

    images = []

    for image_path, timestamp in zip(
        image_paths, timestamps
    ):

        path = Path(image_path)

        if not path.is_absolute():
            path = PROJECT_ROOT / path

        path = path.resolve()

        if not path.is_relative_to(FRAME_ROOT):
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

        if path.stat().st_size > 5 * 1024 * 1024:
            raise ValueError(
                "单张图片不能超过5MB"
            )

        images.append({
            "image_path": str(path),
            "timestamp_seconds": timestamp
        })

    vlm = VLMClient()

    result = vlm.analyze(
        images=images,
        question=question
    )

    return {
        "analyzed_count": len(images),
        "timestamps": timestamps,
        "question": question,
        "visual_answer": result["answer"],
        "model": result["model"],
        "usage": result["usage"]
    }
