
import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

VQA_BATCH_SIZE = 8

VIDEO_ROOT = (PROJECT_ROOT / "data/videos").resolve()

OUTPUT_ROOT = (PROJECT_ROOT / os.getenv("VIDEOAGENT_OUTPUT_DIR", "outputs")).resolve()


def resolve_video_path(video_path: str) -> Path:

    path = Path(video_path)

    if path.is_absolute():
        resolved = path.resolve()

    elif path.parts[:2] == ("data", "videos"):
        resolved = (PROJECT_ROOT / path).resolve()

    else:
        resolved = (VIDEO_ROOT / path).resolve()

    if not resolved.is_relative_to(VIDEO_ROOT):
        raise ValueError("视频路径不在允许的目录中")

    if not resolved.is_file():
        raise FileNotFoundError("视频文件不存在")

    return resolved
