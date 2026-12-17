
import os
import re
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
        def normalized(name):
            return re.sub(r"[ _]+", "_", name.casefold())

        matches = [p.resolve() for p in resolved.parent.iterdir()
                   if normalized(p.name) == normalized(resolved.name)
                   and p.resolve().is_relative_to(VIDEO_ROOT) and p.is_file()] if resolved.parent.is_dir() else []
        if len(matches) != 1:
            raise FileNotFoundError(f"需要唯一匹配的视频文件：{path.name}")
        resolved = matches[0]

    return resolved
