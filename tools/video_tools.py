
from pathlib import Path

import cv2


VIDEO_ROOT = (
    Path(__file__).resolve().parents[1] / "data/videos"
).resolve()


def get_video_info(video_path: str) -> dict:
    """
    获取视频基本信息。
    """

    path = Path(video_path).resolve()

    if not path.is_relative_to(VIDEO_ROOT):
        return {"error": "视频路径不在允许的目录中"}

    if not path.is_file():
        return {"error": "视频文件不存在"}

    cap = cv2.VideoCapture(str(path))

    try:
        if not cap.isOpened():
            return {"error": "无法打开视频"}

        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(
            cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        width = int(
            cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        )

        height = int(
            cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        )

        return {
            "video_path": video_path,
            "fps": fps,
            "frame_count": frame_count,
            "width": width,
            "height": height,
            "duration_seconds": (
                round(frame_count / fps, 2)
                if fps > 0 else None
            )
        }

    finally:
        cap.release()
