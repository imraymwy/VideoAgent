
import cv2
import math
from uuid import uuid4

from tools.path_utils import (
    resolve_video_path,
    PROJECT_ROOT,
    OUTPUT_ROOT
)


def get_video_info(video_path: str) -> dict:

    path = resolve_video_path(video_path)

    cap = cv2.VideoCapture(str(path))

    try:
        if not cap.isOpened():
            raise RuntimeError("无法打开视频")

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
            "video_path": str(
                path.relative_to(PROJECT_ROOT)
            ),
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


def extract_frame_at_timestamp(
    video_path: str,
    timestamp_seconds: float
) -> dict:

    if not math.isfinite(timestamp_seconds):
        raise ValueError("无效时间戳")

    if timestamp_seconds < 0:
        raise ValueError("时间戳不能小于0")

    path = resolve_video_path(video_path)

    cap = cv2.VideoCapture(str(path))

    try:

        if not cap.isOpened():
            raise RuntimeError("无法打开视频")

        fps = cap.get(cv2.CAP_PROP_FPS)

        total_frames = int(
            cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        if not math.isfinite(fps) or fps <= 0:
            raise RuntimeError("无效视频帧率")

        duration = total_frames / fps

        if timestamp_seconds >= duration:
            raise ValueError(
                f"时间戳超出视频范围，"
                f"视频时长为{duration:.3f}秒"
            )

        frame_index = min(
            round(timestamp_seconds * fps),
            total_frames - 1
        )

        cap.set(
            cv2.CAP_PROP_POS_FRAMES,
            frame_index
        )

        success, frame = cap.read()

        if not success:
            raise RuntimeError("指定帧读取失败")

        output_dir = (
            OUTPUT_ROOT / "frames" /
            f"{path.stem}_{uuid4().hex[:8]}"
        )

        output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        image_path = output_dir / (
            f"frame_{frame_index:06d}.jpg"
        )

        if not cv2.imwrite(str(image_path), frame):
            raise RuntimeError("图片保存失败")

        return {
            "video_path": str(
                path.relative_to(PROJECT_ROOT)
            ),
            "requested_timestamp": timestamp_seconds,
            "timestamp_seconds": round(
                frame_index / fps, 3
            ),
            "frame_index": frame_index,
            "image_path": str(
                image_path.relative_to(PROJECT_ROOT)
            )
        }

    finally:
        cap.release()


def extract_frames(
    video_path: str,
    interval_seconds: float = 1.0,
    max_frames: int = 20
) -> dict:

    if not math.isfinite(interval_seconds):
        raise ValueError("时间间隔必须为有限数值")

    if interval_seconds <= 0:
        raise ValueError("时间间隔必须大于0")

    if not isinstance(max_frames, int):
        raise ValueError("max_frames必须为整数")

    if not 1 <= max_frames <= 100:
        raise ValueError("抽帧数量必须在1到100之间")

    path = resolve_video_path(video_path)

    cap = cv2.VideoCapture(str(path))

    frames = []

    output_dir = (
        OUTPUT_ROOT / "frames" /
        f"{path.stem}_{uuid4().hex[:8]}"
    )

    try:
        if not cap.isOpened():
            raise RuntimeError("无法打开视频")

        fps = cap.get(cv2.CAP_PROP_FPS)

        total_frames = int(
            cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        if not math.isfinite(fps) or fps <= 0:
            raise RuntimeError("无法获取有效帧率")

        frame_step = max(
            1, round(fps * interval_seconds)
        )

        output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        for frame_index in range(
            0, total_frames, frame_step
        ):

            if len(frames) >= max_frames:
                break

            cap.set(
                cv2.CAP_PROP_POS_FRAMES,
                frame_index
            )

            success, frame = cap.read()

            if not success:
                break

            filename = (
                f"frame_{frame_index:06d}.jpg"
            )

            image_path = output_dir / filename

            if not cv2.imwrite(
                str(image_path), frame
            ):
                raise RuntimeError("图片保存失败")

            frames.append({
                "frame_index": frame_index,
                "timestamp_seconds": round(
                    frame_index / fps, 3
                ),
                "image_path": str(
                    image_path.relative_to(PROJECT_ROOT)
                )
            })

        return {
            "video_path": str(
                path.relative_to(PROJECT_ROOT)
            ),
            "interval_seconds": interval_seconds,
            "extracted_count": len(frames),
            "frames": frames
        }

    finally:
        cap.release()
