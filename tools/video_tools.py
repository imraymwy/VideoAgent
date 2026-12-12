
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


def resolve_frame_range(fps, total_frames, start_seconds=0.0, end_seconds=None):
    """Resolve a half-open time range [start, end) on the frame/FPS timeline."""
    if not math.isfinite(fps) or fps <= 0 or total_frames < 1:
        raise ValueError("Invalid video FPS or frame count")
    duration = total_frames / fps
    end = duration if end_seconds is None else end_seconds
    if not all(isinstance(x, (int, float)) and not isinstance(x, bool)
               and math.isfinite(x) for x in (start_seconds, end)):
        raise ValueError("Invalid time range")
    # get_video_info publishes duration to two decimal places.
    if end > duration and end == round(duration, 2):
        end = duration
    if not 0 <= start_seconds < end <= duration + 1e-9:
        raise ValueError(f"Expected 0 <= start < end <= {duration:.6f}")
    end = min(end, duration)
    first = max(0, math.ceil(start_seconds * fps - 1e-9))
    stop = min(total_frames, math.ceil(end * fps - 1e-9))
    if first >= stop:
        raise ValueError("Requested range contains no frame timestamps")
    return first, stop, end


def plan_frame_indices(first, stop, fps, interval_seconds, max_frames, sampling_mode):
    if type(max_frames) is not int or not 1 <= max_frames <= 100:
        raise ValueError("max_frames must be an integer from 1 to 100")
    if not math.isfinite(interval_seconds) or interval_seconds <= 0:
        raise ValueError("interval_seconds must be positive and finite")
    if sampling_mode == "uniform":
        n = min(stop - first, max_frames)
        if n == 1:
            return [(first + stop - 1) // 2], False
        return [first + i * (stop - first - 1) // (n - 1)
                for i in range(n)], False
    if sampling_mode != "interval":
        raise ValueError("sampling_mode must be interval or uniform")
    step = max(1, round(fps * interval_seconds))
    candidates = range(first, stop, step)
    return list(candidates[:max_frames]), len(candidates) > max_frames


def extract_frames(
    video_path: str,
    interval_seconds: float = 1.0,
    max_frames: int = 20,
    start_seconds: float = 0.0,
    end_seconds: float | None = None,
    sampling_mode: str = "interval"
) -> dict:
    path = resolve_video_path(video_path)
    cap = cv2.VideoCapture(str(path))
    frames = []
    output_dir = OUTPUT_ROOT / "frames" / f"{path.stem}_{uuid4().hex[:8]}"
    try:
        if not cap.isOpened():
            raise RuntimeError("无法打开视频")
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        first, stop, end = resolve_frame_range(fps, total_frames, start_seconds, end_seconds)
        indices, truncated = plan_frame_indices(
            first, stop, fps, interval_seconds, max_frames, sampling_mode
        )
        output_dir.mkdir(parents=True, exist_ok=True)
        failed_indices = []
        for frame_index in indices:
            if not cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index):
                failed_indices.append(frame_index)
                continue
            success, frame = cap.read()
            if not success:
                failed_indices.append(frame_index)
                continue
            image_path = output_dir / f"frame_{frame_index:06d}.jpg"
            if not cv2.imwrite(str(image_path), frame):
                raise RuntimeError("图片保存失败")
            frames.append({
                "frame_index": frame_index,
                "timestamp_seconds": round(frame_index / fps, 3),
                "image_path": str(image_path.relative_to(PROJECT_ROOT))
            })
        if not frames:
            raise RuntimeError("No requested frames could be decoded")
        return {
            "video_path": str(path.relative_to(PROJECT_ROOT)),
            "fps": fps,
            "interval_seconds": interval_seconds,
            "sampling_mode": sampling_mode,
            "requested_start_seconds": start_seconds,
            "requested_end_seconds": end,
            "planned_count": len(indices),
            "extracted_count": len(frames),
            "truncated_by_limit": truncated,
            "sampling_complete": not failed_indices,
            "failed_frame_indices": failed_indices,
            "first_timestamp": frames[0]["timestamp_seconds"],
            "last_timestamp": frames[-1]["timestamp_seconds"],
            "frames": frames
        }
    finally:
        cap.release()
