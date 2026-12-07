
import os
import json
import math
from collections import Counter
from uuid import uuid4

import cv2
from ultralytics import YOLO

from tools.path_utils import (
    resolve_video_path,
    PROJECT_ROOT,
    OUTPUT_ROOT
)


def track_objects(
    video_path: str,
    target_class: str = "all",
    max_seconds: float = 10.0,
    conf: float = 0.1
) -> dict:

    if not math.isfinite(max_seconds):
        raise ValueError("无效的视频分析时长")

    if not 0 < max_seconds <= 30:
        raise ValueError("单次最多分析30秒视频")

    if not 0 < conf <= 1:
        raise ValueError("无效的置信度")

    path = resolve_video_path(video_path)

    weights = PROJECT_ROOT / os.getenv(
        "YOLO_MODEL", "weights/yolo11n.pt"
    )

    device = os.getenv("YOLO_DEVICE", "cpu")

    # 每个跟踪任务使用独立模型实例，
    # 避免不同视频之间的Tracker状态污染
    model = YOLO(str(weights))

    if target_class != "all":
        if target_class not in model.names.values():
            raise ValueError("不支持该目标类别")

    cap = cv2.VideoCapture(str(path))

    tracks = {}

    frame_index = 0

    try:

        if not cap.isOpened():
            raise RuntimeError("无法打开视频")

        fps = cap.get(cv2.CAP_PROP_FPS)

        if not math.isfinite(fps) or fps <= 0:
            raise RuntimeError("无法获取有效帧率")

        max_frames = int(fps * max_seconds)

        if max_frames < 1:
            raise ValueError("分析时长不足一帧")

        while frame_index < max_frames:

            success, frame = cap.read()

            if not success:
                break

            result = model.track(
                frame,
                persist=True,
                tracker="bytetrack.yaml",
                conf=conf,
                device=device,
                verbose=False
            )[0]

            boxes = result.boxes

            if boxes is not None and boxes.id is not None:

                for box in boxes:

                    track_id = int(box.id.item())

                    class_id = int(box.cls.item())

                    class_name = result.names[class_id]

                    if track_id not in tracks:

                        tracks[track_id] = {
                            "track_id": track_id,
                            "class_votes": Counter(),
                            "first_seen": round(
                                frame_index / fps, 3
                            ),
                            "last_seen": 0,
                            "trajectory": []
                        }

                    track = tracks[track_id]

                    track["class_votes"][class_name] += 1

                    x1, y1, x2, y2 = [
                        float(x)
                        for x in box.xyxy[0].tolist()
                    ]

                    center_x = (x1 + x2) / 2

                    center_y = (y1 + y2) / 2

                    track["last_seen"] = round(
                        frame_index / fps, 3
                    )

                    track["trajectory"].append({
                        "timestamp": round(
                            frame_index / fps, 3
                        ),
                        "x": round(center_x, 2),
                        "y": round(center_y, 2)
                    })

            frame_index += 1

    finally:
        cap.release()

    selected_tracks = []

    for track in tracks.values():

        track["class"] = (
            track.pop("class_votes")
            .most_common(1)[0][0]
        )

        if target_class == "all" or (
            track["class"] == target_class
        ):
            selected_tracks.append(track)

    class_counts = dict(Counter(
        track["class"]
        for track in selected_tracks
    ))

    output_dir = OUTPUT_ROOT / "tracks"

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = output_dir / (
        f"{path.stem}_{uuid4().hex[:8]}.json"
    )

    # 完整轨迹保存到本地
    with output_path.open("w", encoding="utf-8") as f:

        json.dump(
            selected_tracks,
            f,
            ensure_ascii=False,
            indent=2
        )

    # 只向LLM返回摘要，控制上下文大小
    summaries = []

    for track in selected_tracks[:30]:

        trajectory = track["trajectory"]

        summaries.append({
            "track_id": track["track_id"],
            "class": track["class"],
            "first_seen": track["first_seen"],
            "last_seen": track["last_seen"],
            "start_position": trajectory[0],
            "end_position": trajectory[-1]
        })

    return {
        "video_path": str(
            path.relative_to(PROJECT_ROOT)
        ),
        "analyzed_frames": frame_index,
        "analyzed_seconds": round(
            frame_index / fps, 3
        ),
        "unique_track_count": len(selected_tracks),
        "class_counts": class_counts,
        "track_summaries": summaries,
        "summaries_truncated": len(selected_tracks) > 30,
        "full_trajectory_file": str(
            output_path.relative_to(PROJECT_ROOT)
        )
    }
