
from pathlib import Path
from collections import Counter
from uuid import uuid4

import cv2

from models.detector import get_detector
from tools.path_utils import PROJECT_ROOT, OUTPUT_ROOT


FRAME_ROOT = (OUTPUT_ROOT / "frames").resolve()


def detect_objects(
    image_path: str,
    conf: float = 0.25,
    target_class: str = "all"
) -> dict:

    if not 0 < conf <= 1:
        raise ValueError("置信度必须在0到1之间")

    path = (PROJECT_ROOT / image_path).resolve()

    if not path.is_relative_to(FRAME_ROOT):
        raise ValueError("图片路径不在允许目录内")

    if not path.is_file():
        raise FileNotFoundError("图片不存在")

    detector = get_detector()

    class_names = set(detector.model.names.values())

    if target_class != "all" and target_class not in class_names:
        raise ValueError("不支持该目标类别")

    result = detector.detect(
        image_path=path,
        conf=conf
    )

    detections = []

    canvas = result.orig_img.copy()

    for box in result.boxes:

        class_id = int(box.cls.item())

        class_name = result.names[class_id]

        if target_class != "all":
            if class_name != target_class:
                continue

        coordinates = [
            round(float(x), 2)
            for x in box.xyxy[0].tolist()
        ]

        confidence = round(
            float(box.conf.item()), 4
        )

        detections.append({
            "class": class_name,
            "confidence": confidence,
            "bbox": coordinates
        })

        x1, y1, x2, y2 = map(int, coordinates)

        cv2.rectangle(
            canvas, (x1, y1), (x2, y2),
            (0, 255, 0), 2
        )

        cv2.putText(
            canvas,
            f"{class_name} {confidence:.2f}",
            (x1, max(20, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5, (0, 255, 0), 2
        )

    class_counts = dict(Counter(
        item["class"]
        for item in detections
    ))

    output_dir = OUTPUT_ROOT / "detections"

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = output_dir / (
        f"{path.stem}_{uuid4().hex[:8]}.jpg"
    )

    if not cv2.imwrite(str(output_path), canvas):
        raise RuntimeError("检测结果图片保存失败")

    return {
        "image_path": image_path,
        "target_class": target_class,
        "total_objects": len(detections),
        "class_counts": class_counts,
        "detections": detections[:100],
        "detections_truncated": len(detections) > 100,
        "annotated_image": str(
            output_path.relative_to(PROJECT_ROOT)
        )
    }
