
from pathlib import Path
from collections import Counter
from uuid import uuid4
import json
import cv2

from models.detector import get_detector
from tools.path_utils import PROJECT_ROOT, OUTPUT_ROOT


FRAME_ROOT = (OUTPUT_ROOT / "frames").resolve()


def calculate_spatial_distribution(
    detections: list,
    width: int,
    height: int,
    rows: int = 3,
    cols: int = 3
) -> dict:

    grid = [
        [0 for _ in range(cols)]
        for _ in range(rows)
    ]

    horizontal = [0] * cols
    vertical = [0] * rows

    for item in detections:

        x1, y1, x2, y2 = item["bbox"]

        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2

        col = min(
            cols - 1,
            max(0, int(cx / width * cols))
        )

        row = min(
            rows - 1,
            max(0, int(cy / height * rows))
        )

        grid[row][col] += 1

        horizontal[col] += 1
        vertical[row] += 1

    total = len(detections)

    assert sum(map(sum, grid)) == total

    return {
        "grid": grid,
        "rows": rows,
        "cols": cols,
        "row_labels": ["上", "中", "下"],
        "col_labels": ["左", "中", "右"],
        "horizontal_counts": {
            "left": horizontal[0],
            "center": horizontal[1],
            "right": horizontal[2]
        },
        "vertical_counts": {
            "top": vertical[0],
            "middle": vertical[1],
            "bottom": vertical[2]
        },
        "total_objects": total
    }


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

    height, width = canvas.shape[:2]

    spatial_distribution = (
        calculate_spatial_distribution(
            detections,
            width,
            height
        )
    )

    result_path = output_path.with_suffix(".json")

    with result_path.open(
        "w", encoding="utf-8"
    ) as f:

        json.dump(
            {
                "image_path": image_path,
                "detections": detections,
                "spatial_distribution": spatial_distribution
            },
            f,
            ensure_ascii=False,
            indent=2
        )

    return {
    "image_path": image_path,
    "target_class": target_class,
    "total_objects": len(detections),
    "class_counts": class_counts,
    "spatial_distribution": spatial_distribution,
    "annotated_image": str(
        output_path.relative_to(PROJECT_ROOT)
    ),
    "detection_result_file": str(
        result_path.relative_to(PROJECT_ROOT)
    )
}
