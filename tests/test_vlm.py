
import json

from models.vlm import VLMClient


vlm = VLMClient()

images = [
    {
        "image_path": (
            "outputs/frames/test_edb96013/"
            "frame_000000.jpg"
        ),
        "timestamp_seconds": 0.0
    },
    {
        "image_path": (
            "outputs/frames/test_edb96013/"
            "frame_000125.jpg"
        ),
        "timestamp_seconds": 5.0
    }
]

result = vlm.analyze(
    images=images,
    question=(
        "请描述两张图片中的物体、颜色、"
        "背景以及物体的位置变化。"
    )
)

print(json.dumps(
    result,
    ensure_ascii=False,
    indent=2
))
