
import json

from tools.video_tools import extract_frames
from tools.detection_tools import detect_objects


frames = extract_frames(
    video_path="traffic.mp4",
    interval_seconds=1.0,
    max_frames=1
)

image_path = frames["frames"][0]["image_path"]

result = detect_objects(
    image_path=image_path,
    conf=0.25
)

print(json.dumps(
    result,
    ensure_ascii=False,
    indent=2
))
