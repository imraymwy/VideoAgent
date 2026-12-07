
import json

from tools.tracking_tools import track_objects


result = track_objects(
    video_path="traffic.mp4",
    target_class="person",
    max_seconds=5.0
)

print(json.dumps(
    result,
    ensure_ascii=False,
    indent=2
))
