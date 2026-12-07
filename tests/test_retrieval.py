
import json

from retrieval.video_index import (
    build_video_index,
    search_video
)


index = build_video_index(
    video_path="traffic.mp4",
    interval_seconds=0.1,
    max_frames=30
)

print("\n[Index Info]")

print(json.dumps(
    index,
    ensure_ascii=False,
    indent=2
))


queries = [
    "people walking",
    "a group of pedestrians",
    "a green rectangle",
    "a red car"
]


for query in queries:

    result = search_video(
        index_id=index["index_id"],
        query=query,
        top_k=3
    )

    print("\n[Query]", query)

    print(json.dumps(
        result,
        ensure_ascii=False,
        indent=2
    ))
