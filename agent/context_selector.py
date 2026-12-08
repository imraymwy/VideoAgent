
import re


VIDEO_PATTERN = re.compile(
    r'[\w./-]+\.(?:mp4|avi|mov|mkv|webm)',
    re.IGNORECASE
)


REFERENCE_PATTERNS = [
    "刚才",
    "之前",
    "上一轮",
    "上一个",
    "这个视频",
    "该视频",
    "这个结果",
    "这些目标",
    "继续",
    "上述",
    "它们"
]


def extract_video_paths(text):

    return set(
        VIDEO_PATTERN.findall(text)
    )


def build_state_aware_query(
    current_query: str,
    records: dict,
    active_video: str = ""
) -> str:

    explicit_videos = extract_video_paths(
        current_query
    )

    relevant_records = []

    for path, record in records.items():

        filename = path.rsplit("/", 1)[-1]

        if explicit_videos:

            if (
                filename not in explicit_videos
                and path not in explicit_videos
            ):
                continue

        elif path != active_video:
            continue

        relevant_records.append(record)

    hints = []

    for record in relevant_records:

        if record.get("detections"):

            if any(
                keyword in current_query.lower()
                for keyword in [
                    "边界框",
                    "检测框",
                    "bbox",
                    "bounding box",
                    "检测坐标"
                ]
            ):
                hints.append(
                    "读取已有目标检测JSON结果，"
                    "获取边界框和置信度"
                )

        if record.get("indexes"):

            if any(
                keyword in current_query
                for keyword in [
                    "检索",
                    "查找",
                    "寻找"
                ]
            ):
                hints.append(
                    "复用已有视频向量索引进行语义检索"
                )

    if not hints:
        return current_query

    return (
        current_query
        + "\nRelevant capabilities: "
        + "; ".join(dict.fromkeys(hints))
    )

    
def build_retrieval_query(
    current_query: str,
    previous_query: str = ""
) -> str:

    if not previous_query:
        return current_query

    current_videos = extract_video_paths(
        current_query
    )

    previous_videos = extract_video_paths(
        previous_query
    )

    # 显式切换视频时，不拼接历史任务。
    if (
        current_videos
        and previous_videos
        and current_videos.isdisjoint(
            previous_videos
        )
    ):
        return current_query

    # 只有当前任务存在历史指代时，
    # 才补充上一轮任务信息。
    requires_history = any(
        keyword in current_query
        for keyword in REFERENCE_PATTERNS
    )

    if not requires_history:
        return current_query

    return (
        current_query
        + "\nRelevant previous task: "
        + previous_query[:300]
    )
