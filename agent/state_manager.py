
import json
from copy import deepcopy


def parse_tool_result(content):

    if isinstance(content, dict):
        return content

    if isinstance(content, str):

        try:
            result = json.loads(content)

            return result if isinstance(
                result, dict
            ) else None

        except (ValueError, TypeError):
            return None

    if isinstance(content, list):

        for block in content:

            if not isinstance(block, dict):
                continue

            if block.get("type") == "text":

                result = parse_tool_result(
                    block.get("text", "")
                )

                if result is not None:
                    return result

    return None


class StateManager:

    @staticmethod
    def find_frame(records, image_path):

        for video_path, record in records.items():

            for frame in record.get("frames", []):

                if frame.get("image_path") == image_path:

                    return video_path, frame

        return None, None

    @staticmethod
    def append_unique(items, item, key):

        value = item.get(key)

        if value is None:
            return

        items[:] = [
            old for old in items
            if old.get(key) != value
        ]

        items.append(item)

    @staticmethod
    def get_record(records, video_path):

        return records.setdefault(
            video_path,
            {
                "video_path": video_path,
                "metadata": {},
                "frames": [],
                "detections": [],
                "indexes": [],
                "tracking_results": []
            }
        )

    def update(self, state, tool_name, content):

        records = deepcopy(
            state.get("video_records", {})
        )

        active_video = state.get(
            "active_video", ""
        )

        result = parse_tool_result(content)

        if (
            result is None
            or "error" in result
            or result.get("status") == "error"
        ):
            return records, active_video

        video_path = result.get("video_path")

        if tool_name == "get_video_info":

            if video_path:

                record = self.get_record(
                    records, video_path
                )

                record["metadata"] = result

                active_video = video_path

        elif tool_name == "extract_frame_at_timestamp":

            if video_path:

                record = self.get_record(
                    records, video_path
                )

                self.append_unique(
                    record["frames"],
                    result,
                    "image_path"
                )

                active_video = video_path

        elif tool_name == "extract_frames":

            if video_path:

                record = self.get_record(
                    records, video_path
                )

                for frame in result.get("frames", []):

                    self.append_unique(
                        record["frames"],
                        frame,
                        "image_path"
                    )

                active_video = video_path

        elif tool_name == "detect_objects":

            # 根据图片路径确定所属视频，
            # 而不是直接假设为active_video。
            source, frame = self.find_frame(
                records,
                result.get("image_path")
            )

            if source and frame:

                detection = {
                    "image_path": result["image_path"],
                    "timestamp_seconds": frame.get(
                        "timestamp_seconds"
                    ),
                    "target_class": result.get(
                        "target_class"
                    ),
                    "total_objects": result.get(
                        "total_objects"
                    ),
                    "spatial_distribution": result.get(
                        "spatial_distribution"
                    ),
                    "detection_result_file": result.get(
                        "detection_result_file"
                    ),
                    "annotated_image": result.get(
                        "annotated_image"
                    )
                }

                record = self.get_record(
                    records, source
                )

                self.append_unique(
                    record["detections"],
                    detection,
                    "detection_result_file"
                )

                active_video = source

        elif tool_name == "visual_question_answer":

            image_paths = result.get(
                "image_paths", []
            )

            source_videos = set()

            unresolved_paths = []

            for image_path in image_paths:

                source, frame = self.find_frame(
                    records,
                    image_path
                )

                if source and frame:

                    source_videos.add(source)

                else:

                    unresolved_paths.append(
                        image_path
                    )

            if (
                len(source_videos) == 1
                and not unresolved_paths
                and result.get(
                    "observation_count", 0
                ) > 0
            ):

                # 所有输入图片都属于同一个已知视频。
                active_video = next(
                    iter(source_videos)
                )

            elif (
                len(source_videos) > 1
                or unresolved_paths
            ):

                # 多视频或来源不明确，不能任意指定当前视频。
                active_video = ""

        elif tool_name == "build_video_index":

            if video_path:

                record = self.get_record(
                    records, video_path
                )

                self.append_unique(
                    record["indexes"],
                    result,
                    "index_id"
                )

                active_video = video_path

        elif tool_name == "search_video":

            if video_path:

                record = self.get_record(
                    records, video_path
                )

                for frame in result.get("results", []):

                    self.append_unique(
                        record["frames"],
                        frame,
                        "image_path"
                    )

                active_video = video_path

        return records, active_video
