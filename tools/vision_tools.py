
import math
from pathlib import Path

from models.vlm import VLMClient
from tools.path_utils import (
    PROJECT_ROOT,
    OUTPUT_ROOT, VQA_BATCH_SIZE
)


MAX_IMAGES = VQA_BATCH_SIZE

MAX_IMAGE_SIZE = 5 * 1024 * 1024

FRAME_ROOT = (
    OUTPUT_ROOT / "frames"
).resolve()

CROP_ROOT = (
    OUTPUT_ROOT / "crops"
).resolve()

ALLOWED_IMAGE_ROOTS = (
    FRAME_ROOT,
    CROP_ROOT
)


def validate_observations(
    structured_answer,
    images
):

    valid_observations = {}

    invalid_items = []

    duplicate_ids = set()

    if not isinstance(
        structured_answer,
        dict
    ):

        return (
            [],
            list(range(1, len(images) + 1)),
            [],
            ["Invalid structured response"]
        )

    observations = structured_answer.get(
        "observations", []
    )

    if not isinstance(observations, list):

        return (
            [],
            list(range(1, len(images) + 1)),
            [],
            ["Observations must be a list"]
        )

    seen_ids = set()

    for observation in observations:

        if not isinstance(observation, dict):

            invalid_items.append(
                "Observation must be an object"
            )

            continue

        frame_id = observation.get("frame_id")

        # bool 是 int 的子类，因此使用 type 严格判断。
        if (
            type(frame_id) is not int
            or frame_id < 1
            or frame_id > len(images)
        ):

            invalid_items.append(
                f"Invalid frame_id: {frame_id}"
            )

            continue

        if frame_id in seen_ids:

            duplicate_ids.add(frame_id)

            invalid_items.append(
                f"Duplicate frame_id: {frame_id}"
            )

            continue

        seen_ids.add(frame_id)

        status = observation.get("status")

        answer = observation.get("answer")

        if status not in {
            "answered",
            "uncertain"
        }:

            invalid_items.append(
                f"Invalid status for frame {frame_id}"
            )

            continue

        if (
            not isinstance(answer, str)
            or not answer.strip()
        ):

            invalid_items.append(
                f"Empty answer for frame {frame_id}"
            )

            continue

        source = images[frame_id - 1]

        # 时间戳和路径由程序从输入绑定，
        # 不采用模型自行生成的来源信息。
        valid_observations[frame_id] = {
            "frame_id": frame_id,
            "image_path": source["relative_path"],
            "timestamp_seconds": source[
                "timestamp_seconds"
            ],
            "status": status,
            "answer": answer.strip()
        }

    # 同一个 frame_id 出现多次时，
    # 不任意选择其中一个作为可信结果。
    for frame_id in duplicate_ids:

        valid_observations.pop(
            frame_id,
            None
        )

    missing_frame_ids = [
        frame_id
        for frame_id in range(
            1,
            len(images) + 1
        )
        if frame_id not in valid_observations
    ]

    uncertain_frame_ids = [
        frame_id
        for frame_id, observation
        in valid_observations.items()
        if observation["status"] == "uncertain"
    ]

    ordered_observations = [
        valid_observations[frame_id]
        for frame_id in sorted(
            valid_observations
        )
    ]

    return (
        ordered_observations,
        missing_frame_ids,
        uncertain_frame_ids,
        invalid_items
    )


def visual_question_answer(
    image_paths: list[str],
    timestamps: list[float],
    question: str
) -> dict:

    """
    Perform structured visual understanding
    over one or multiple video frames.
    """

    if not image_paths:

        raise ValueError(
            "图片列表不能为空"
        )

    if len(image_paths) > MAX_IMAGES:

        raise ValueError(
            f"单次最多分析 {MAX_IMAGES} 张图片"
        )

    if len(image_paths) != len(timestamps):

        raise ValueError(
            "图片数量和时间戳数量必须一致"
        )

    if (
        not isinstance(question, str)
        or not question.strip()
    ):

        raise ValueError(
            "视觉问题不能为空"
        )

    images = []

    for image_path, timestamp in zip(
        image_paths,
        timestamps
    ):

        if (
            isinstance(timestamp, bool)
            or not isinstance(
                timestamp,
                (int, float)
            )
            or not math.isfinite(timestamp)
            or timestamp < 0
        ):

            raise ValueError(
                f"非法时间戳: {timestamp}"
            )

        path = Path(image_path)

        if not path.is_absolute():

            path = PROJECT_ROOT / path

        path = path.resolve()

        if not any(
            path.is_relative_to(root)
            for root in ALLOWED_IMAGE_ROOTS
        ):
            raise ValueError(
                "图片不在允许访问的目录中"
            )

        if not path.is_file():

            raise FileNotFoundError(
                f"图片不存在: {image_path}"
            )

        if path.suffix.lower() not in {
            ".jpg", ".jpeg"
        }:

            raise ValueError(
                "当前仅支持JPEG图片"
            )

        if path.stat().st_size > MAX_IMAGE_SIZE:

            raise ValueError(
                "单张图片不能超过5MB"
            )

        images.append({
            "image_path": str(path),
            "relative_path": path.relative_to(
                PROJECT_ROOT.resolve()
            ).as_posix(),
            "timestamp_seconds": float(timestamp)
        })

    vlm = VLMClient()

    result = vlm.analyze(
        images=images,
        question=question
    )

    structured_answer = result.get(
        "structured_answer"
    )

    (
        observations,
        missing_frame_ids,
        uncertain_frame_ids,
        validation_errors
    ) = validate_observations(
        structured_answer,
        images
    )

    input_count = len(images)

    observation_count = len(observations)

    answered_count = sum(
        item["status"] == "answered"
        for item in observations
    )

    response_truncated = (
        result.get("finish_reason") == "length"
    )

    if response_truncated:

        validation_errors.append(
            "Model output reached the token limit"
        )

    summary = ""

    if isinstance(structured_answer, dict):

        candidate_summary = (
            structured_answer.get("summary")
        )

        if isinstance(candidate_summary, str):

            summary = candidate_summary.strip()

    if (
        observation_count == input_count
        and answered_count == input_count
        and not validation_errors
    ):

        status = "success"

    elif observation_count > 0:

        status = "partial"

    else:

        status = "invalid_response"

    missing_frames = [
        {
            "frame_id": frame_id,
            "image_path": images[
                frame_id - 1
            ]["relative_path"],
            "timestamp_seconds": images[
                frame_id - 1
            ]["timestamp_seconds"]
        }
        for frame_id in missing_frame_ids
    ]

    output = {
        "status": status,

        # 输入模型的图片数量，不代表全部成功回答。
        "input_count": input_count,

        # 得到合法逐帧记录的数量。
        "observation_count": observation_count,

        # 得到非 uncertain 回答的数量。
        "answered_count": answered_count,

        # 保留旧字段，兼容已有接口。
        "analyzed_count": input_count,

        "observation_coverage": round(
            observation_count / input_count,
            4
        ),

        "answer_coverage": round(
            answered_count / input_count,
            4
        ),

        "image_paths": [
            image["relative_path"]
            for image in images
        ],

        "timestamps": [
            image["timestamp_seconds"]
            for image in images
        ],

        "question": question,

        "observations": observations,

        "missing_frame_ids": missing_frame_ids,

        "missing_frames": missing_frames,

        "uncertain_frame_ids": (
            uncertain_frame_ids
        ),

        "validation_errors": validation_errors,
        "provider_response": result.get("answer"),

        # 保留原有 visual_answer 字段。
        # 只有完整通过校验时才提供整体结论。
        "visual_answer": (
            summary
            if status == "success"
            else ""
        ),

        "model": result["model"],
        "request_id": result.get("request_id"),

        "finish_reason": result.get(
            "finish_reason"
        ),

        "usage": result["usage"],

        "model_latency_seconds": result.get(
            "model_latency_seconds"
        ),
    }

    if status != "success":

        output["message"] = (
            "Visual evidence is incomplete or uncertain. "
            "Use valid per-frame observations and do not "
            "make claims about missing frames. "
            "Acquire additional evidence only if required "
            "by the user's task."
        )

    if status == "invalid_response":

        # 原始文本仅供诊断，不作为已验证的逐帧证据。
        output["raw_response"] = (
            result.get("answer", "")[:2000]
        )

    return output
