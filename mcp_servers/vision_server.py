
from mcp.server.fastmcp import FastMCP
from typing import Annotated
from pydantic import Field

mcp = FastMCP("Video Intelligence Tools")


@mcp.tool()
def get_video_info(video_path: str) -> dict:
    """
    Retrieve video metadata, including duration, FPS, frame count and resolution.

    Use when video properties or valid temporal ranges are needed.

    Returns video metadata without performing visual inference.

    Does not analyze visual content or identify objects.
    """

    from tools.video_tools import get_video_info as _get_video_info

    return _get_video_info(video_path)


@mcp.tool()
def extract_frames(
    video_path: str,
    interval_seconds: float = 1.0,
    max_frames: int = 8,
    start_seconds: float = 0.0,
    end_seconds: float | None = None,
    sampling_mode: str = "interval",
    exclude_frame_indices: list[int] | None = None,
    sampling_fps: float | None = None,
    center_seconds: float | None = None,
    radius_seconds: float = 1.0
) -> dict:
    """
    Batch extract multiple video frames at regular temporal intervals.

    Use for multi-frame sampling, scene inspection and
    visual analysis across multiple timestamps.

    Args:
        video_path: Input video file path.
        interval_seconds: Time interval between sampled frames.
        start_seconds: Inclusive start time in seconds.
        end_seconds: Exclusive end time; None means video end.
        sampling_mode: "uniform" spreads max_frames across the requested range;
            "interval" samples at interval_seconds and stops at max_frames.
            change_aware selects visual transitions. local_dense samples a range
            or center_seconds ± radius_seconds, with optional sampling_fps.
        exclude_frame_indices: Skip previously analyzed source frames.
        max_frames: Maximum number of frames to extract.

    Returns image paths, frame indices and actual timestamps.

    Sampling does not guarantee that every video frame
    or every event is covered.

    This tool extracts images but does not interpret
    their visual content.
    """

    from tools.video_tools import extract_frames as _extract_frames

    return _extract_frames(
        exclude_frame_indices=exclude_frame_indices,
        sampling_fps=sampling_fps,
        center_seconds=center_seconds,
        radius_seconds=radius_seconds,
        video_path=video_path,
        interval_seconds=interval_seconds,
        max_frames=max_frames,
        start_seconds=start_seconds,
        end_seconds=end_seconds,
        sampling_mode=sampling_mode
    )


@mcp.tool()
def extract_frame_at_timestamp(
    video_path: str,
    timestamp_seconds: float
) -> dict:
    """
    Extract a single video frame corresponding to a specified timestamp.

    Use for visual analysis at a particular moment.

    Args:
        video_path: Input video file path.
        timestamp_seconds: Requested timestamp in seconds.

    Returns the image path, frame index, requested
    timestamp and actual extracted timestamp.

    The actual timestamp may differ slightly from
    the requested timestamp due to discrete frame sampling.

    Use the returned actual timestamp as evidence.

    This tool does not perform visual inference.
    """

    from tools.video_tools import (
        extract_frame_at_timestamp as _extract_frame_at_timestamp
    )

    return _extract_frame_at_timestamp(
        video_path=video_path,
        timestamp_seconds=timestamp_seconds
    )


@mcp.tool()
def retrieve_video_frames(
    video_path: str,
    query: str,
    start_seconds: float = 0.0,
    end_seconds: float | None = None,
) -> dict:
    """Rank candidate frames for a query by scanning a video or a time window.

    Use for one-off visual searches. Returns candidate image paths, source
    timestamps (seconds), and selection cues for subsequent verification.
    For repeated queries on an existing CLIP index, use search_video.
    """
    from tools.video_overview import inspect_window

    return inspect_window(video_path, query, start_seconds, end_seconds)


@mcp.tool()
def visual_question_answer(
    image_paths: list[str],
    timestamps: list[float],
    question: str,
) -> dict:
    """Verify a visual question against up to eight supplied images.

    Pass the image paths and corresponding actual timestamps in matching order
    from frame extraction or retrieval. Returns per-image observations with
    answered/uncertain status, evidence coverage, and a summary.
    """
    from tools.vision_tools import (
        visual_question_answer as _visual_question_answer
    )

    return _visual_question_answer(
        image_paths=image_paths,
        timestamps=timestamps,
        question=question
    )


@mcp.tool()
def detect_objects(
    image_path: str,
    conf: float = 0.25,
    target_class: str = "all"
) -> dict:
    """
    Closed-set YOLO object detection and counting for supported COCO categories only, not arbitrary colors, shapes or semantic concepts.

    Suitable for detecting, counting and localizing objects
    belonging to supported categories, such as person,
    car, bicycle and dog.

    Args:
        image_path: Path of a single input image.
        conf: Detection confidence threshold.
        target_class: Supported English COCO class name or "all".

    Returns:
    - Detected object count.
    - Class-wise counts.
    - Spatial distribution.
    - Annotated image path.
    - Detailed detection result JSON path.

    Limitations:
    - Only supports the detector's predefined categories.
    - Does not recognize arbitrary geometric shapes,
      colors, attributes or open-ended descriptions.
    - target_class="all" means all supported categories,
      not all objects or concepts visible in the image.
    - Unsupported categories cannot be enabled by
      changing synonyms or selecting "all".
    - Zero detections do not establish the absence
      of unsupported visual concepts.
    - Detection results are model predictions, not ground truth.
    """

    from tools.detection_tools import detect_objects as _detect_objects

    return _detect_objects(
        image_path=image_path,
        conf=conf,
        target_class=target_class
    )


@mcp.tool()
def track_objects(
    video_path: str,
    target_class: str = "all",
    max_seconds: float = 10.0,
    conf: float = 0.1
) -> dict:
    """
    Multi-object tracking and trajectory analysis for supported COCO categories over consecutive video frames.

    Uses YOLO and ByteTrack to associate detected
    objects across frames.

    Suitable for:
    - Cross-frame object association.
    - Object trajectories and movement analysis.
    - First and last appearance timestamps.
    - Counting distinct tracked identities.

    Args:
        video_path: Input video file path.
        target_class: Supported English COCO category or "all".
        max_seconds: Duration to analyze from the video beginning.
        conf: Detection confidence threshold.

    Returns track summaries, temporal information,
    movement information and a full trajectory file path.

    Limitations:
    - Supports only predefined detector categories.
    - Analyzes at most the first 30 seconds.
    - Unique track count is not the object count
      at a particular timestamp.
    - Track summaries are not single-frame bounding box lists.
    - Tracking identities may contain association errors.
    """

    from tools.tracking_tools import track_objects as _track_objects

    return _track_objects(
        video_path=video_path,
        target_class=target_class,
        max_seconds=max_seconds,
        conf=conf
    )


@mcp.tool()
def read_detection_details(
    result_file: Annotated[
        str,
        Field(
            description=(
                "Path of an existing detection result JSON file, "
                "not an image, video or tracking result file."
            )
        )
    ],
    offset: Annotated[
        int,
        Field(
            ge=0,
            description="Starting offset for pagination."
        )
    ] = 0,
    limit: Annotated[
        int,
        Field(
            ge=1,
            le=50,
            description="Maximum number of records per page, up to 50."
        )
    ] = 20
) -> dict:
    """
    Read exact bounding boxes, class labels and confidence scores from an existing detection result JSON artifact without rerunning inference.

    Suitable for accessing detailed object detection
    records that are not included in summary observations.

    Returns individual detection records, including
    class, confidence and bounding box coordinates.

    Bounding box format: [x1, y1, x2, y2].

    Pagination:
    - offset specifies the starting record.
    - limit specifies the maximum records per request.
    - If has_more is true, read additional pages
      when required by the user.

    Limitations:
    - Requires an existing compatible detection result file.
    - Does not perform object detection.
    - Does not support arbitrary JSON files or tracking artifacts.
    """

    from tools.artifact_tools import (
        read_detection_details as _read_detection_details
    )

    return _read_detection_details(
        result_file=result_file,
        offset=offset,
        limit=limit
    )


@mcp.tool()
async def build_video_index(
    video_path: str,
    interval_seconds: float = 1.0,
    max_frames: int = 100,
    start_seconds: float = 0.0,
    end_seconds: float | None = None,
    sampling_mode: str = "budget_full"
) -> dict:
    """
    Build a reusable CLIP and FAISS multimodal video index for natural-language frame retrieval.

    Samples video frames and encodes their visual content
    into a searchable embedding space.

    Args:
        video_path: Input video file path.
        interval_seconds: Temporal sampling interval.
        start_seconds: Inclusive start time in seconds.
        end_seconds: Exclusive end time; None means video end.
        sampling_mode: "budget_full" respects frequency and budget across the full range. "uniform" spreads max_frames across the requested range;
            "interval" samples at interval_seconds and stops at max_frames.
            Use uniform for coarse whole-video exploration.
        max_frames: Maximum number of indexed frames.

    Returns index_id, indexed frame count,
    embedding dimension and temporal coverage.

    An existing compatible index can support multiple
    semantic queries without rebuilding.

    Limitations:
    - Indexes at most 600 sampled frames per request.
    - Does not index every frame unless sampling covers them.
    - Does not itself confirm the presence of a specific concept.
    - Events between sampled frames may be missed.
    """

    from retrieval.index_worker import run_index_tool

    return await run_index_tool(
        "build_video_index",
        video_path=video_path,
        interval_seconds=interval_seconds,
        max_frames=max_frames,
        start_seconds=start_seconds,
        end_seconds=end_seconds,
        sampling_mode=sampling_mode
    )


@mcp.tool()
async def search_video(
    index_id: str,
    query: str = "",
    top_k: int = 5,
    start_seconds: float | None = None,
    end_seconds: float | None = None,
    queries: list[str] | None = None,
    diversity: float = 0.0,
    exclude_frame_indices: list[int] | None = None
) -> dict:
    """
    Retrieve semantically relevant video frames using natural-language queries; returns ranked candidates rather than verified detections.

    Searches an existing multimodal video index for
    frames matching a textual visual description.

    Supports queries about objects, colors, shapes,
    scenes, attributes and other visual concepts.

    Args:
        index_id: Identifier of an existing video index.
        query: Concise English visual description.
        queries: Alternative descriptions pooled by best cosine similarity.
        diversity: MMR redundancy penalty weight between 0 and 1.
        exclude_frame_indices: Skip previously analyzed source frames.
        top_k: Number of ranked candidate frames to retrieve.
        start_seconds: Optional inclusive lower time bound.
        end_seconds: Optional exclusive upper time bound.
        Bounds filter existing indexed frames; they do not add new frames.

    Example queries:
        "a red car"
        "people walking"
        "a green rectangle"

    Returns:
    - Ranked candidate frames.
    - Similarity scores.
    - Image paths.
    - Frame indices and actual timestamps.

    Limitations:
    - Similarity scores are not calibrated probabilities
      of concept presence.
    - Retrieved frames are candidate evidence,
      not confirmed visual detections.
    - Visual verification requires a tool whose capabilities
      match the queried concept.
    - Retrieval is restricted to indexed frames.
    - Missing retrieval results do not establish absence
      from the entire video.
    """

    from retrieval.index_worker import run_index_tool

    return await run_index_tool(
        "search_video",
        queries=queries,
        diversity=diversity,
        exclude_frame_indices=exclude_frame_indices,
        index_id=index_id,
        query=query,
        top_k=top_k,
        start_seconds=start_seconds,
        end_seconds=end_seconds
    )


@mcp.tool()
def crop_image(
    image_path: Annotated[
        str,
        Field(
            description=(
                "Path of an existing image "
                "or video frame."
            )
        )
    ],

    bbox: Annotated[
        list[float],
        Field(
            min_length=4,
            max_length=4,
            description=(
                "Bounding box in pixel coordinates "
                "[x1, y1, x2, y2], representing "
                "top-left and bottom-right corners."
            )
        )
    ],

    padding: Annotated[
        int,
        Field(
            ge=0,
            le=512,
            description=(
                "Optional extra pixels around "
                "the bounding box."
            )
        )
    ] = 0

) -> dict:

    """
    Crop a rectangular image region using bounding box coordinates for focused visual inspection.

    Suitable for:
    - Extracting a region of interest.
    - Isolating individual objects.
    - Inspecting fine-grained object attributes.
    - Preparing local image regions for further analysis.

    Returns:
    - cropped_image_path: Path of the saved cropped image.
    - source_image_path: Path of the original image.
    - actual_bbox: Actual crop coordinates after clipping.
    - crop_size: Width and height of the cropped image.

    Limitations:
    - Requires an existing image and valid pixel coordinates.
    - Does not detect objects or generate bounding boxes.
    - Does not interpret visual content.
    - Bounding boxes refer to the input image coordinates.
    - Cropping does not create additional image detail.
    """

    from tools.image_tools import (
        crop_image as _crop_image
    )

    return _crop_image(
        image_path=image_path,
        bbox=bbox,
        padding=padding
    )

@mcp.tool()
def extract_video_clip(video_path: str, start_seconds: float, end_seconds: float) -> dict:
    """Extract a bounded silent MP4. Clip time zero maps to source_start_seconds."""
    from tools.video_qa import extract_video_clip as extract
    return extract(video_path, start_seconds, end_seconds)


@mcp.tool()
def video_question_answer(video_path: str, start_seconds: float, end_seconds: float, question: str) -> dict:
    """Analyze a bounded source interval as native video. For unavailable video input use extract_frames then visual_question_answer."""
    from tools.video_qa import video_question_answer as analyze
    return analyze(video_path, start_seconds, end_seconds, question)


@mcp.tool()
async def build_segment_index(video_path: str, window_seconds: float = 10, interval_seconds: float = 2,
                              max_frames: int = 300, mode: str = "hybrid", max_caption_segments: int = 8) -> dict:
    """Build visual, text or hybrid source-time segments. Repeat partial builds to resume captions."""
    from retrieval.index_worker import run_index_tool
    return await run_index_tool("build_segment_index", video_path=video_path, window_seconds=window_seconds,
                                interval_seconds=interval_seconds, max_frames=max_frames, mode=mode,
                                max_caption_segments=max_caption_segments)


@mcp.tool()
async def search_segments(index_id: str, query: str, mode: str = "hybrid", top_k: int = 5) -> dict:
    """Return candidate segments using visual, text or hybrid retrieval; candidates require verification."""
    from retrieval.index_worker import run_index_tool
    return await run_index_tool("search_segments", index_id=index_id, query=query, mode=mode, top_k=top_k)


@mcp.tool()
def begin_exploration(video_path: str, query: str, branches: list[dict], max_frames: int = 32,
                      max_calls: int = 8) -> dict:
    """Start a task with search_segments response objects (or [] for direct/global observation)."""
    from tools.exploration import begin
    return begin(video_path, query, branches, max_frames, max_calls)


@mcp.tool()
def subdivide_interval(start: float, end: float, count: int = 2) -> list:
    """Divide a source interval into adjacent bounded local windows."""
    from tools.exploration import subdivisions
    return subdivisions(start, end, count)


@mcp.tool()
def observe_interval(task_id: str, start: float, end: float, interval: float = 1.,
                     frames: int = 4, mode: str = "frames", refine: bool = False, reuse: bool = False) -> dict:
    """Verify one global, candidate or local interval. Use refine for a relevant candidate child. Set reuse=true to accept an existing exact-condition observation. Leave false for independent verification."""
    from tools.exploration import observe
    return observe(task_id,start,end,interval,frames,mode,refine,reuse)


@mcp.tool()
def read_video_memory(video_path: str, reference: str, kind: str = "evidence",
                      offset: int = 0, limit: int = 8000) -> dict:
    """Read global metadata, a segment index, evidence or a JSON artifact by version-scoped reference. Pages use character offsets."""
    import json
    from memory.video import VideoMemory
    from tools.exploration import identity
    from tools.path_utils import resolve_video_path
    if offset < 0 or not 1 <= limit <= 16000:
        raise ValueError("Invalid page")
    video = identity(resolve_video_path(video_path))
    memory = VideoMemory()
    if kind == "global":
        record = memory.global_memory(video)
    elif kind == "segments":
        record = memory.segments(video,reference)
    elif kind == "artifact":
        record = memory.artifact(video,reference)
    elif kind == "evidence":
        record = memory.read(video,reference)
    else:
        raise ValueError("Unknown memory layer")
    content = json.dumps(record,ensure_ascii=False)
    return dict(video_id=video, reference=reference, offset=offset, total=len(content),
                content=content[offset:offset+limit])


if __name__ == "__main__":
    mcp.run(transport="stdio")
