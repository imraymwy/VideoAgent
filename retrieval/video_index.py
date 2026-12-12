
import json
import math
from uuid import uuid4

import faiss


from tools.video_tools import extract_frames

from tools.path_utils import (
    PROJECT_ROOT,
    OUTPUT_ROOT,
    resolve_video_path
)


INDEX_ROOT = (
    OUTPUT_ROOT / "indexes"
).resolve()


def build_video_index(
    video_path: str,
    interval_seconds: float = 1.0,
    max_frames: int = 100,
    start_seconds: float = 0.0,
    end_seconds: float | None = None,
    sampling_mode: str = "interval"
) -> dict:

    if not math.isfinite(interval_seconds):
        raise ValueError("无效采样间隔")

    if interval_seconds <= 0:
        raise ValueError("采样间隔必须大于0")

    if not 1 <= max_frames <= 100:
        raise ValueError("单次最多索引100帧")

    source = resolve_video_path(video_path)
    source_before = source.stat()

    # 1. 复用已有的视频抽帧工具
    result = extract_frames(
        video_path=video_path,
        interval_seconds=interval_seconds,
        max_frames=max_frames,
        start_seconds=start_seconds,
        end_seconds=end_seconds,
        sampling_mode=sampling_mode
    )

    frames = result["frames"]

    if not frames:
        raise RuntimeError("未提取到有效视频帧")

    image_paths = [
        str(PROJECT_ROOT / item["image_path"])
        for item in frames
    ]

    # 2. 提取CLIP视觉特征
    from models.clip_encoder import get_clip_encoder

    encoder = get_clip_encoder()

    embeddings = encoder.encode_images(
        image_paths
    )

    # 3. 创建FAISS索引
    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)

    index.add(embeddings)

    source_after = source.stat()
    if (source_before.st_size, source_before.st_mtime_ns) != (source_after.st_size, source_after.st_mtime_ns):
        raise RuntimeError("Video changed while indexing")

    # 4. 保存索引与元数据
    index_id = (
        f"{source.stem}_{uuid4().hex[:8]}"
    )

    index_dir = INDEX_ROOT / index_id

    index_dir.mkdir(
        parents=True,
        exist_ok=False
    )

    faiss.write_index(
        index,
        str(index_dir / "vectors.faiss")
    )

    source_stat = source_after

    sampling = {key: result[key] for key in ['fps', 'sampling_mode', 'requested_start_seconds', 'requested_end_seconds', 'planned_count', 'truncated_by_limit', 'sampling_complete', 'failed_frame_indices', 'first_timestamp', 'last_timestamp']}

    metadata = {
        **sampling,
        "index_id": index_id,
        "video_path": result["video_path"],
        "source_size": source_stat.st_size,
        "source_mtime_ns": source_stat.st_mtime_ns,
        "interval_seconds": interval_seconds,
        "embedding_dimension": dimension,
        "indexed_frames": len(frames),
        "frames": frames
    }

    with (index_dir / "metadata.json").open(
        "w", encoding="utf-8"
    ) as f:

        json.dump(
            metadata,
            f,
            ensure_ascii=False,
            indent=2
        )

    return {
        **sampling,
        "index_id": index_id,
        "video_path": result["video_path"],
        "indexed_frames": len(frames),
        "embedding_dimension": dimension,
        "interval_seconds": interval_seconds,
        "first_timestamp": frames[0]["timestamp_seconds"],
        "last_timestamp": frames[-1]["timestamp_seconds"]
    }


def search_video(
    index_id: str,
    query: str,
    top_k: int = 5,
    start_seconds: float | None = None,
    end_seconds: float | None = None
) -> dict:

    if not query.strip():
        raise ValueError("查询不能为空")

    if not 1 <= top_k <= 8:
        raise ValueError("top_k必须在1到8之间")

    for bound in (start_seconds, end_seconds):
        if bound is not None and (not math.isfinite(bound) or bound < 0):
            raise ValueError("Invalid search time bound")
    if start_seconds is not None and end_seconds is not None and start_seconds >= end_seconds:
        raise ValueError("Search start must precede end")

    index_dir = (
        INDEX_ROOT / index_id
    ).resolve()

    if (
        not index_dir.is_relative_to(INDEX_ROOT)
        or index_dir.parent != INDEX_ROOT
    ):
        raise ValueError("非法索引ID")

    metadata_path = (
        index_dir / "metadata.json"
    )

    vector_path = (
        index_dir / "vectors.faiss"
    )

    if not metadata_path.is_file():
        raise FileNotFoundError("索引元数据不存在")

    if not vector_path.is_file():
        raise FileNotFoundError("向量索引不存在")

    with metadata_path.open(
        "r", encoding="utf-8"
    ) as f:

        metadata = json.load(f)

    # 检查原视频是否发生变化
    source = resolve_video_path(
        metadata["video_path"]
    )

    stat = source.stat()

    if (
        stat.st_size != metadata["source_size"]
        or stat.st_mtime_ns != metadata["source_mtime_ns"]
    ):
        raise RuntimeError(
            "原视频已发生变化，请重建索引"
        )

    # 仅加载本系统生成的可信索引
    index = faiss.read_index(
        str(vector_path)
    )

    if index.ntotal != len(metadata["frames"]):
        raise RuntimeError("索引与元数据不一致")

    from models.clip_encoder import get_clip_encoder

    encoder = get_clip_encoder()

    query_embedding = encoder.encode_text(
        [query]
    )

    if query_embedding.shape[1] != index.d:
        raise RuntimeError("Embedding维度不一致")

    # Indexes are capped at 100 frames. Rank all before filtering by time.
    # Filtering only global top_k would miss valid local matches.
    k = index.ntotal if start_seconds is not None or end_seconds is not None else min(top_k, index.ntotal)

    scores, indices = index.search(
        query_embedding,
        k
    )

    results = []

    for rank, (score, frame_id) in enumerate(
        zip(scores[0], indices[0]),
        start=1
    ):

        if frame_id < 0:
            continue

        item = metadata["frames"][int(frame_id)]

        timestamp = (item["frame_index"] / metadata["fps"]
                     if metadata.get("fps") else item["timestamp_seconds"])
        if start_seconds is not None and timestamp < start_seconds:
            continue
        if end_seconds is not None and timestamp >= end_seconds:
            continue
        if len(results) >= top_k:
            break
        results.append({
            "rank": len(results) + 1,
            "similarity": round(float(score), 4),
            "frame_index": item["frame_index"],
            "timestamp_seconds": item["timestamp_seconds"],
            "image_path": item["image_path"]
        })

    return {
        "index_id": index_id,
        "video_path": metadata["video_path"],
        "query": query,
        "search_start_seconds": start_seconds,
        "search_end_seconds": end_seconds,
        "index_sampling_mode": metadata.get("sampling_mode", "legacy_interval"),
        "index_first_timestamp": metadata["frames"][0]["timestamp_seconds"],
        "index_last_timestamp": metadata["frames"][-1]["timestamp_seconds"],
        "index_truncated_by_limit": metadata.get("truncated_by_limit"),
        "index_sampling_complete": metadata.get("sampling_complete"),
        "indexed_frames": metadata["indexed_frames"],
        "retrieved_count": len(results),
        "results": results
    }
