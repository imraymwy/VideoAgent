
import json
import hashlib
import math
import os
from importlib.metadata import version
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
    sampling_mode: str = "budget_full",
    *, source_digest: str | None = None
) -> dict:

    if not math.isfinite(interval_seconds):
        raise ValueError("无效采样间隔")

    if interval_seconds <= 0:
        raise ValueError("采样间隔必须大于0")

    if type(max_frames) is not int or not 1 <= max_frames <= 600:
        raise ValueError("单次最多索引600帧")

    source = resolve_video_path(video_path)
    source_before = source.stat()

    from dotenv import load_dotenv
    load_dotenv(override=False)
    model = (PROJECT_ROOT / os.getenv("CLIP_MODEL", "weights/clip")).resolve()
    artifacts = sorted(p for p in model.iterdir() if p.suffix in
                       {".json", ".txt", ".bin", ".safetensors"})
    signature = dict(schema=1, source=str(source), size=source_before.st_size,
                     mtime_ns=source_before.st_mtime_ns, mode=sampling_mode,
                     interval=interval_seconds, budget=max_frames, start=start_seconds,
                     end=end_seconds, model=str(model), transformers=version("transformers"),
                     artifacts=[[p.name, p.stat().st_size, p.stat().st_mtime_ns] for p in artifacts])
    if source_digest is not None:
        signature["source_sha256"] = source_digest
    for manifest in INDEX_ROOT.glob("*/metadata.json"):
        try:
            cached = json.loads(manifest.read_text())
        except (OSError, ValueError):
            continue
        if (cached.get("cache_signature") == signature and cached.get("sampling_complete")
                and (manifest.parent / "vectors.faiss").is_file()
                and all((PROJECT_ROOT / f["image_path"]).is_file() for f in cached["frames"])):
            return {**{k: v for k, v in cached.items() if k not in
                       {"frames", "cache_signature"}}, "cache_hit": True}

    # 1. 复用已有的视频抽帧工具
    result = extract_frames(
        video_path=video_path,
        interval_seconds=interval_seconds,
        max_frames=max_frames,
        start_seconds=start_seconds,
        end_seconds=end_seconds,
        sampling_mode=sampling_mode,
        _index_frame_dir=OUTPUT_ROOT / "frames" / (
            "index_" + hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
        )
    )

    frames = result["frames"]

    if sampling_mode == "budget_full" and not result["sampling_complete"]:
        raise RuntimeError(f"Incomplete full-range index: failed frames {result['failed_frame_indices']}")

    if not frames:
        raise RuntimeError("未提取到有效视频帧")

    image_paths = [
        str(PROJECT_ROOT / item["image_path"])
        for item in frames
    ]

    # 2. 提取CLIP视觉特征
    from models.clip_encoder import get_clip_encoder

    encoder = get_clip_encoder()

    index = None
    for start in range(0, len(image_paths), 8):
        embeddings = encoder.encode_images(image_paths[start:start + 8])
        if index is None:
            index = faiss.IndexFlatIP(embeddings.shape[1])
        index.add(embeddings)
    dimension = index.d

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
        "cache_signature": signature,
        "source_size": source_stat.st_size,
        "source_mtime_ns": source_stat.st_mtime_ns,
        "interval_seconds": interval_seconds,
        "embedding_dimension": dimension,
        "indexed_frames": len(frames),
        "frames": frames
    }

    with (index_dir / "metadata.tmp").open(
        "w", encoding="utf-8"
    ) as f:

        json.dump(
            metadata,
            f,
            ensure_ascii=False,
            indent=2
        )

    (index_dir / "metadata.tmp").replace(index_dir / "metadata.json")

    return {
        "cache_hit": False,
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
    query: str = "",
    top_k: int = 5,
    start_seconds: float | None = None,
    end_seconds: float | None = None,
    queries: list[str] | None = None,
    diversity: float = 0.0,
    exclude_frame_indices: list[int] | None = None
) -> dict:

    texts = list(dict.fromkeys(t.strip() for t in [query, *(queries or [])] if t.strip()))
    if not 0 <= diversity <= 1:
        raise ValueError("diversity must lie in [0,1]")
    if not texts:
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
        texts
    )

    if query_embedding.shape[1] != index.d:
        raise RuntimeError("Embedding维度不一致")

    # Rank the complete candidate set before applying time bounds.
    # Filtering only global top_k would miss valid local matches.
    k = index.ntotal

    scores, indices = index.search(
        query_embedding,
        k
    )

    results = []

    hits = sorted(((float(score), int(idx), text) for text, row, ids in zip(texts, scores, indices)
                   for score, idx in zip(row, ids)), key=lambda hit: -hit[0])
    excluded = set(exclude_frame_indices or [])
    candidates = {}
    for score, frame_id, text in hits:

        if frame_id < 0:
            continue

        item = metadata["frames"][int(frame_id)]

        timestamp = (item["frame_index"] / metadata["fps"]
                     if metadata.get("fps") else item["timestamp_seconds"])
        if start_seconds is not None and timestamp < start_seconds:
            continue
        if end_seconds is not None and timestamp >= end_seconds:
            continue
        if item["frame_index"] not in excluded:
            candidates[frame_id] = dict(item, similarity=score, matched_query=text)
            excluded.add(item["frame_index"])

    redundancy = {}
    while candidates and len(results) < top_k:
        selected = max(candidates, key=lambda i: (1 - diversity) * candidates[i]["similarity"]
                       - diversity * redundancy.get(i, 0.0))
        results.append(dict(candidates.pop(selected), rank=len(results) + 1))
        if diversity:
            vector = index.reconstruct(selected)
            for i in candidates:
                redundancy[i] = max(redundancy.get(i, -1.0), float(vector @ index.reconstruct(i)))

    return {
        "index_id": index_id,
        "video_path": metadata["video_path"],
        "query": query,
        "queries": texts,
        "diversity": diversity,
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
