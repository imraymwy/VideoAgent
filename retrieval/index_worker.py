"""Keep native CLIP/FAISS failures outside the MCP stdio server."""
import asyncio
import json
import os
import sys


async def run_index_tool(operation, **arguments):
    env = os.environ.copy()
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("OPENCV_FFMPEG_THREADS", "1")
    process = await asyncio.create_subprocess_exec(
        sys.executable, "-m", "retrieval.index_worker", operation,
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, env=env,
    )
    try:
        stdout, _ = await process.communicate(json.dumps(arguments).encode())
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()
    if process.returncode:
        return {"status": "error", "error_type": "index_worker_terminated",
                "exit_code": process.returncode,
                "message": "Index worker stopped. Use independent frame extraction and visual QA."}
    return json.loads(stdout)


if __name__ == "__main__":
    from retrieval.video_index import build_video_index, search_video

    operations = {"build_video_index": build_video_index, "search_video": search_video}
    try:
        if sys.argv[1] in ("build_segment_index", "search_segments"):
            from retrieval.segment_index import build_segment_index, search_segments
            operations.update(build_segment_index=build_segment_index, search_segments=search_segments)
        result = operations[sys.argv[1]](**json.load(sys.stdin))
    except Exception as exc:
        result = {"status": "error", "error_type": "index_tool_error", "message": str(exc)}
    json.dump(result, sys.stdout, ensure_ascii=False)
