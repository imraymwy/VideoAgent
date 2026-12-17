"""Run with API stopped: python -m tests.test_mcp_manager_stdio (or see README)."""
import asyncio
import json
from clients.mcp_connection_manager import MCPConnectionManager


async def main():
    manager = MCPConnectionManager()
    await manager.start()
    try:
        print("health:", await manager.health())
        names = {tool.name for tool in manager.tools}
        assert {"get_video_info", "extract_frames", "extract_frame_at_timestamp", "retrieve_video_frames",
                "visual_question_answer", "detect_objects", "track_objects", "read_detection_details",
                "build_video_index", "search_video", "crop_image", "extract_video_clip",
                "video_question_answer", "build_segment_index", "search_segments"} <= names
        msg = await manager.invoke({"name": "get_video_info", "id": "smoke-1",
                                    "args": {"video_path": "test.mp4"}})
        print(msg.content)
        assert msg.status == "success"
        assert msg.tool_call_id == "smoke-1"
        assert "10.0" in str(msg.content)
        msg = await manager.invoke({"name": "read_detection_details", "id": "smoke-2",
                                    "args": {"result_file": "outputs/detections/frame_000030_a4f26262.json",
                                             "limit": 5, "offset": 0}})
        print(msg.content)
        assert msg.status == "success"
        assert "0.8192" in str(msg.content)
        assert (await manager.health())["status"] == "healthy"
    finally:
        await manager.close()


if __name__ == "__main__":
    asyncio.run(main())
