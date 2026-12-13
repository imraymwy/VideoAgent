"""Acquire the shared fixed observations once; keep the independent reference out of this process."""
import asyncio
import json
import os
import time
from pathlib import Path
from clients.mcp_connection_manager import MCPConnectionManager
from agent.state_manager import parse_tool_result


async def collect(directory, video):
    manager = MCPConnectionManager()
    records = []
    start = time.monotonic()
    await manager.start()

    async def call(name, args):
        request = dict(id=f"initial-{len(records)+1}", name=name, args=args)
        message = await manager.invoke(request)
        data = parse_tool_result(message.content) or {}
        if message.status == "error" or data.get("status") == "error":
            raise RuntimeError(f"{name}: {message.content}")
        records.append(dict(call=request, data=data))
        return data

    try:
        await call("get_video_info", {"video_path":video})
        frames = (await call("extract_frames",dict(video_path=video,sampling_mode="uniform",max_frames=12)))["frames"]
        if len(frames) != 12:
            raise ValueError("Incomplete initial sample")
        for group in (frames[:6], frames[6:]):
            await call("visual_question_answer",dict(image_paths=[f["image_path"] for f in group],
                timestamps=[f["timestamp_seconds"] for f in group],
                question="Describe each frame independently. Record visible actions and distinctive character appearance. Flag ambiguous identities, unreadable text and unseen transitions."))
        (directory/"initial.json").write_text(json.dumps(dict(records=records,seconds=time.monotonic()-start),ensure_ascii=False))
    finally:
        await manager.close()


if __name__ == "__main__":
    asyncio.run(collect(Path(os.environ["VIDEOAGENT_OUTPUT_DIR"]), "data/videos/big_buck_bunny.mp4"))
