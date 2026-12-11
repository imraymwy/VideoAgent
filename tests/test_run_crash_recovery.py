"""Kill a worker across a real LangGraph/SQLite checkpoint and reopen both DBs."""
import asyncio
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from agent.dynamic_tool_agent import DynamicToolAgent
from api.run_manager import RunManager
from observability.resource_tracker import ResourceTracker
from tools import video_tools


async def drive(directory, crash):
    root = Path(directory)
    async with AsyncSqliteSaver.from_conn_string(str(root / "graph.db")) as saver:
        class VideoAgent(DynamicToolAgent):
            async def agent_node(self, state):
                last = state["messages"][-1]
                if isinstance(last, ToolMessage):
                    if crash == "after_tool":
                        os._exit(91)
                    return {"messages": [AIMessage(content=last.content)]}
                return {"messages": [AIMessage(content="", tool_calls=[
                    {"name": "get_video_info", "id": "probe", "args": {}}
                ])]}

            async def execute_node(self, state):
                with (root / "calls").open("a") as calls:
                    calls.write("probe\n")
                result = video_tools.get_video_info("clip.mp4")
                if crash == "inside_tool":
                    os._exit(91)
                return {"messages": [ToolMessage(content=json.dumps(result), tool_call_id="probe")]}

        with patch.dict(os.environ, ENABLE_TOOL_RETRIEVAL="false"), \
             patch("agent.dynamic_tool_agent.create_llm", return_value=Mock()), \
             patch.object(video_tools, "PROJECT_ROOT", root), \
             patch.object(video_tools, "resolve_video_path", lambda name: root / name):
            agent = VideoAgent([], checkpointer=saver, thread_id="session", tracker=ResourceTracker(root / "traces"))

            class Service:
                async def chat(self, session_id, message, *, event_sink, **options):
                    return {"answer": await agent.run(message, **options)}

            runs = RunManager(root / "runs.db", Service())
            try:
                run = runs.submit("session", "inspect clip.mp4", "request")
                async with asyncio.timeout(10):
                    while runs.get(run["run_id"])["status"] in {"queued", "running"}:
                        await asyncio.sleep(.02)
                return runs.events(run["run_id"], 0)
            finally:
                await runs.close()


class Recovery(unittest.TestCase):
    def test_crash_boundaries(self):
        for boundary, expected in [("after_tool", "completed"), ("inside_tool", "failed")]:
            with self.subTest(boundary=boundary), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                video = cv2.VideoWriter(str(root / "clip.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 5, (32, 32))
                video.write(np.zeros((32, 32, 3), dtype=np.uint8))
                video.release()
                proc = subprocess.run([sys.executable, "-m", "tests.test_run_crash_recovery", directory, boundary],
                                      capture_output=True, text=True, timeout=90)
                self.assertEqual(proc.returncode, 91, proc.stderr)
                events = asyncio.run(drive(directory, None))
                self.assertEqual(json.loads(events[-1]["data"])["status"], expected)
                if expected == "completed":
                    answer = json.loads(events[-2]["data"])["answer"]
                    self.assertEqual(json.loads(answer)["frame_count"], 1)
                else:
                    self.assertIn("outcome unknown", events[-2]["data"])
                self.assertEqual((root / "calls").read_text().splitlines(), ["probe"])


if __name__ == "__main__":
    asyncio.run(drive(*sys.argv[1:]))
