"""Exercise the real checkpointed graph with deterministic model and tool I/O."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from langchain_core.messages import AIMessage
from langchain_core.tools import tool

from agent.dynamic_tool_agent import DynamicToolAgent
from observability.resource_tracker import ResourceTracker
from tools.path_utils import OUTPUT_ROOT, PROJECT_ROOT, VIDEO_ROOT, resolve_video_path


class Controller:
    def __init__(self):
        self.replies = []
        self.bindings = []

    def bind_tools(self, tools, **kwargs):
        self.bindings.append([t.name for t in tools])
        return self

    async def ainvoke(self, messages):
        return self.replies.pop(0)


def call(name, args, id):
    return AIMessage(content="", tool_calls=[dict(name=name, args=args, id=id)])


class ControlTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(dir=VIDEO_ROOT)
        self.addCleanup(directory.cleanup)
        self.source = Path(directory.name) / "sample_file.mp4"
        self.other = self.source.with_name("other.mp4")
        self.source.write_bytes(b"abcd")
        self.other.write_bytes(b"ab")
        self.path = str(self.source.relative_to(PROJECT_ROOT))
        self.model = Controller()
        self.dispatch = []

        @tool
        def get_video_info(video_path: str) -> str:
            """Return metadata from the selected test resource."""
            self.dispatch.append(video_path)
            path = resolve_video_path(video_path)
            if not path.stat().st_size:
                return json.dumps({"error":"empty resource"})
            return json.dumps({"video_path":str(path.relative_to(PROJECT_ROOT)),
                               "fps":path.stat().st_size, "duration_seconds":2.07})

        @tool
        def inspect_value(value: int) -> str:
            """Inspect one test value."""
            self.dispatch.append(value)
            return json.dumps({"result":value} if value > 0 else {"error":"invalid value"})

        artifacts = tempfile.TemporaryDirectory(dir=OUTPUT_ROOT)
        self.addCleanup(artifacts.cleanup)

        @tool
        def extract_frame_at_timestamp(video_path: str, timestamp_seconds: float) -> str:
            """Create a test artifact for the requested timestamp."""
            self.dispatch.append(timestamp_seconds)
            path = Path(artifacts.name) / f"{timestamp_seconds}.jpg"
            path.write_bytes(b"test artifact")
            return json.dumps({"image_path":str(path.relative_to(PROJECT_ROOT)), "timestamp_seconds":timestamp_seconds,
                               "video_path":video_path})

        for context in (patch.dict(os.environ, TOOL_BINDING_MODE="static"),
                        patch("agent.dynamic_tool_agent.create_llm", return_value=self.model),
                        patch("agent.dynamic_tool_agent.ToolRetriever", side_effect=AssertionError("unexpected retrieval"))):
            context.start()
            self.addCleanup(context.stop)
        self.agent = DynamicToolAgent([get_video_info, inspect_value, extract_frame_at_timestamp],
                                      tracker=ResourceTracker(directory.name))

    async def state(self):
        return await self.agent.get_state()

    async def test_direct_cache_version_and_isolation(self):
        await self.agent.run(self.path.replace("sample_file", "sample file") + " FPS是多少？")
        self.assertIn("4", await self.agent.run("这个视频的 FPS 是多少？"))
        self.assertEqual(self.dispatch, [self.path])
        self.source.write_bytes(b"abcde")
        self.assertIn("5", await self.agent.run("FPS是多少？"))
        await self.agent.run(str(self.other.relative_to(PROJECT_ROOT)) + " FPS是多少？")
        self.assertEqual(len(self.dispatch), 3)
        self.assertFalse(self.model.bindings)
        self.assertEqual((await self.state())["completion_status"], "completed")

    async def test_duration_paraphrases_share_direct_metadata(self):
        for question in ("有多长？", "这个视频的时长 是多长？"):
            answer = await self.agent.run(self.path + question)
            self.assertIn("2.07", answer)
            state = await self.state()
            self.assertEqual(state["task_mode"], "direct")
            self.assertEqual(state["completion_status"], "completed")
            self.assertFalse(state["needs_visual"])
            self.assertEqual(state["llm_calls"], 0)
        self.assertEqual(self.dispatch, [self.path])

    async def test_failed_observation_and_changed_arguments(self):
        self.model.replies = [call("inspect_value", {"value":i}, str(n)) for n,i in enumerate([-1,-1,2])]
        self.model.replies.append(AIMessage(content="[PARTIAL] inspected one value; the other was invalid"))
        await self.agent.run("inspect two values")
        self.assertEqual(self.dispatch, [-1,2])
        state = await self.state()
        self.assertEqual(state["completion_status"], "partially_completed")
        self.assertEqual(len(state["evidence_bank"]), 1)
        self.assertTrue(all(set(row) == {"get_video_info","inspect_value","extract_frame_at_timestamp","write_todos"} for row in self.model.bindings))

    async def test_observation_cache_arguments_and_resource_version(self):
        args = {"video_path":self.path}
        for idx, stamp in enumerate((1,1,2,1)):
            if idx == 3:
                self.source.write_bytes(b"new source version")
            self.model.replies = [call("extract_frame_at_timestamp", dict(args,timestamp_seconds=stamp), f"frame{idx}"),
                                  AIMessage(content="frame extracted")]
            await self.agent.run(self.path + " extract frame")
        self.assertEqual(self.dispatch, [1,2,1])

    async def test_failure_is_not_cached(self):
        self.source.write_bytes(b"")
        await self.agent.run(self.path + " FPS是多少？")
        self.assertEqual((await self.state())["completion_status"], "failed")
        await self.agent.run("FPS是多少？")
        self.assertEqual(len(self.dispatch), 2)
        self.assertFalse((await self.state())["observation_cache"])

    async def test_wait_resume_and_replace(self):
        await self.agent.run("FPS是多少？")
        self.assertEqual((await self.state())["completion_status"], "waiting_for_user")
        self.assertIn("4", await self.agent.run(self.path))
        self.assertEqual((await self.state())["original_goal"], "FPS是多少？")
        self.agent.reset()
        await self.agent.run("FPS是多少？")
        self.model.replies = [AIMessage(content="hello")]
        await self.agent.run("say hello")
        self.assertEqual((await self.state())["original_goal"], "say hello")

    async def test_resume_parameter(self):
        self.model.replies = [AIMessage(content="[WAITING] Which second?"), AIMessage(content="at ten seconds")]
        await self.agent.run("inspect at the requested time")
        await self.agent.run("10秒")
        state = await self.state()
        self.assertIn("inspect at the requested time", state["original_goal"])
        self.assertIn("10秒", state["current_query"])

    async def test_duplicate_plan_and_stall(self):
        self.agent.max_stalled = 2
        item = dict(id="a", content="Inspect", status="pending")
        self.model.replies = [call("write_todos", {"todos":[item],"reason":str(i)}, str(i)) for i in range(3)]
        await self.agent.run("plan inspections")
        state = await self.state()
        self.assertEqual(len(state["plan_versions"]), 1)
        self.assertEqual(state["stalled_steps"], 2)
        self.assertEqual(state["completion_status"], "failed")
        self.assertIn("无进展", state["messages"][-1].content)

    async def test_budget(self):
        self.agent.max_llm = 1
        self.model.replies = [call("inspect_value", {"value":1}, "one")]
        await self.agent.run("inspect")
        self.assertEqual((await self.state())["completion_status"], "budget_exhausted")
