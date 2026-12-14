import os
import tempfile
import unittest
from unittest.mock import patch

from langchain_core.messages import AIMessage
from agent.dynamic_tool_agent import DynamicToolAgent
from observability.resource_tracker import ResourceTracker
from tools.meta_tools import update_plan


class PlanningTests(unittest.IsolatedAsyncioTestCase):
    def test_revision(self):
        item = dict(id="a", content="Read metadata", status="completed")
        reopened = dict(item, status="in_progress")
        for invalid in ([item, item], [reopened], [dict(item, status="unknown")], []):
            with self.assertRaises(ValueError):
                update_plan([item], {"todos": invalid})
        self.assertEqual(update_plan([item], {"todos": [reopened], "reason": "Video changed"}), [reopened])

    async def test_incomplete_and_task_isolation(self):
        item = dict(id="a", content="核实视频", status="pending")
        correction_inputs = []
        replies = iter([
            AIMessage(content="", tool_calls=[dict(name="write_todos", id="p", args={"todos":[item]})]),
            AIMessage(content="全部完成"), AIMessage(content="[PARTIAL] 无法核实"), AIMessage(content="你好"),
        ])

        class Model:
            def bind_tools(self, tools, **kwargs):
                return self

            async def ainvoke(self, messages):
                if "preceding draft" in messages[0].content:
                    correction_inputs.append(messages[-2].content)
                return next(replies)

        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, ENABLE_TOOL_RETRIEVAL="false"), patch(
            "agent.dynamic_tool_agent.create_llm", return_value=Model()
        ):
            agent = DynamicToolAgent([], tracker=ResourceTracker(directory))
            self.assertIn("待完成：核实视频", await agent.run("分析视频"))
            self.assertEqual((await agent.get_state())["completion_status"], "failed")
            self.assertEqual(correction_inputs, ["全部完成"])
            await agent.run("你好")
            state = await agent.get_state()
            self.assertEqual((state["todos"], state["tool_calls"], state["llm_calls"]), ([], 0, 1))

    async def test_batch_budget_and_deadline(self):
        import asyncio
        from langchain_core.messages import ToolMessage

        class Model:
            def bind_tools(self, tools):
                return self

            async def ainvoke(self, messages):
                return AIMessage(content="", tool_calls=[
                    dict(name="write_todos", id=str(i), args={"todos": [
                        dict(id="step", content="核实画面", status="pending")
                    ]}) for i in range(2)
                ])

        class SlowModel(Model):
            async def ainvoke(self, messages):
                await asyncio.sleep(5)
                return AIMessage(content="完成")

        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, AGENT_MAX_TOOL_CALLS="1"):
            for model in (Model(), SlowModel()):
                with patch("agent.dynamic_tool_agent.create_llm", return_value=model):
                    agent = DynamicToolAgent([], tracker=ResourceTracker(directory))
                    if isinstance(model, SlowModel):
                        agent.max_seconds = 0.2
                    answer = await agent.run("核实画面")
                    state = await agent.get_state()
                    self.assertIn("待完成", answer)
                    self.assertEqual(state["completion_status"], "budget_exhausted")
                    self.assertEqual(state["llm_calls"], 1)
                    if isinstance(model, SlowModel):
                        self.assertEqual(state["tool_calls"], 0)
                    else:
                        self.assertEqual(state["tool_calls"], 1)
                        responses = [m for m in state["messages"] if isinstance(m, ToolMessage)]
                        self.assertEqual([m.status for m in responses], ["success", "error"])

    def test_index_fallback_requires_restored_connection(self):
        from langchain_core.messages import ToolMessage

        def route(name, error):
            failure = ToolMessage(name=name, tool_call_id="failed", content=(
                '{"infrastructure_failure":true,"error_type":"' + error + '"}'
            ))
            return DynamicToolAgent.route_after_tools({"messages": [failure]})

        self.assertEqual(route("build_video_index", "mcp_execution_unknown"), "use_evidence")
        self.assertEqual(route("build_video_index", "mcp_unavailable"), "infrastructure_failure")
        self.assertEqual(route("extract_frames", "mcp_execution_unknown"), "infrastructure_failure")

    async def test_unknown_index_is_not_dispatched_again(self):
        from langchain_core.messages import ToolMessage
        from langchain_core.tools import tool
        from clients.mcp_connection_manager import failed_message

        @tool
        def build_video_index() -> str:
            """Build a video index."""
            return ""

        @tool
        def extract_frames() -> str:
            """Sample independent frames."""
            return ""

        def call(name, call_id):
            return AIMessage(content="", tool_calls=[dict(name=name, args={}, id=call_id)])

        dispatched = []
        replies = iter([call("build_video_index", "one"), call("build_video_index", "two"),
                        call("extract_frames", "three"), AIMessage(content="observed"),
                        AIMessage(content="new task")])

        class Manager:
            async def invoke(self, request):
                dispatched.append(request["name"])
                if request["name"] == "build_video_index":
                    return failed_message(request, "mcp_execution_unknown", "restored", fatal=True)
                return ToolMessage(name=request["name"], tool_call_id=request["id"], content="{}")

        class Model:
            def bind_tools(self, tools):
                return self

            async def ainvoke(self, messages):
                return next(replies)

        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, ENABLE_TOOL_RETRIEVAL="false"), patch(
            "agent.dynamic_tool_agent.create_llm", return_value=Model()
        ):
            agent = DynamicToolAgent([build_video_index, extract_frames], tracker=ResourceTracker(directory),
                                     mcp_manager=Manager())
            self.assertEqual(await agent.run("describe the video"), "observed")
            self.assertEqual(dispatched, ["build_video_index", "extract_frames"])
            self.assertTrue((await agent.get_state())["index_unavailable"])
            await agent.run("new task")
            self.assertFalse((await agent.get_state())["index_unavailable"])

    def test_frame_reference_resolution(self):
        from langchain_core.messages import HumanMessage, ToolMessage

        def frame(path):
            return ToolMessage(name="extract_frame_at_timestamp", tool_call_id=path,
                               content='{"image_path":"' + path + '"}')

        messages = [frame("old/frame_01.jpg"), HumanMessage(content="new"),
                    frame("a/frame_01.jpg"), frame("a/frame_02.jpg"), frame("b/frame_02.jpg")]
        result = DynamicToolAgent.resolve_frame_references(
            "frame_01.jpg frame_02.jpg b/frame_01.jpg frame_09.jpg", messages)
        self.assertEqual(result, "a/frame_01.jpg frame_02.jpg b/frame_01.jpg frame_09.jpg")

    async def test_delivery_retry_with_complete_plan(self):
        from langchain_core.tools import tool

        @tool
        def extract_frames() -> dict:
            """Return two observed frame references."""
            return {"frames": [{"image_path": "shots/frame_01.jpg"}, {"image_path": "shots/frame_02.jpg"}]}

        item = dict(id="evidence", content="收集两段画面", status="completed")
        requests = []
        replies = iter([
            AIMessage(content="", tool_calls=[dict(name="extract_frames", id="frames", args={})]),
            AIMessage(content="", tool_calls=[dict(name="write_todos", id="plan", args={"todos": [item]})]),
            AIMessage(content="任务已完成。"),
            AIMessage(content="第一段山景 frame_01.jpg，第二段水面 frame_02.jpg。"),
        ])

        class Model:
            def bind_tools(self, tools):
                return self

            async def ainvoke(self, messages):
                requests.append(messages[-1].content)
                return next(replies)

        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, ENABLE_TOOL_RETRIEVAL="false"), patch(
            "agent.dynamic_tool_agent.create_llm", return_value=Model()
        ):
            agent = DynamicToolAgent([extract_frames], tracker=ResourceTracker(directory))
            answer = await agent.run("分为2段，每段给出截图及描述")
            self.assertIn("shots/frame_02.jpg", answer)
            self.assertIn("仅引用 0 个", requests[-1])
            self.assertEqual((await agent.get_state())["completion_status"], "completed")

    async def test_failed_initial_review_restores_tool_choice(self):
        bindings = []
        replies = iter([
            AIMessage(content="finished"),
            AIMessage(content="", tool_calls=[dict(name="reflect_goal", id="bad",
                                                   args={"reason": "checked"})]),
            AIMessage(content="", tool_calls=[dict(name="recall_evidence", id="read",
                                                   args={"evidence_id": "E1"})]),
        ])

        class Model:
            def bind_tools(self, tools, **kwargs):
                bindings.append(([tool.name for tool in tools], kwargs))
                return self

            async def ainvoke(self, messages):
                return next(replies)

        with tempfile.TemporaryDirectory() as directory, patch(
            "agent.dynamic_tool_agent.create_llm", return_value=Model()
        ):
            agent = DynamicToolAgent([], tracker=ResourceTracker(directory))
            agent.execution_mode = "D"
            agent.max_llm_calls = 3
            state = agent.initial_state("Compare observations step by step", "test")
            state["evidence_bank"] = {
                key: dict(tool="visual_question_answer", call_id=key)
                for key in ("E1", "E2")
            }
            state = await agent.graph.ainvoke(state, config={"configurable":{"thread_id":"recover"}})
            self.assertEqual(bindings[1][1], {"tool_choice": "reflect_goal"})
            for index in (0, 2):
                self.assertFalse(bindings[index][1])
                self.assertIn("write_todos", bindings[index][0])
            self.assertEqual(state["completion_status"], "failed")
