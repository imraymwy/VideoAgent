import unittest
from unittest.mock import patch

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool

from agent.dynamic_tool_agent import DynamicToolAgent


@tool
def read_label(label: str) -> str:
    """读取标签。"""
    return label


class DisclosureTest(unittest.IsolatedAsyncioTestCase):
    async def test_search_execute_and_session_scope(self):
        bindings = []
        responses = iter([
            AIMessage(content="", tool_calls=[
                {"name": "tool_search", "args": {"query": "标签"}, "id": "search"},
                {"name": "read_label", "args": {"label": "early"}, "id": "early"},
            ]),
            AIMessage(content="", tool_calls=[
                {"name": "tool_search", "args": {"query": "标签"}, "id": "repeat"},
                {"name": "read_label", "args": {"label": "ok"}, "id": "read"}
            ]),
            AIMessage(content="ok"), AIMessage(content="ok"), AIMessage(content="ok")
        ])
        observations = []
        prompts = []

        class Model:
            def bind_tools(self, tools):
                bindings.append([t.name for t in tools])
                return self

            async def ainvoke(self, messages):
                prompts.append(messages[0].content)
                observations.extend(m for m in messages if isinstance(m, ToolMessage))
                return next(responses)

        with patch("agent.dynamic_tool_agent.create_llm", return_value=Model()), patch.dict(
            "os.environ", TOOL_BINDING_MODE="dynamic"
        ):
            agent = DynamicToolAgent([read_label])
            await agent.run("请开始")
            await agent.run("继续")
            agent.reset()
            await agent.run("你好")

        for prompt in prompts:
            self.assertIn('{"name": "read_label", "summary": "读取标签。"}', prompt)
        self.assertEqual(bindings[0], ["write_todos", "tool_search", "load_tools"])
        self.assertTrue(all(tools.count("read_label") == 1 for tools in bindings[1:3]))
        self.assertNotIn("read_label", bindings[3])
        self.assertEqual(bindings[4], ["write_todos", "tool_search", "load_tools"])
        by_id = {m.tool_call_id: m.content for m in observations}
        self.assertIn("tool_reference", by_id["search"])
        self.assertIn("already_loaded", by_id["repeat"])
        self.assertIn("newly_loaded", by_id["search"])
        self.assertIn("tool_schema_recovered", by_id["early"])
        self.assertEqual(by_id["read"], "ok")
