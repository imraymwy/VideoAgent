"""Transport fault injection with a fake peer; no LLM or vision model needed."""
import asyncio
import json
import unittest
from contextlib import asynccontextmanager

import anyio
from langchain_core.messages import ToolMessage
from clients.mcp_connection_manager import MCPConnectionManager, is_transport_error
from observability.resource_tracker import ResourceTracker


class FakePeer:
    def __init__(self, factory):
        self.factory = factory
        self.dead = False

    async def list_tools(self):
        if self.dead:
            raise anyio.ClosedResourceError()
        return []


class FakeTool:
    def __init__(self, peer, name):
        self.peer = peer
        self.name = name

    async def ainvoke(self, call):
        assert call["type"] == "tool_call"
        f = self.peer.factory
        f.calls.append((self.peer, self.name))
        if self.peer.dead:
            raise anyio.ClosedResourceError()
        if f.pause:
            f.entered.set()
            await f.release.wait()
        if f.business_error:
            raise ValueError("invalid business argument")
        return ToolMessage(name=self.name, tool_call_id=call["id"],
                           content='{"value": 1}', artifact={"preserve": True},
                           status="success")


class FakeConnector:
    def __init__(self):
        self.peers = []
        self.calls = []
        self.closed = []
        self.fail_connect = False
        self.business_error = False
        self.pause = False
        self.entered = asyncio.Event()
        self.release = asyncio.Event()

    @asynccontextmanager
    async def connect(self):
        if self.fail_connect:
            raise ConnectionError("fake startup failure")
        owner = asyncio.current_task()
        peer = FakePeer(self)
        self.peers.append(peer)
        try:
            yield peer, [FakeTool(peer, name) for name in
                         ("get_video_info", "read_detection_details", "detect_objects")]
        finally:
            assert owner is asyncio.current_task(), "cross-task MCP cleanup"
            self.closed.append(peer)


def call(name="get_video_info", call_id="test-1"):
    return {"name": name, "id": call_id, "args": {}, "type": "tool_call"}


class RecoveryTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.fake = FakeConnector()
        self.manager = MCPConnectionManager(self.fake.connect, tool_timeout=2,
                                            connect_timeout=2, probe_timeout=1)
        # FakeTool is intentionally not a LangChain BaseTool. Schema conversion
        # is covered by the real stdio smoke test, not by these actor tests.
        self.manager._signature = lambda tools: tuple(sorted(t.name for t in tools))
        await self.manager.start()

    async def asyncTearDown(self):
        self.fake.release.set()
        await self.manager.close()

    async def test_read_reconnect_once(self):
        old = self.fake.peers[0]
        old.dead = True
        result = await self.manager.invoke(call())
        self.assertEqual(result.status, "success")
        self.assertEqual(result.tool_call_id, "test-1")
        self.assertEqual(result.artifact, {"preserve": True})
        self.assertEqual(self.manager.generation, 2)
        self.assertTrue(result.additional_kwargs["mcp_recovery"]["retried"])
        self.assertEqual(len(self.fake.calls), 2)
        self.assertIn(old, self.fake.closed)

    async def test_non_read_only_not_replayed(self):
        self.fake.peers[0].dead = True
        result = await self.manager.invoke(call("detect_objects"))
        error = json.loads(result.content)
        self.assertEqual(error["error_type"], "mcp_execution_unknown")
        self.assertTrue(error["infrastructure_failure"])
        self.assertIsNone(error["executed"])
        self.assertEqual(len(self.fake.calls), 1)
        self.assertEqual(self.manager.generation, 2)
        self.assertEqual((await self.manager.invoke(call())).status, "success")

    async def test_probe_then_reconnect(self):
        self.fake.peers[0].dead = True
        health = await self.manager.health()
        self.assertEqual(health["status"], "unavailable")
        self.assertEqual(self.manager.generation, 1)
        result = await self.manager.invoke(call())
        self.assertEqual(result.status, "success")
        self.assertEqual(self.manager.generation, 2)
        self.assertEqual(len(self.fake.calls), 1)
        self.assertFalse(result.additional_kwargs["mcp_recovery"]["retried"])

    async def test_failed_reconnect(self):
        self.fake.peers[0].dead = True
        self.fake.fail_connect = True
        result = await self.manager.invoke(call())
        error = json.loads(result.content)
        self.assertEqual(error["error_type"], "mcp_unavailable")
        self.assertTrue(error["infrastructure_failure"])
        self.assertEqual(len(self.fake.calls), 1)
        self.fake.fail_connect = False
        self.assertEqual((await self.manager.invoke(call())).status, "success")

    async def test_business_error_does_not_reconnect(self):
        self.fake.business_error = True
        result = await self.manager.invoke(call())
        self.assertEqual(result.status, "error")
        self.assertFalse(json.loads(result.content)["infrastructure_failure"])
        self.assertEqual(self.manager.generation, 1)

    async def test_cancel_waiter_during_tool(self):
        owner = self.manager.owner
        self.fake.pause = True
        task = asyncio.create_task(self.manager.invoke(call()))
        await asyncio.wait_for(self.fake.entered.wait(), 1)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertFalse(owner.done())
        self.fake.pause = False
        self.fake.release.set()
        result = await asyncio.wait_for(self.manager.invoke(call(call_id="test-2")), 2)
        self.assertEqual(result.status, "success")
        self.assertIs(owner, self.manager.owner)
        self.assertEqual(self.manager.generation, 1)

    async def test_nested_transport_error(self):
        self.assertTrue(is_transport_error(ExceptionGroup("peer", [anyio.ClosedResourceError()])))
        self.assertFalse(is_transport_error(ExceptionGroup("mixed", [anyio.ClosedResourceError(), ValueError()])))

    async def test_unknown_execution_summary(self):
        summary = ResourceTracker.summarize([{"event_type": "tool", "tool_name": "get_video_info",
                                             "kind": "business", "executed": None, "status": "failed"}])
        self.assertEqual(summary["business_tool_executions"], 0)
        self.assertEqual(summary["tool_statistics"]["get_video_info"]["failed"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
