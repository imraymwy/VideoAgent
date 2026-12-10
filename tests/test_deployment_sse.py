"""Exercise FastAPI's streaming generator with a controlled AgentService."""
import asyncio
import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

from api.main import chat_stream
from api.schemas import ChatRequest


class Streaming(unittest.IsolatedAsyncioTestCase):
    async def test_progress_heartbeat_and_errors(self):
        release = asyncio.Event()

        async def chat(session_id, message, event_sink):
            event_sink(dict(event_type="task_start"))
            event_sink(dict(event_type="controller", generated_tool_calls=[dict(tool_name="get_video_info")]))
            await release.wait()
            event_sink(dict(event_type="tool", tool_name="get_video_info", status="success"))
            return {"answer": "ok"}

        service = SimpleNamespace(has_session=AsyncMock(return_value=True), chat=chat)
        request = Mock()
        request.app.state.agent_service = service
        request.is_disconnected = AsyncMock(return_value=False)
        body = ChatRequest(session_id="test", message="test")
        response = await chat_stream(body, request)
        chunks = response.body_iterator
        for name in ("accepted", "start", "controller", "tool_requested"):
            self.assertTrue((await anext(chunks)).startswith(f"event: {name}\n"))
        self.assertEqual(await asyncio.wait_for(anext(chunks), 12), ": heartbeat\n\n")
        release.set()
        self.assertEqual([s.splitlines()[0] async for s in chunks],
                         ["event: tool_result", "event: answer", "event: done"])
        service.chat = AsyncMock(side_effect=RuntimeError("fixture"))
        response = await chat_stream(body, request)
        failed = [s async for s in response.body_iterator]
        self.assertEqual([s.splitlines()[0] for s in failed], ["event: accepted", "event: error", "event: done"])
        self.assertEqual(json.loads(failed[-1].splitlines()[1][6:])["status"], "failed")


if __name__ == "__main__":
    unittest.main()
