"""Linux real stdio fault injection. Run: python -m tests.test_mcp_manager_fault_injection"""
import asyncio
import gc
import json
import os
import sys
import time
import unittest
from uuid import uuid4

import psutil

from clients.mcp_connection_manager import MCPConnectionManager


def owned_servers(token):
    # Only direct children with our per-test token and the production command.
    result = []
    for child in psutil.Process().children():
        try:
            if (child.cmdline() == [sys.executable, "-m", "mcp_servers.vision_server"]
                    and child.environ().get("VIDEOAGENT_FAULT_TEST") == token):
                result.append(child)
        except psutil.NoSuchProcess:
            continue
    return result


class RealFaultInjection(unittest.IsolatedAsyncioTestCase):
    async def video_info(self, manager, call_id):
        msg = await manager.invoke({"name": "get_video_info", "id": call_id,
                                    "args": {"video_path": "test.mp4"}})
        self.assertEqual(msg.status, "success", msg.content)
        self.assertEqual(msg.tool_call_id, call_id)
        data = json.loads(msg.content[0]["text"] if isinstance(msg.content, list) else msg.content)
        self.assertEqual(data, {"video_path": "data/videos/test.mp4", "fps": 25,
                                "frame_count": 250, "width": 640, "height": 480,
                                "duration_seconds": 10})
        recovery = msg.additional_kwargs["mcp_recovery"]
        print(call_id, data, recovery, flush=True)
        return recovery

    async def test_idle_disconnect_and_cleanup(self):
        manager = MCPConnectionManager()
        token = uuid4().hex
        key = "VIDEOAGENT_FAULT_TEST"
        prior = os.environ.get(key)
        loop = asyncio.get_running_loop()
        previous_handler = loop.get_exception_handler()
        baseline = asyncio.all_tasks()
        errors = []
        tracked = []
        os.environ[key] = token
        loop.set_exception_handler(lambda _, context: errors.append(context))
        try:
            try:
                async with asyncio.timeout(90):
                    await manager.start()
                    await self.video_info(manager, "before")
                    first, = owned_servers(token)
                    tracked.append(first)
                    generation = manager.generation
                    old_session = manager.session
                    old_tool = manager.raw_tools["get_video_info"]
                    self.assertFalse(manager.busy)
                    start = time.monotonic()
                    # psutil checks PID reuse before delivering the signal.
                    first.kill()
                    while first.is_running():
                        await asyncio.sleep(.01)
                    recovered = await self.video_info(manager, "recovered")
                    latency = time.monotonic() - start
                    second, = owned_servers(token)
                    tracked.append(second)
                    self.assertNotEqual(first.pid, second.pid)
                    self.assertEqual(manager.generation, generation + 1)
                    self.assertTrue(recovered["reconnected"])
                    self.assertIsNot(old_session, manager.session)
                    self.assertIsNot(old_tool, manager.raw_tools["get_video_info"])
                    followup = await self.video_info(manager, "followup")
                    self.assertEqual(followup, {"generation": generation + 1,
                                                "retried": False, "reconnected": False})
                    self.assertEqual(owned_servers(token), [second])
                    del old_session, old_tool
                    print(f"Case A PASS: generation {generation}->{manager.generation}, PID "
                          f"{first.pid}->{second.pid}, recovery {latency:.3f}s, reconnects=1", flush=True)
            except BaseException:
                print("Case A FAIL", flush=True)
                raise
            finally:
                try:
                    async with asyncio.timeout(30):
                        await manager.close()
                        gc.collect()
                        await asyncio.sleep(0)
                        self.assertTrue(manager.owner.done())
                        self.assertIsNone(manager.owner.exception())
                        self.assertFalse(manager.connected or manager.busy or manager.cleanup_failed)
                        self.assertIsNone(manager.session)
                        self.assertIsNone(manager.stack)
                        self.assertFalse(manager.raw_tools)
                        self.assertTrue(manager.queue.empty())
                        self.assertFalse([p.pid for p in tracked if p.is_running()])
                        self.assertFalse(owned_servers(token))
                        self.assertFalse(asyncio.all_tasks() - baseline)
                        self.assertFalse(errors, errors)
                        print("Case B PASS: children=0, active sessions=0, pending tasks=0, "
                              "unhandled loop errors=0", flush=True)
                except BaseException:
                    print("Case B FAIL", flush=True)
                    raise
        finally:
            loop.set_exception_handler(previous_handler)
            if prior is None:
                del os.environ[key]
            else:
                os.environ[key] = prior
            # Last resort only after checking manager.close() independently.
            for child in owned_servers(token):
                try:
                    child.kill()
                    async with asyncio.timeout(5):
                        while child.is_running():
                            await asyncio.sleep(.02)
                except psutil.NoSuchProcess:
                    pass


if __name__ == "__main__":
    unittest.main(verbosity=2)
