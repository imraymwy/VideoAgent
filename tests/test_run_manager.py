import asyncio
import tempfile
import unittest
from pathlib import Path

from api.run_manager import RunManager, SubmissionConflict


class RunManagerTests(unittest.IsolatedAsyncioTestCase):
    async def test_restart_queue_cancellation_and_idempotency(self):
        started = asyncio.Event()
        calls = []

        class Service:
            async def chat(self, session_id, message, *, event_sink, run_id, recovering):
                calls.append((message, recovering))
                event_sink({"event_type": "task_start"})
                started.set()
                if message == "first" and not recovering:
                    await asyncio.Event().wait()
                return {"answer": message}

        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "runs.db"
            service = Service()
            runs = RunManager(path, service)
            first = runs.submit("a", "first", "key")["run_id"]
            self.assertEqual(runs.submit("a", "first", "key")["run_id"], first)
            with self.assertRaises(SubmissionConflict):
                runs.submit("a", "different", "key")
            queued = runs.submit("b", "second", "key")["run_id"]
            stopped = runs.submit("b", "third", "other")["run_id"]
            runs.cancel(stopped)
            await asyncio.wait_for(started.wait(), 2)
            cursor = runs.events(first, 0)[-1]["seq"]
            await runs.close()
            runs = RunManager(path, service)
            try:
                async with asyncio.timeout(2):
                    while runs.get(queued)["status"] != "completed":
                        await asyncio.sleep(.01)
                self.assertEqual(calls, [("first", False), ("first", True), ("second", False)])
                self.assertEqual([row["name"] for row in runs.events(first, cursor)], ["start", "answer", "done"])
                self.assertEqual(runs.get(stopped)["status"], "cancelled")
                started.clear()
                active = runs.submit("a", "first", "again")["run_id"]
                await asyncio.wait_for(started.wait(), 2)
                runs.cancel(active)
                async with asyncio.timeout(2):
                    while runs.get(active)["status"] != "cancelled":
                        await asyncio.sleep(.01)
                self.assertEqual(runs.events(active, 0)[-1]["name"], "done")
            finally:
                await runs.close()
