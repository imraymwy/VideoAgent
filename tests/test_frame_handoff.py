import asyncio
import json
import tempfile
import unittest
from pathlib import Path

from langchain_core.messages import ToolMessage

from agent.frame_handoff import approved_paths, prepare_calls
from agent.goal_tracking import candidate_checks, collect_evidence


class FrameHandoffTests(unittest.IsolatedAsyncioTestCase):
    def test_fix_parameters_then_split(self):
        root = Path("/example/run")
        frames = {str(root / "frames" / f"{i}.jpg"): i for i in range(18)}
        call = dict(name="visual_question_answer", id="q",
                    args=dict(image_paths=[Path(p).name for p in frames], question="compare"))
        batches = prepare_calls([call], frames, root)
        self.assertEqual([len(b["args"]["image_paths"]) for b in batches], [8, 8, 2])
        self.assertEqual([p for b in batches for p in b["args"]["image_paths"]], list(frames))
        self.assertEqual([t for b in batches for t in b["args"]["timestamps"]], list(frames.values()))
        self.assertEqual(len({b["id"] for b in batches}), 3)

    async def test_permission_is_scoped_to_human_staged_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = str(root / "outside.jpg")
            with self.assertRaises(ValueError):
                await approved_paths([path], {}, root, 1)
            task = asyncio.create_task(approved_paths([path], {path: 3}, root, 3))
            await asyncio.sleep(0.05)
            target = next((root / "frames/approved").iterdir()) / "approved.jpg"
            target.write_bytes(b"test")
            self.assertEqual(await task, [str(target)])
            with self.assertRaises(PermissionError):
                await approved_paths([path], {path: 3}, root, 0)

    def test_search_gap_survives_until_visual_observation(self):
        bank = {}
        def observe(name, result):
            collect_evidence(bank, ToolMessage(name=name, tool_call_id=name,
                             content=json.dumps(result)), {})
        row = dict(image_path="a.jpg", timestamp_seconds=3)
        observe("search_video", dict(query="movement", results=[row]))
        self.assertEqual(candidate_checks(bank)[0]["observations"], [])
        observe("visual_question_answer", dict(observations=[dict(row, answer="running", status="answered")]))
        self.assertEqual(candidate_checks(bank)[0]["observations"], ["E2"])
