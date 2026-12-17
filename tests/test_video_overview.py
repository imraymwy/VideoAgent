import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from tools import path_utils
from tools.video_overview import inspect_window


class OverviewTests(unittest.TestCase):
    def test_aliases_require_a_unique_match(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(path_utils, "VIDEO_ROOT", Path(directory)):
            source = Path(directory) / "my_video.mp4"
            source.touch()
            self.assertEqual(source, path_utils.resolve_video_path("My Video.mp4"))
            (source.parent / "MY_VIDEO.mp4").touch()
            with self.assertRaises(FileNotFoundError):
                path_utils.resolve_video_path("My Video.mp4")
            with self.assertRaises(ValueError):
                path_utils.resolve_video_path("../my_video.mp4")

    def test_window_uses_decoded_timestamps(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "clip.mp4"
            writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48))
            try:
                for i in range(20):
                    writer.write(np.full((48, 64, 3), i*10, np.uint8))
            finally:
                writer.release()
            with patch("tools.video_overview.resolve_video_path", return_value=source), \
                 patch("tools.video_overview.OUTPUT_ROOT", root), patch("tools.video_overview.PROJECT_ROOT", root), \
                 patch("tools.video_overview.VLMClient") as model:
                model.return_value.select_panels.return_value = {"panels":[{"id":1},{"id":2},{"id":999}]}
                output = inspect_window("clip.mp4", "describe", 0.7, 1.4)
                self.assertEqual(output["status"], "success")
                times = [p["seconds"] for p in output["candidates"]]
                self.assertEqual(len(times), 2)
                self.assertEqual(times, sorted(set(times)))
                self.assertGreaterEqual(min(times), 0.7)
                self.assertLess(max(times), 1.4)
                self.assertTrue((root/output["sheets"][0]).is_file())


class EventEvidenceTests(unittest.IsolatedAsyncioTestCase):
    async def test_mcp_contracts_separate_search_and_verification(self):
        from mcp_servers.vision_server import mcp
        schemas = {tool.name: tool.inputSchema for tool in await mcp.list_tools()}
        search = schemas["retrieve_video_frames"]
        self.assertEqual(set(search["required"]), {"video_path", "query"})
        verify = schemas["visual_question_answer"]
        self.assertEqual(set(verify["properties"]), {"image_paths", "timestamps", "question"})
        self.assertEqual(set(verify["required"]), set(verify["properties"]))

    async def test_event_inspects_real_frames_around_ranked_lead(self):
        import json
        from langchain_core.messages import HumanMessage, ToolMessage
        from agent.deep_agent import OverviewEvidence

        calls = []

        async def invoke(call):
            calls.append(call)
            if len(calls) == 1:
                payload = {"start_seconds": 0, "end_seconds": 100, "sampled_frames": 50,
                           "candidates": [{"seconds": 41, "image_path": "coarse.jpg"}]}
            elif len(calls) == 2:
                payload = {"frames": [{"timestamp_seconds": 40.5, "image_path": "local.jpg"}]}
            else:
                payload = {}
            return ToolMessage(content=json.dumps(payload), tool_call_id=call["id"], name=call["name"])

        state = {"active_video": "clip.mp4", "messages": [HumanMessage(content="谁被弹飞了？")]}
        await OverviewEvidence(invoke).abefore_agent(state, None)
        self.assertEqual([c["name"] for c in calls], ["retrieve_video_frames", "extract_frames", "visual_question_answer"])
        self.assertEqual((calls[1]["args"]["start_seconds"], calls[1]["args"]["end_seconds"]), (39, 43))
        self.assertEqual(calls[2]["args"]["timestamps"], [40.5])
        self.assertEqual(calls[2]["args"]["image_paths"], ["local.jpg"])
