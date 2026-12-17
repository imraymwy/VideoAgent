import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import av

from mcp_servers.vision_server import mcp
from observability.resource_tracker import ResourceTracker
from tools import video_qa


class NativeVideoTests(unittest.IsolatedAsyncioTestCase):
    async def test_mcp_contract(self):
        tools = {tool.name: tool.inputSchema for tool in await mcp.list_tools()}
        self.assertEqual(set(tools["video_question_answer"]["required"]),
                         {"video_path", "question", "start_seconds", "end_seconds"})
        self.assertIn("extract_video_clip", tools)

    def test_real_frame_mapping_budget_and_fallback(self):
        with tempfile.TemporaryDirectory(dir=video_qa.PROJECT_ROOT) as root, patch.object(
                video_qa, "OUTPUT_ROOT", Path(root)), patch.object(video_qa, "VLMClient") as client:
            result = video_qa.video_question_answer("test.mp4", 1.013, 1.9, "Describe motion")
            client.assert_not_called()
            self.assertEqual(result["mode"], "native_video_unavailable")
            self.assertEqual(result["fallback"]["tools"], ["extract_frames", "visual_question_answer"])
            with av.open(str(video_qa.PROJECT_ROOT / result["clip_path"])) as container:
                times = [float(f.pts*f.time_base) for f in container.decode(video=0)]
            self.assertAlmostEqual(times[0], 0)
            self.assertAlmostEqual(result["source_start_seconds"], 1.04)
            self.assertAlmostEqual(times[-1] + result["source_start_seconds"], result["source_last_frame_seconds"])
            with self.assertRaises(ValueError):
                video_qa.extract_video_clip("test.mp4", 0, 120)
            with patch.object(video_qa, "MAX_CLIP_BYTES", 10), self.assertRaises(ValueError):
                video_qa.extract_video_clip("test.mp4", 0, 2)
            self.assertEqual(len(list(Path(root).rglob("*.mp4"))), 1)

    def test_video_usage_subset(self):
        usage = ResourceTracker.normalize_usage({"prompt_tokens": 100, "completion_tokens": 2,
                                                "prompt_tokens_details": {"video_tokens": 80}})
        summary = ResourceTracker.aggregate_model_events([{"usage": usage}])
        self.assertEqual(summary["video_tokens"], 80)
        self.assertEqual(summary["total_tokens"], 102)
