"""End-to-end graph routing with synthetic frame and VQA observations."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from langchain_core.messages import AIMessage
from langchain_core.tools import tool

from agent.dynamic_tool_agent import DynamicToolAgent
from observability.resource_tracker import ResourceTracker
from tests.test_static_control import Controller, call
from tools.path_utils import OUTPUT_ROOT, PROJECT_ROOT, VIDEO_ROOT


class FrameFallbackTests(unittest.IsolatedAsyncioTestCase):
    async def run_case(self, requested, *, failed=False, mismatched=False, frame_first=False):
        with tempfile.TemporaryDirectory(dir=VIDEO_ROOT) as videos, tempfile.TemporaryDirectory(dir=OUTPUT_ROOT / "frames") as out:
            source = Path(videos) / "clip.mp4"
            source.touch()
            video = str(source.relative_to(PROJECT_ROOT))
            image = str((Path(out) / "sample.jpg").relative_to(PROJECT_ROOT))
            actual = min(requested, 1.5)

            @tool
            def get_video_info(video_path: str) -> str:
                """Read test metadata."""
                return json.dumps(dict(video_path=video, fps=2, frame_count=4, duration_seconds=2))

            @tool
            def extract_frame_at_timestamp(video_path: str, timestamp_seconds: float) -> str:
                """Return a timestamped frame."""
                if timestamp_seconds >= 2:
                    return json.dumps({"error": "时间戳超出视频范围"})
                (PROJECT_ROOT / image).touch()
                return json.dumps(dict(video_path=video, image_path=image, timestamp_seconds=actual,
                                       frame_index=int(actual * 2)))

            @tool
            def visual_question_answer(image_paths: list[str], timestamps: list[float], question: str) -> str:
                """Inspect one supplied test image."""
                if failed:
                    return json.dumps({"status":"error", "error":"observation unavailable"})
                return json.dumps(dict(status="success", image_paths=[image], observation_count=1,
                                       observations=[dict(image_path=image, timestamp_seconds=0 if mismatched else actual,
                                                          status="answered", answer="桌上有一只杯子。")]))

            model = Controller()
            model.replies = [
                call("get_video_info", {"video_path":video}, "meta"),
                call("extract_frame_at_timestamp", {"video_path":video, "timestamp_seconds":actual}, "frame"),
                call("visual_question_answer", {"image_paths":[image],"timestamps":[actual],"question":"描述画面"}, "inspect"),
                AIMessage(content="普通回答" if requested < 2 else "整个视频只有一只杯子。"),
            ]
            if frame_first:
                model.replies = [call("extract_frame_at_timestamp", {"video_path":video, "timestamp_seconds":requested}, "outside")]
            with patch("agent.dynamic_tool_agent.create_llm", return_value=model), patch.dict("os.environ", TOOL_BINDING_MODE="static"):
                agent = DynamicToolAgent([get_video_info, extract_frame_at_timestamp, visual_question_answer],
                                         tracker=ResourceTracker(out))
                answer = await agent.run(f"{video} 第{requested}秒的画面是什么？")
                return answer, await agent.get_state()

    async def test_verified_fallback_skips_final_controller(self):
        answer, state = await self.run_case(3)
        self.assertIn("2.00 秒", answer)
        self.assertIn("第 3 秒超出", answer)
        self.assertIn("1.5 秒", answer)
        self.assertIn("桌上有一只杯子", answer)
        self.assertNotIn("整个视频", answer)
        self.assertEqual((state["completion_status"], state["llm_calls"]), ("completed", 1))

    async def test_range_error_fetches_current_video_metadata(self):
        answer, state = await self.run_case(3, frame_first=True)
        self.assertIn("最后一帧（1.5 秒", answer)
        self.assertEqual((state["completion_status"], state["llm_calls"], state["tool_calls"]), ("completed", 1, 4))

    async def test_failed_or_unmatched_observation(self):
        for options in (dict(failed=True), dict(mismatched=True)):
            with self.subTest(**options):
                answer, state = await self.run_case(2, **options)
                self.assertIn("第 2 秒超出", answer)
                self.assertNotIn("杯子", answer)
                self.assertEqual(state["completion_status"], "partially_completed")

    async def test_normal_frame_keeps_controller_answer(self):
        answer, state = await self.run_case(1)
        self.assertEqual(answer, "普通回答")
        self.assertEqual(state["llm_calls"], 4)
