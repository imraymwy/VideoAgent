import unittest

from evaluation.metrics import (
    score,
    match_expected_error,
)

from tests.test_eval_framework import (
    tool,
    trace,
    turn,
)


class ScoringRegressionTests(unittest.TestCase):

    def test_missing_file_paraphrase(self):

        expected = [
            "不存在",
            "未找到",
            "找不到",
        ]

        positive = [
            "视频文件不存在。",
            "没有找到指定视频。",
            "视频文件未在系统中找到。",
            "无法找到指定的视频文件。",
            "Video file not found.",
        ]

        negative = [
            "视频文件存在，时长10秒。",
            "请确认视频是否存在。",
            "该视频并非不存在。",
            "视频时长无法确定。",
        ]

        for answer in positive:

            with self.subTest(answer=answer):

                self.assertTrue(
                    match_expected_error(
                        answer,
                        expected
                    )
                )

        for answer in negative:

            with self.subTest(answer=answer):

                self.assertFalse(
                    match_expected_error(
                        answer,
                        expected
                    )
                )


    def test_argument_self_correction(self):

        case = turn(
            required=["info"],
            args={
                "info": {
                    "video_path": "test.mp4"
                }
            }
        )

        failed_call = dict(
            tool("info", {}),
            status="failed",
            executed=None,
            submitted=True
        )

        correct_call = tool(
            "info",
            {"video_path": "test.mp4"},
            {"duration_seconds": 10}
        )

        result = score(
            case,
            trace(
                failed_call,
                correct_call,
                answer="10秒"
            )
        )

        self.assertTrue(
            result["tool_argument_score"]
        )

        self.assertTrue(
            result["task_success"]
        )

        self.assertEqual(
            result["argument_unknown_attempts"],
            1
        )

        self.assertIn(
            "info",
            result["argument_corrected_tools"]
        )


    def test_missing_required_tool(self):

        case = turn(
            required=["info"],
            args={
                "info": {
                    "video_path": "test.mp4"
                }
            }
        )

        result = score(
            case,
            trace(answer="10秒")
        )

        self.assertFalse(
            result["task_success"]
        )

        self.assertFalse(
            result["tool_trajectory_score"]
        )

        self.assertIsNone(
            result["tool_argument_score"]
        )

        self.assertEqual(
            result["primary_failure_type"],
            "tool_selection_error"
        )


    def test_successful_wrong_argument_not_ignored(self):

        case = turn(
            required=["info"],
            args={
                "info": {
                    "video_path": "test.mp4"
                }
            }
        )

        wrong = tool(
            "info",
            {"video_path": "traffic.mp4"},
            {"duration_seconds": 10}
        )

        correct = tool(
            "info",
            {"video_path": "test.mp4"},
            {"duration_seconds": 10}
        )

        result = score(
            case,
            trace(
                wrong,
                correct,
                answer="10秒"
            )
        )

        self.assertFalse(
            result["tool_argument_score"]
        )

        self.assertFalse(
            result["task_success"]
        )


if __name__ == "__main__":
    unittest.main()