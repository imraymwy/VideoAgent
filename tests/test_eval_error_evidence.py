import unittest

from langchain_core.messages import ToolMessage

from evaluation.trace_adapter import (
    adapt,
    extract_text_content,
    classify_tool_error,
)


class ErrorEvidenceTests(unittest.TestCase):

    def test_extract_text(self):

        content = [
            {
                "type": "text",
                "text": "视频文件不存在"
            },
            {
                "type": "image",
                "data": "image_payload"
            }
        ]

        self.assertEqual(
            extract_text_content(content),
            "视频文件不存在"
        )

    def test_error_classification(self):

        samples = [
            (
                "视频文件不存在",
                "file_not_found"
            ),
            (
                "timestamp_seconds Field required",
                "argument_validation_error"
            ),
            (
                "Permission denied",
                "permission_denied"
            ),
            (
                "ClosedResourceError",
                "transport_error"
            ),
        ]

        for message, expected in samples:

            with self.subTest(message=message):

                self.assertEqual(
                    classify_tool_error(message),
                    expected
                )

    def test_failed_tool_evidence(self):

        raw = {
            "events": [
                {
                    "event_type": "tool",
                    "tool_call_id": "call_1",
                    "tool_name": "get_video_info",
                    "kind": "business",
                    "status": "failed",
                    "executed": None,
                    "submitted": True
                }
            ]
        }

        message = ToolMessage(
            content=[
                {
                    "type": "text",
                    "text": (
                        "Error executing tool "
                        "get_video_info: 视频文件不存在"
                    )
                }
            ],
            tool_call_id="call_1"
        )

        result = adapt(raw, [message])

        call = result["calls"][0]

        self.assertEqual(
            call["tool_error_type"],
            "file_not_found"
        )

        self.assertIn(
            "视频文件不存在",
            call["tool_error_message"]
        )

        self.assertIsNone(
            call["executed"]
        )

    def test_missing_observation_stays_unknown(self):

        raw = {
            "events": [
                {
                    "event_type": "tool",
                    "tool_call_id": "call_1",
                    "tool_name": "get_video_info",
                    "kind": "business",
                    "status": "failed",
                    "executed": None
                }
            ]
        }

        result = adapt(raw, [])

        call = result["calls"][0]

        self.assertIsNone(
            call["tool_error_message"]
        )

        self.assertIsNone(
            call["tool_error_type"]
        )


if __name__ == "__main__":
    unittest.main()