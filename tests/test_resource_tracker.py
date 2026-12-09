
import json
import tempfile
import unittest

from pathlib import Path

from observability.resource_tracker import (
    ResourceTracker
)


class TestResourceTracker(unittest.TestCase):

    def test_usage_normalization(self):

        controller_usage = {
            "input_tokens": 100,
            "output_tokens": 20,
            "total_tokens": 120,
            "input_token_details": {
                "cache_read": 50
            }
        }

        usage = ResourceTracker.normalize_usage(
            controller_usage
        )

        self.assertEqual(
            usage["total_tokens"], 120
        )

        self.assertEqual(
            usage["cached_tokens"], 50
        )

        self.assertIsNone(
            usage["image_tokens"]
        )

    def test_task_aggregation(self):

        with tempfile.TemporaryDirectory() as tmp:

            tracker = ResourceTracker(tmp)

            tracker.start_session("test_session")

            tracker.start_task("test query")

            tracker.record(
                "controller",
                status="success",
                latency_seconds=1.0,
                usage={
                    "input_tokens": 100,
                    "output_tokens": 20,
                    "total_tokens": 120
                }
            )

            tracker.record(
                "tool",
                tool_name="example",
                kind="auto_recovery",
                status="rejected",
                executed=False,
                newly_loaded=["example"],
                latency_seconds=0.001
            )

            tracker.record(
                "tool",
                tool_name="example",
                kind="business",
                status="success",
                executed=True,
                latency_seconds=0.1
            )

            tracker.record(
                "expert",
                model="example_model",
                status="success",
                latency_seconds=0.5,
                usage={
                    "input_tokens": 50,
                    "output_tokens": 10,
                    "total_tokens": 60,
                    "image_tokens": 30
                }
            )

            path = tracker.finish_task(
                status="completed",
                answer="done"
            )

            report = json.loads(
                path.read_text(
                    encoding="utf-8"
                )
            )

            summary = report["summary"]

            self.assertEqual(
                summary["model_tokens_reported"],
                180
            )

            self.assertEqual(
                summary["tool_attempts"],
                2
            )

            self.assertEqual(
                summary["business_tool_executions"],
                1
            )

            self.assertEqual(
                summary["discovery"][
                    "automatic_recoveries"
                ],
                1
            )

            self.assertEqual(
                summary["experts"]["image_tokens"],
                30
            )

    def test_failed_task(self):

        with tempfile.TemporaryDirectory() as tmp:

            tracker = ResourceTracker(tmp)

            tracker.start_session("failed_session")

            tracker.start_task("failed task")

            tracker.record(
                "controller",
                status="failed",
                usage={},
                latency_seconds=1.0
            )

            path = tracker.finish_task(
                status="failed",
                error={
                    "type": "RuntimeError",
                    "message": "test error"
                }
            )

            report = json.loads(
                path.read_text(
                    encoding="utf-8"
                )
            )

            self.assertEqual(
                report["status"], "failed"
            )

            self.assertFalse(
                report["summary"][
                    "model_usage_complete"
                ]
            )

            self.assertTrue(
                Path(path).exists()
            )


if __name__ == "__main__":

    unittest.main()
