import unittest
from unittest.mock import patch

import faiss
import numpy as np

from tools.video_tools import FrameSampler


class SamplingTests(unittest.TestCase):
    def test_last_frame_sequential_retry(self):
        from unittest.mock import MagicMock
        from tools.path_utils import VIDEO_ROOT
        from tools.video_tools import extract_frames
        import cv2
        cap = MagicMock()
        cap.get.side_effect = lambda prop: 2 if prop == cv2.CAP_PROP_FPS else 3
        cap.set.side_effect = [True, False, True]
        cap.read.return_value = (True, np.zeros((8, 8, 3), dtype=np.uint8))
        with patch("tools.video_tools.cv2.VideoCapture", return_value=cap), patch(
            "tools.video_tools.resolve_video_path", return_value=VIDEO_ROOT / "test.mp4"
        ), patch("tools.video_tools.cv2.imwrite", return_value=True):
            data = extract_frames("test.mp4", sampling_mode="budget_full")
        self.assertEqual([x["frame_index"] for x in data["frames"]], [0, 2])
        self.assertTrue(data["sampling_complete"])
        cap.release.assert_called_once()

    def test_budget_full_ranges(self):
        from tools.video_tools import plan_frame_indices, resolve_frame_range
        for stop, budget, count in [(38074, 100, 100), (38074, 600, 600),
                                    (61, 100, 2), (1, 100, 1)]:
            first, end, _ = resolve_frame_range(60, stop, end_seconds=round(stop / 60, 2)
                                                if stop == 38074 else None)
            ids, truncated = plan_frame_indices(first, end, 60, 1, budget, "budget_full")
            self.assertEqual((len(ids), ids[0], ids[-1]), (count, 0, stop - 1))
            self.assertFalse(truncated)
        with self.assertRaises(ValueError):
            resolve_frame_range(60, 600, 8, 7)

    def test_uniform_exclusions_refill(self):
        ids, _ = FrameSampler.select(None, 0, 10, 1, 1, 3, "uniform", {0, 5}, None)
        self.assertEqual(ids, [1, 4, 9])

    def test_dense_rate_and_budget(self):
        ids, truncated = FrameSampler.select(None, 10, 30, 10, 1, 3, "local_dense", set(), 2)
        self.assertTrue(truncated)
        self.assertEqual(ids, [10, 15, 25])

    def test_exhausted_range(self):
        ids, _ = FrameSampler.select(None, 5, 6, 2, 1, 1, "uniform", {5}, None)
        self.assertEqual(ids, [])

    def test_change_prefers_transition(self):
        class Capture:
            def set(self, prop, i):
                self.i = i
                return True

            def read(self):
                return True, np.full((32, 48, 3), 255 * (self.i >= 4), dtype=np.uint8)

        ids, _ = FrameSampler.select(Capture(), 0, 8, 1, 1, 2, "change_aware", set(), None)
        self.assertIn(4, ids)

    def test_local_multiquery_retrieval(self):
        import json
        import tempfile
        from pathlib import Path
        from retrieval.video_index import search_video

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            directory = root / "index"
            directory.mkdir()
            source = root / "video"
            source.touch()
            index = faiss.IndexFlatIP(2)
            index.add(np.array([[1, 0], [1, 0], [0, 1], [-1, 0]], dtype="float32"))
            faiss.write_index(index, str(directory / "vectors.faiss"))
            frames = [dict(frame_index=i, timestamp_seconds=i, image_path=str(i)) for i in range(4)]
            metadata = dict(video_path="video", source_size=0, source_mtime_ns=source.stat().st_mtime_ns,
                            indexed_frames=4, fps=1, frames=frames)
            (directory / "metadata.json").write_text(json.dumps(metadata))
            with patch("retrieval.video_index.INDEX_ROOT", root), patch(
                "retrieval.video_index.resolve_video_path", return_value=source
            ), patch("models.clip_encoder.get_clip_encoder") as encoder:
                encoder.return_value.encode_text.return_value = np.eye(2, dtype="float32")
                hits = search_video("index", queries=["one", "two"], start_seconds=1,
                                    exclude_frame_indices=[1], top_k=2, diversity=.3)["results"]
            self.assertEqual([h["frame_index"] for h in hits], [2, 3])
            self.assertEqual(hits[0]["matched_query"], "two")
