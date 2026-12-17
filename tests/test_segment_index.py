import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import faiss
import numpy as np
from unittest.mock import Mock

from retrieval import segment_index as si


class Encoder:
    model = "mock"
    dimension = 2

    def encode(self, texts, usage_log=None):
        return np.array([[0, 1] if "blue" in text else [1, 0] for text in texts], dtype="float32")


class DocumentsTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=si.PROJECT_ROOT)
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.video = self.base / "one.mp4"
        self.video.write_bytes(b"one")
        for name, value in dict(ROOT=self.base/"docs", resolve_video_path=lambda p: self.base/Path(p).name,
                                get_video_info=lambda p: {"frame_count": 140, "fps": 10}, TextEncoder=Encoder).items():
            self.enterContext(patch.object(si, name, value))
        self.count = 0
        self._original_caption = si.caption

        def caption(row, path, events):
            self.count += 1
            events.append({"status": "success"})
            return ("red" if row["start_seconds"] == 0 else "blue"), [str(self.video)], "mock", "native"

        self.enterContext(patch.object(si, "caption", caption))

    def build(self, **changes):
        return si.build_segment_index(changes.pop("path", "one.mp4"), mode="text", **changes)

    def test_partial_resume_warm_search_and_isolation(self):
        first = self.build(max_caption_segments=1)
        self.assertEqual(first["status"], "partial")
        self.assertFalse((si.ROOT/(first["index_id"]+".json")).exists())
        full = self.build()
        self.assertEqual(self.count, 2)
        self.assertTrue(self.build()["cache_hit"])
        self.assertEqual(self.count, 2)
        result = si.search_segments(full["index_id"], "blue", "text", 1)["results"][0]
        self.assertEqual((result["start_seconds"], result["end_seconds"], result["status"]), (10,14,"candidate"))
        (self.base/"two.mp4").write_bytes(b"one")
        other = self.build(path="two.mp4")
        self.assertNotEqual(full["index_id"], other["index_id"])
        stamp=self.video.stat()
        self.video.write_bytes(b"two")
        os.utime(self.video, ns=(stamp.st_atime_ns,stamp.st_mtime_ns))
        with self.assertRaises(RuntimeError):
            si.search_segments(full["index_id"],"red","text")
        self.assertNotEqual(full["index_id"],self.build()["index_id"])

    def test_independent_embedding_and_caption_invalidation(self):
        self.build()
        with patch.dict(os.environ, TOOL_EMBEDDING_MODEL="v2"):
            self.assertTrue(self.build()["embedding_built"])
            self.assertEqual(self.count, 2)
        with patch.object(si, "PROMPT_VERSION", "v2"):
            self.assertFalse(self.build()["cache_hit"])
            self.assertEqual(self.count, 4)
        self.build(window_seconds=7)
        self.assertEqual(self.count, 6)

    def test_failed_segment_never_published(self):
        with patch.object(si, "caption", side_effect=ValueError("failure")):
            result = self.build()
        self.assertEqual(result["status"], "partial")
        self.assertEqual(len(result["failed_segments"]), 2)
        self.assertEqual(self.build()["status"], "success")

    def test_fair_retry_and_cached_artifact(self):
        original = si.caption
        def fail_first(row, path, calls):
            if row["start_seconds"] == 0:
                raise ValueError("bad window")
            return original(row, path, calls)
        with patch.object(si, "caption", fail_first):
            self.assertEqual(self.build(max_caption_segments=1)["caption_count"], 0)
            self.assertEqual(self.build(max_caption_segments=1)["caption_count"], 1)
        self.assertEqual(self.build(max_caption_segments=1)["caption_count"], 2)

    def test_rrf_uses_unique_segments_and_exact_scores(self):
        folder = self.base / "visual"
        folder.mkdir()
        vectors = faiss.IndexFlatIP(2)
        vectors.add(np.array([[1, 0], [0.9, 0.1], [0.2, 0.8]], dtype="float32"))
        faiss.write_index(vectors, str(folder / "vectors.faiss"))
        frames = [{"frame_index": i, "image_path": str(self.video)} for i in (0, 1, 11)]
        (folder / "metadata.json").write_text(json.dumps({"fps": 1, "frames": frames}))
        clip = Mock()
        clip.encode_text.return_value = np.array([[1, 0]], dtype="float32")
        import sys
        from types import SimpleNamespace
        with patch.dict(sys.modules, {"models.clip_encoder": SimpleNamespace(get_clip_encoder=lambda: clip)}), \
                patch.object(si, "INDEX_ROOT", self.base), \
                patch.object(si, "build_video_index", return_value={"index_id": "visual", "cache_hit": True}):
            index = si.build_segment_index("one.mp4", mode="hybrid")["index_id"]
            candidates = si.search_segments(index, "blue", "hybrid")["results"]
            self.assertEqual(len(candidates), 2)
            self.assertEqual(candidates[0]["branch_ranks"], {"visual": 1, "text": 2})
            self.assertAlmostEqual(candidates[0]["retrieval_score"], 1/61+1/62)
            self.assertEqual(candidates[0]["start_seconds"], 0)
            self.assertEqual(candidates[1]["start_seconds"], 10)

    def test_embedding_failure_resumes_without_new_captions(self):
        with patch.object(Encoder, "encode", side_effect=TimeoutError):
            failed = self.build()
        self.assertEqual(failed["status"], "partial")
        self.assertEqual(failed["embedding_error"], "TimeoutError")
        self.assertFalse((si.ROOT/(failed["index_id"]+".json")).exists())
        self.assertEqual(self.build()["status"], "success")
        self.assertEqual(self.count, 2)

    def test_fallback_binds_timestamps_and_keeps_candidate_status(self):
        original = self._original_caption
        selected = [{"image_path": "frame.jpg", "timestamp_seconds": 3.25}]
        fallback = {"status": "success", "visual_answer": "a square", "model": "mock", "usage": {}}
        with patch.object(si, "video_question_answer", return_value={"status": "partial"}), \
                patch.object(si, "extract_frames", return_value={"frames": selected}), \
                patch.object(si, "visual_question_answer", return_value=fallback) as qa:
            calls = []
            answer = original({"start_seconds": 0, "end_seconds": 10}, "video.mp4", calls)
            self.assertEqual(answer, ("a square", ["frame.jpg"], "mock", "multi_frame"))
            self.assertEqual([c["mode"] for c in calls], ["native", "multi_frame"])
            self.assertEqual(qa.call_args.args[:2], (["frame.jpg"], [3.25]))


if __name__ == "__main__":
    unittest.main()
