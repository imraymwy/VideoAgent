import json
import unittest
from unittest.mock import patch

from tools import exploration as ex
from tools.path_utils import resolve_video_path


class ExplorationTests(unittest.TestCase):
    def test_temporal_bounds(self):
        path = resolve_video_path("phase2_shapes_v1.mp4")
        identity = ex.identity(path)
        sample = lambda a,b,n: ex.sample_pts(path,a,b,.01,n,identity)
        self.assertEqual([r["timestamp_seconds"] for r in sample(59.1,65,4)], [59.2,59.4,59.6,59.8])
        self.assertEqual(sample(.01,.1,4),[])
        self.assertEqual(len(sample(0,.05,8)),1)
        self.assertEqual(ex.subdivisions(0,3,3),[(0,1),(1,2),(2,3)])

    def test_merge_refine_and_reuse(self):
        path = resolve_video_path("phase2_shapes_v1.mp4")
        vid = ex.identity(path)
        rows = [dict(video_id=vid,start_seconds=i,end_seconds=i+1,retrieval_rank=i+1,
                     retrieval_score=1,branch_ranks={},segment_id=str(i)) for i in range(2)]
        branches = [dict(mode=m,index_id=m,results=rows) for m in ("visual","hybrid")]
        with self.assertRaises(ValueError):
            ex.merge_candidates("wrong",branches)
        state = ex.begin(path.name,"visible target",branches,4,3)
        self.assertEqual(len(state["candidate_intervals"][0]["sources"]),2)
        task = state["task_id"]

        def verify(paths,times,question):
            return dict(status="success",observations=[dict(image_path=p,timestamp_seconds=t,
                        status="answered",answer="relevant | clearly visible") for p,t in zip(paths,times)])

        with patch.object(ex,"visual_question_answer",side_effect=verify) as qa:
            ex.observe(task,0,1,frames=1)
            self.assertTrue(ex.observe(task,0,1,frames=1)["cached"])
            with self.assertRaises(ValueError):
                ex.observe(task,0,.5,frames=1,refine=True)
            ex.observe(task,1,2,frames=1)
            result = ex.observe(task,0,.5,frames=2,refine=True)
            self.assertEqual(result["state"]["sampled_frames"],4)
            self.assertEqual(qa.call_count,3)
            self.assertEqual(ex.observe(task,0,.25,frames=1)["status"],"partial")

    def test_uncertain_native(self):
        path = resolve_video_path("phase2_shapes_v1.mp4")
        task = ex.begin(path.name,"target",[],2,2)["task_id"]
        with patch.object(ex,"video_question_answer",return_value=dict(status="partial")):
            result = ex.observe(task,0,1,mode="native")
        self.assertEqual(result["observation"]["verdict"],"uncertain")
        self.assertEqual(ex.label("relevant? maybe"),"uncertain")


class MCPExplorationTest(unittest.IsolatedAsyncioTestCase):
    async def test_independent_tools_over_stdio(self):
        from clients.mcp_connection_manager import MCPConnectionManager
        from langchain_core.messages import ToolMessage

        manager = MCPConnectionManager()
        await manager.start()
        try:
            async def call(name, args):
                message = await manager.invoke(dict(name=name, id=name, args=args))
                self.assertIsInstance(message,ToolMessage)
                self.assertEqual(message.status,"success")
                payload = message.content
                if isinstance(payload,list):
                    payload = payload[0]["text"]
                return json.loads(payload)
            state = await call("begin_exploration",dict(video_path="phase2_shapes_v1.mp4",query="target",branches=[]))
            result = await call("observe_interval",dict(task_id=state["task_id"],start=.01,end=.02))
            self.assertEqual(result["observation"]["verdict"],"uncertain")
            self.assertEqual(result["state"]["visual_calls"],0)
        finally:
            await manager.close()
