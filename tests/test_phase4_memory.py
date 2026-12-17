import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from memory.context import project
from memory.session import SessionMemory
from memory.video import VideoMemory


class MemoryTests(unittest.TestCase):
    def test_status_scope_restart(self):
        with tempfile.TemporaryDirectory() as folder:
            store = VideoMemory(folder)
            for status in ("uncertain","candidate","rejected","error","observed"):
                args = ("version1","first","observe",status,[1,2],"model",{"density":1})
                eid = store.put(*args,status,"finding",[],{"raw":status})
                self.assertEqual(store.put(*args,status,"finding",[],{"raw":status}),eid)
                reopened = VideoMemory(folder)
                row = reopened.read("version1",eid)
                self.assertEqual(row["verification_status"],status)
                self.assertEqual(reopened.artifact("version1",row["raw_ref"]),{"raw":status})
                with self.assertRaises(KeyError):
                    reopened.artifact("version2",row["raw_ref"])
                self.assertEqual(reopened.lookup("version1","second",*args[2:]),eid if status=="observed" else None)
                self.assertIsNone(reopened.lookup("version2","second",*args[2:]))
            mandatory = {"objective":"完整目标","evidence_ids":[eid],"unresolved":["where?"]}
            compact = project(store,"version1",{"data":"x"*30000},128,mandatory=mandatory)
            self.assertEqual(compact["evidence_ids"],[eid])
            self.assertEqual(store.artifact("version1",compact["artifact_ref"])["data"],"x"*30000)

    def test_checkpoint_directory(self):
        with tempfile.TemporaryDirectory() as folder:
            sessions = SessionMemory(VideoMemory(folder))
            sessions.activate("session","first_version","clip")
            first = sessions.current("session")
            sessions.activate("session","second_version","clip")
            self.assertNotEqual(sessions.current("session")[2],first[2])
            sessions.activate("session","first_version","clip")
            self.assertEqual(SessionMemory(VideoMemory(folder)).current("session"),first)


class ControllerTests(unittest.IsolatedAsyncioTestCase):
    async def test_sqlite_restart_and_switch(self):
        from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
        from langchain_core.language_models.fake_chat_models import FakeListChatModel
        from agent.deep_agent import VideoDeepAgent

        class Chat(FakeListChatModel):
            def bind_tools(self,tools,**kwargs):
                return self

        with tempfile.TemporaryDirectory() as folder, patch("agent.deep_agent.OUTPUT_ROOT",Path(folder)), \
             patch("agent.deep_agent.VideoMemory",side_effect=lambda:VideoMemory(folder)), \
             patch("agent.deep_agent.create_llm",side_effect=lambda:Chat(responses=["answer"])):
            for video, marker in (("phase2_shapes_v1.mp4","firstmarker"),("phase2_shapes_v1.mp4","second"),
                                  ("phase3_square_v1.mp4","third")):
                async with AsyncSqliteSaver.from_conn_string(folder+"/graph.db") as saver:
                    agent=VideoDeepAgent([],mcp_manager=None,thread_id="session",checkpointer=saver)
                    self.assertEqual(await agent.run(f"{video} {marker}",run_id=marker),"answer")
                    state=await agent.get_state()
                    self.assertEqual(state["task_memory"]["task_id"],marker)
                    self.assertEqual("firstmarker" in str(state["messages"]),marker!="third")


class ExplorationIntegration(unittest.TestCase):
    def test_actual_skip_changed_version_and_precision(self):
        from tools import exploration as ex
        from tools.path_utils import VIDEO_ROOT
        from shutil import copyfile
        with tempfile.TemporaryDirectory(dir=VIDEO_ROOT) as videos, tempfile.TemporaryDirectory() as output:
            path=Path(videos)/"fixture.mp4"
            copyfile(VIDEO_ROOT/"phase2_shapes_v1.mp4",path)
            def answer(paths,times,question):
                return dict(status="success",observations=[dict(image_path=p,timestamp_seconds=t,status="answered",
                            answer="relevant | visible") for p,t in zip(paths,times)])
            with patch.object(ex,"ROOT",Path(output)/"explore"),patch.object(ex,"visual_question_answer",side_effect=answer) as qa:
                def observe(frames):
                    task=ex.begin(str(path),"target",[],4,2)
                    return ex.observe(task["task_id"],0,1,frames=frames,reuse=True)
                first=observe(1)
                self.assertTrue(observe(1)["cached"])
                self.assertEqual(qa.call_count,1)
                self.assertFalse(observe(2)["cached"])
                copyfile(VIDEO_ROOT/"phase3_square_v1.mp4",path)
                changed=observe(1)
                self.assertFalse(changed["cached"])
                self.assertNotEqual(first["state"]["video_id"],changed["state"]["video_id"])
                self.assertEqual(qa.call_count,3)


class HistoryTests(unittest.IsolatedAsyncioTestCase):
    async def test_long_history_preserves_goal_and_artifact(self):
        from langchain.agents.middleware.types import ModelRequest
        from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
        from agent.deep_agent import bind_video
        task = {"video_id":"vid","objective":"find the event","evidence_ids":["abc"],
                "unresolved_questions":["which source frame?"],"constraints":["source PTS"]}
        original = [HumanMessage(content="earlier question"),AIMessage(content="old answer "*5000),
                    HumanMessage(content=task["objective"])]
        request = ModelRequest(model=None,messages=original,system_message=SystemMessage(content="system requirement"),
                               state={"task_memory":task,"todos":[]},tools=[])
        async def capture(req):
            return req
        with tempfile.TemporaryDirectory() as folder, patch("agent.deep_agent.VideoMemory",side_effect=lambda:VideoMemory(folder)):
            result=await bind_video.awrap_model_call(request,capture)
            import json
            retained=json.loads(result.system_message.content_blocks[-1]["text"])
            self.assertEqual(retained["task"],task)
            self.assertEqual(result.messages,[original[-1]])
            history=VideoMemory(folder).artifact("vid",retained["history"]["artifact_ref"])
            self.assertEqual(history[1]["content"],original[1].content)
