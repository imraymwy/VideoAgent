import json
import os
import tempfile
import unittest
from unittest.mock import patch

from langchain_core.messages import AIMessage
from langchain_core.tools import tool

from agent.dynamic_tool_agent import DynamicToolAgent
from agent.subtask_plan import transition
from agent.task_control import resolve
from observability.resource_tracker import ResourceTracker


class SubtaskPlanTests(unittest.IsolatedAsyncioTestCase):
    def test_boundary_validation(self):
        plan, active = transition("plan_subtasks", {"steps":[{"id":"x","requirement":"identify","acceptance":"observed identity"}]}, [], "", {})
        result = dict(task_id=active, outcome="supported", finding="possible match", evidence=["E1"])
        with self.assertRaises(ValueError):
            transition("submit_subtask", result, plan, active, {"E1":{"status":"candidate"}})
        with self.assertRaises(ValueError):
            transition("submit_subtask", dict(result, task_id="other"), plan, active, {})
        blocked, active = transition("submit_subtask", dict(result, outcome="blocked", evidence=[]), plan, active, {})
        revised, active = transition("revise_subtask", dict(task_id=active, decision="retry", reason="unclear", next_action="compare another view"), blocked, active, {})
        self.assertEqual(active, "x")
        self.assertEqual(revised[0]["status"], "pending")
        self.assertEqual(len(revised[0]["attempts"]), 2)
        self.assertFalse(plan[0]["attempts"])

    def test_partial_finding_requires_a_gap_and_evidence_to_close(self):
        bank = {key: {"status":"answered"} for key in ("E1","E2")}
        plan, active = transition("plan_subtasks", {"steps":[dict(id="a", requirement="Compare", acceptance="Identify both")]}, [], "", bank)
        result = dict(task_id=active, outcome="partially_supported", finding="First identified", evidence=["E1"])
        with self.assertRaises(ValueError):
            transition("submit_subtask", result, plan, active, bank)
        plan, active = transition("submit_subtask", dict(result, open_question="Second identity?"), plan, active, bank)
        deferred, final = transition("revise_subtask", dict(task_id=active, decision="defer", reason="No second view"), plan, active, bank)
        self.assertFalse(final)
        self.assertEqual(deferred[0]["open_question"], "Second identity?")
        plan, active = transition("revise_subtask", dict(task_id=active, decision="retry", reason="Different view", next_action="Inspect second view"), plan, active, bank)
        resolved = dict(result, outcome="supported", finding="Both identified")
        with self.assertRaises(ValueError):
            transition("submit_subtask", resolved, plan, active, bank)
        plan, active = transition("submit_subtask", dict(resolved, evidence=["E1","E2"]), plan, active, bank)
        self.assertFalse(active)
        self.assertEqual(plan[0]["open_question"], "")

    def test_cross_time_claim_requires_traceable_distinguishing_detail(self):
        bank = {k:dict(tool="visual_question_answer",status="answered",seconds=t,observation=text)
                for k,t,text in [("E1",1,"A tag is visible."),("E2",5,"The same red tag is visible.")]}
        plan, active = transition("plan_subtasks", {"steps":[dict(id="s",requirement="Compare",acceptance="Verify identity",temporal=True)]}, [], "", bank)
        result = dict(task_id=active,outcome="supported",finding="Same tag",evidence=list(bank))
        with self.assertRaises(ValueError):
            transition("submit_subtask", result, plan, active, bank)
        check = dict(before_id="E1",after_id="E2",alternative="Another object",distinguishing_id="E2",
                     observed_detail="imaginary feature",explanation="Compare the tag")
        with self.assertRaises(ValueError):
            transition("submit_subtask", dict(result,temporal_support=check), plan, active, bank)
        rows, _ = transition("submit_subtask", dict(result,temporal_support=dict(check,observed_detail="red tag")),plan,active,bank)
        self.assertEqual(rows[0]["status"], "supported")

    def test_corrected_snapshot_comparison_reuses_verified_observations(self):
        bank = {key: dict(tool="visual_question_answer", status="answered", seconds=t)
                for key, t in [("E1", 5), ("E2", 317)]}
        step = dict(id="compare", requirement="Compare the two views",
                    acceptance="Track their transition", temporal=True)
        plan, active = transition("plan_subtasks", {"steps": [step]}, [], "", bank)
        evidence = dict(task_id=active, finding="Sky and trees versus animals", evidence=list(bank))
        plan, active = transition("submit_subtask", dict(evidence, outcome="partially_supported",
                                  open_question="What happened between the observations?"), plan, active, bank)
        plan, active = transition("revise_subtask", dict(task_id=active, decision="retry",
                                  reason="The request concerns the two endpoints",
                                  next_action="Compare the verified frames", revised_temporal=False,
                                  revised_acceptance="Describe visible differences"), plan, active, bank)
        plan, active = transition("submit_subtask", dict(evidence, outcome="supported"), plan, active, bank)
        self.assertFalse(active)
        self.assertEqual(plan[0]["requirement"], step["requirement"])
        self.assertTrue(plan[0]["attempts"][1]["previous_temporal"])

    def test_prose_before_rooted_video_path(self):
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            videos = root / "data/videos"
            videos.mkdir(parents=True)
            (videos / "my clip.mp4").touch()
            with patch("agent.task_control.PROJECT_ROOT", root), patch("agent.task_control.VIDEO_ROOT", videos):
                self.assertEqual(resolve("请分析 data/videos/my clip.mp4，比较两个画面"),
                                 ("data/videos/my clip.mp4", ""))
                self.assertFalse(resolve("请分析 data/videos/../outside.mp4")[0])

    def test_judge_quote_is_extracted_from_report(self):
        from evaluation.score_adaptive import materialize_quote
        lines = ["actual report wording"]
        self.assertEqual(materialize_quote({"line":1,"quote":"invented"}, lines, True), lines[0])
        for number in [True, 0, 2, None]:
            with self.assertRaises(ValueError):
                materialize_quote({"line":number},lines,True)
        self.assertEqual(materialize_quote({"line":None},lines,False), "")

    def test_window_review_before_deferral(self):
        bank = {f"E{i}": dict(tool="visual_question_answer", status="answered", seconds=i)
                for i in (1, 3, 5, 7)}
        bank["candidate"] = dict(tool="search_video", status="candidate", seconds=4)
        plan, active = transition("plan_subtasks", {"steps":[dict(id="a", requirement="Compare", acceptance="Observe change")]}, [], "", bank)
        result = dict(task_id="a", outcome="partially_supported", finding="Endpoints differ", evidence=["E1","E7"],
                      open_question="Any intermediate observations?", evidence_window=dict(start_seconds=3, end_seconds=5))
        plan, active = transition("submit_subtask", result, plan, active, bank)
        self.assertEqual(plan[0]["evidence_review"]["observation_ids"], ["E3","E5"])
        plan, _ = transition("revise_subtask", dict(task_id="a", decision="defer", reason="Transitions unseen",
                             remaining_question="What happened between the observed points?"), plan, active, bank)
        self.assertEqual(plan[0]["open_question"], "What happened between the observed points?")

    async def test_invalid_provider_arguments_are_not_replayed(self):
        malformed = AIMessage(content="", invalid_tool_calls=[
            dict(name="plan_subtasks",args="{",id="bad",error="invalid JSON")])
        replies = iter([malformed, AIMessage(content="hello")])
        class Model:
            def bind_tools(self, tools, **kwargs):
                return self

            async def ainvoke(self, messages):
                assert not any(getattr(m, "invalid_tool_calls", None) for m in messages)
                return next(replies)

        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, AGENT_EXECUTION_MODE="E"), patch("agent.dynamic_tool_agent.create_llm",return_value=Model()):
            agent = DynamicToolAgent([], tracker=ResourceTracker(directory))
            self.assertEqual(await agent.run("hello"), "hello")

    async def test_stalled_executor_defers_and_advances_without_retry_budget(self):
        def call(name, args, identifier):
            return AIMessage(content="", tool_calls=[dict(name=name, args=args, id=identifier)])

        steps = [dict(id=key, requirement=key, acceptance="confirmed") for key in ("a", "b")]
        replies = iter([
            call("plan_subtasks", {"steps": steps}, "plan"),
            call("write_todos", {"todos": []}, "outside_scope"),
            call("submit_subtask", dict(task_id="b", outcome="blocked", finding="no evidence", evidence=[]), "blocked"),
            AIMessage(content="Both findings remain unresolved."),
        ])

        class Model:
            def bind_tools(self, tools, **kwargs):
                return self

            async def ainvoke(self, messages):
                return next(replies)

        with tempfile.TemporaryDirectory() as directory, patch.dict(
            os.environ, AGENT_EXECUTION_MODE="E", AGENT_MAX_STALLED="1", AGENT_MAX_REPLANS="0"
        ), patch("agent.dynamic_tool_agent.create_llm", return_value=Model()):
            agent = DynamicToolAgent([], tracker=ResourceTracker(directory))
            await agent.run("Investigate both requirements")
            state = await agent.get_state()
            self.assertEqual([row["status"] for row in state["subtask_plan"]], ["deferred", "deferred"])
            self.assertEqual(state["llm_calls"], 4)
            self.assertFalse(state["todos"])
            self.assertEqual(state["completion_status"], "failed")

    async def test_graph_blocks_defers_continues_and_isolates(self):
        @tool
        def get_video_info() -> str:
            """Read video duration."""
            return json.dumps({"duration_seconds":5})

        def call(name, args, id):
            return AIMessage(content="", tool_calls=[dict(name=name, args=args, id=id)])

        steps = [dict(id="a", requirement="Identify character", acceptance="visible markings"),
                 dict(id="b", requirement="Measure length", acceptance="metadata")]
        replies = iter([
            call("plan_subtasks", {"steps":steps}, "plan"),
            call("submit_subtask", dict(task_id="a",outcome="blocked",finding="identity unclear",evidence=[]), "blocked"),
            call("revise_subtask", dict(task_id="a",decision="defer",reason="no usable image"), "defer"),
            call("get_video_info", {}, "meta"),
            call("submit_subtask", dict(task_id="b",outcome="supported",finding="five seconds",evidence=["E1"]), "done"),
            AIMessage(content="five seconds [E1]; identity unclear"), AIMessage(content="hello")
        ])
        class Model:
            def bind_tools(self, tools, **kwargs):
                return self

            async def ainvoke(self, messages):
                return next(replies)

        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, AGENT_EXECUTION_MODE="E", ENABLE_TOOL_RETRIEVAL="false"), patch("agent.dynamic_tool_agent.create_llm", return_value=Model()):
            agent = DynamicToolAgent([get_video_info], tracker=ResourceTracker(directory))
            await agent.run("Identify the character and duration")
            state = await agent.get_state()
            self.assertEqual(state["completion_status"], "partially_completed")
            self.assertEqual([s["status"] for s in state["subtask_plan"]], ["deferred","supported"])
            self.assertEqual(state["active_task_id"], "")
            self.assertEqual(await agent.run("hello"), "hello")
            self.assertFalse((await agent.get_state())["subtask_plan"])
