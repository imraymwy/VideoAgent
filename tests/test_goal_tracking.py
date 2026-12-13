import unittest
from copy import deepcopy

from langchain_core.messages import HumanMessage, ToolMessage

from agent.goal_tracking import collect_evidence, issues, read_original, validate_review


class GoalTracking(unittest.TestCase):
    def setUp(self):
        self.first = ToolMessage(name="visual_question_answer", tool_call_id="call-1",
            content='{"observations":[{"image_path":"a.jpg","timestamp_seconds":1,"answer":"One animal.","status":"answered"}]}')
        self.bank = {}
        collect_evidence(self.bank,self.first,{"image_paths":["a.jpg"]})
        self.review = dict(requirements=[dict(id="r",content="Identify participants",status="open",
            evidence=["E1"],reason="Identity unclear")],
            claims=[dict(id="c",content="One animal",kind="observation",requirements=["r"],evidence=["E1"])],
            gaps=[dict(id="g",requirement="r",question="Same animal later?",kind="missing",
                       claims=["c"],evidence=["E1"],status="open",reason="Need another view")],
            next_action="Compare a later view against E1", reason="Identity unclear")

    def test_recall_is_task_local(self):
        query = HumanMessage(content="task")
        self.assertEqual(read_original(self.bank,"E1",[query,self.first]),self.first.content)
        with self.assertRaises(ValueError):
            read_original(self.bank,"E1",[self.first,query])

    def test_gap_requires_fresh_observation(self):
        previous = validate_review(self.review,{},self.bank)
        revised = deepcopy(self.review)
        revised["requirements"][0].update(status="supported")
        revised["gaps"][0].update(status="resolved")
        revised.update(next_action="")
        with self.assertRaises(ValueError):
            validate_review(revised,previous,self.bank)
        collect_evidence(self.bank,self.first.model_copy(update={"tool_call_id":"call-2"}),{"image_paths":["b.jpg"]})
        revised["gaps"][0]["evidence"].append("E2")
        self.assertEqual(issues(validate_review(revised,previous,self.bank)), [])

    def test_dangling_evidence_and_disappearing_requirements(self):
        previous = validate_review(self.review,{},self.bank)
        revised = deepcopy(self.review)
        revised["claims"][0]["evidence"]=["E99"]
        with self.assertRaises(ValueError):
            validate_review(revised,previous,self.bank)
        revised=deepcopy(self.review)
        revised["requirements"][0]["content"]="narrower goal"
        with self.assertRaises(ValueError):
            validate_review(revised,previous,self.bank)

    def test_delta_keeps_open_requirements_and_gaps(self):
        first = validate_review(self.review, {}, self.bank)
        changed = deepcopy(self.review["requirements"][0])
        changed["status"] = "partially_supported"
        delta = {"requirements": [changed], "reason": "Need another view",
                 "next_action": "Compare a later view"}
        later = validate_review(delta, first, self.bank)
        self.assertEqual(later["claims"], first["claims"])
        self.assertEqual(later["gaps"], first["gaps"])
        self.assertTrue(issues(later))

    def test_focus_follows_the_selected_gap(self):
        self.review["gaps"].append(dict(self.review["gaps"][0], id="other"))
        ambiguous = validate_review(self.review, {}, self.bank)
        self.assertFalse(ambiguous["focus_gap"])
        self.review["focus_gap"] = "other"
        focused = validate_review(self.review, ambiguous, self.bank)
        collect_evidence(self.bank, self.first, {}, focused["focus_gap"])
        self.assertEqual(self.bank["E2"]["focus_gap"], "other")
        self.assertFalse(self.bank["E1"]["focus_gap"])
        self.review["focus_gap"] = "unknown"
        with self.assertRaises(ValueError):
            validate_review(self.review, focused, self.bank)

    def test_independent_note_survives_context_and_partial_delivery(self):
        from agent.dynamic_tool_agent import DynamicToolAgent
        from agent.goal_tracking import evidence_context, save_note
        args = dict(evidence_id="E1", assessment="One animal visible", open_question="Same animal later?")
        self.assertTrue(save_note(self.bank, args))
        self.assertFalse(save_note(self.bank, args))
        with self.assertRaises(ValueError):
            save_note(self.bank, dict(args, evidence_id="E99"))
        self.assertEqual(evidence_context(self.bank)["E1"]["note"]["assessment"], args["assessment"])
        state = dict(messages=[self.first], evidence_bank=self.bank)
        report = DynamicToolAgent.partial_result(state, "budget")["messages"][0].content
        for detail in ("[E1]", "a.jpg", "One animal.", args["assessment"], args["open_question"]):
            self.assertIn(detail, report)
        self.assertNotIn("tool_call_id", report)

    def test_duplicate_rendering_preserves_checkpoint_and_partial_answers(self):
        import json
        from agent.goal_tracking import reference_repeated_answers
        rendered, = reference_repeated_answers([self.first], self.bank)
        self.assertEqual(json.loads(rendered.content)["observations"][0]["answer"], "[E1]")
        self.assertEqual(rendered.tool_call_id, self.first.tool_call_id)
        self.assertIn("One animal.", read_original(self.bank, "E1", [self.first]))
        self.bank["E1"]["observation"] = "One"
        self.assertEqual(reference_repeated_answers([self.first], self.bank), [self.first])
