"""Task-local plan and evidence-linked outcomes for the optional E execution mode."""
from typing import Literal
from math import isfinite

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from tools.meta_tools import TodoText


class Step(BaseModel):
    id: TodoText
    requirement: TodoText
    acceptance: TodoText
    temporal: bool = Field(default=False, description="True only for claims about continuity, transitions or causality across time. Use false for a timestamped frame or a descriptive comparison of independent snapshots.")


class Plan(BaseModel):
    steps: list[Step] = Field(min_length=1, max_length=64)


@tool(args_schema=Plan)
def plan_subtasks(**kwargs) -> str:
    """Create ordered evidence-gathering subtasks covering all original deliverables. Give each an acceptance criterion. The final report is assembled after these steps."""
    return "Plan requested"


class EvidenceWindow(BaseModel):
    start_seconds: float = Field(ge=0, allow_inf_nan=False)
    end_seconds: float = Field(ge=0, allow_inf_nan=False)


def observations_in_window(bank, window=None):
    if window and window["end_seconds"] < window["start_seconds"]:
        raise ValueError("end_seconds must be at or after start_seconds")
    matches = {}
    for key, row in bank.items():
        time = row.get("seconds")
        if row.get("tool") != "visual_question_answer" or not isinstance(time, (float, int)) or not isfinite(time):
            continue
        if window and not window["start_seconds"] <= time <= window["end_seconds"]:
            continue
        if row.get("status") in {"answered", "uncertain"}:
            matches[key] = {k: row.get(k) for k in ("seconds", "path", "status", "observation")}
    return dict(sorted(matches.items(), key=lambda pair: pair[1]["seconds"]))


class TemporalSupport(BaseModel):
    before_id: TodoText
    after_id: TodoText
    alternative: TodoText
    distinguishing_id: TodoText
    observed_detail: TodoText = Field(description="Exact substring of the distinguishing observation")
    explanation: TodoText = Field(description="How this observed detail distinguishes the finding from the alternative")


def check_temporal_support(result, current, bank):
    cited = {eid: bank[eid] for eid in result["evidence"]}
    observations = observations_in_window(cited)
    if not current.get("temporal") and not result["temporal_support"]:
        return
    support = result["temporal_support"]
    if not support:
        raise ValueError("Cross-time acceptance needs temporal_support. If only endpoints are established, submit partially_supported with the open question.")
    for field in ("before_id", "after_id", "distinguishing_id"):
        row = observations.get(support[field])
        if not row or row["status"] != "answered":
            raise ValueError(f"{field} needs a cited, answered visual observation")
    if observations[support["before_id"]]["seconds"] >= observations[support["after_id"]]["seconds"]:
        raise ValueError("Cite the before and after observations in temporal order")
    detail = observations[support["distinguishing_id"]]["observation"] or ""
    if support["observed_detail"] not in detail:
        raise ValueError("Quote a literal detail from the distinguishing observation, or keep the conclusion partial")


@tool
def submit_subtask(task_id: str, outcome: Literal["supported", "partially_supported", "blocked"], finding: str, evidence: list[str], open_question: str = "", evidence_window: EvidenceWindow | None = None, temporal_support: TemporalSupport | None = None) -> str:
    """Assess the acceptance criterion. Use partially_supported when observations establish only part of it. Cite the established finding and put the specific unresolved question in open_question. For a temporal gap specify evidence_window in seconds so the planner receives observations in that interval. For cross-time supported conclusions supply temporal_support; two endpoints alone may leave the link unresolved."""
    return "Result requested"


@tool
def revise_subtask(task_id: str, decision: Literal["retry", "defer"], reason: str, next_action: str = "", remaining_question: str = "", revised_acceptance: str = "", revised_temporal: bool | None = None) -> str:
    """Review the returned observations. Retry with a different action or defer with a reason. On retry, correct a mistaken criterion with revised_acceptance and revised_temporal while preserving the original deliverable. Reuse verified evidence if it meets the corrected criterion."""
    return "Revision requested"


def advance(plan):
    return next((row["id"] for row in plan if row["status"] == "pending"), "")


def transition(name, args, plan, active, bank):
    rows = [dict(s) for s in plan]
    if name == plan_subtasks.name:
        if rows:
            raise ValueError("A plan already exists")
        steps = Plan.model_validate(args).steps
        if len({s.id for s in steps}) != len(steps):
            raise ValueError("Use distinct subtask IDs")
        rows = [dict(**s.model_dump(), status="pending", attempts=[]) for s in steps]
        return rows, advance(rows)
    current = next((s for s in rows if s["id"] == active), None)
    if not current or args.get("task_id") != active:
        raise ValueError(f"Only the active task {active!r} can change")
    if name == submit_subtask.name:
        result = submit_subtask.get_input_schema().model_validate(args).model_dump()
        if current["status"] != "pending" or not result["finding"].strip():
            raise ValueError("Submit a finding or blocker for the active pending task")
        if set(result["evidence"]) - bank.keys():
            raise ValueError("Use evidence IDs from this run")
        question = result["open_question"].strip()
        if result["outcome"] == "partially_supported" and not question:
            raise ValueError("State the specific open_question and cite what the observations establish")
        if result["outcome"] == "supported":
            check_temporal_support(result, current, bank)
        if result["outcome"] == "supported" and question:
            raise ValueError("An unresolved question requires partially_supported or blocked")
        if result["outcome"] == "supported" and current.get("open_question") and not (
            set(result["evidence"]) - set(current.get("evidence", []))
        ):
            raise ValueError("Cite additional evidence addressing the previously recorded open question")
        if result["outcome"] in {"supported", "partially_supported"} and not any(
            bank[k].get("status") not in {"candidate", "uncertain", "error"} for k in result["evidence"]
        ):
            raise ValueError("Supported outcomes need confirmed evidence")
        if result["outcome"] != "supported":
            window = result["evidence_window"]
            matches = observations_in_window(bank, window)
            current["evidence_review"] = {"window":window, "observation_ids":list(matches)}
        current.update(status=result["outcome"], finding=result["finding"], evidence=result["evidence"], open_question=question)
        current["attempts"] = [*current["attempts"], result]
        return rows, active if current["status"] in {"blocked", "partially_supported"} else advance(rows)
    revision = revise_subtask.get_input_schema().model_validate(args).model_dump()
    if current["status"] not in {"blocked", "partially_supported"} or not revision["reason"].strip():
        raise ValueError("A revision needs a recorded blocker and reason")
    if revision["decision"] == "retry":
        action = revision["next_action"].strip()
        criterion = revision["revised_acceptance"].strip()
        corrected = bool(criterion and (criterion != current["acceptance"] or
                         revision["revised_temporal"] not in (None, current.get("temporal", False))))
        if revision["revised_temporal"] is not None and not criterion:
            raise ValueError("Describe the revised acceptance criterion")
        if not action or (action == current.get("next_action") and not corrected):
            raise ValueError("Specify a different next action")
        if corrected:
            revision["previous_acceptance"] = current["acceptance"]
            revision["previous_temporal"] = current.get("temporal", False)
            current.update(acceptance=criterion, open_question="")
            if revision["revised_temporal"] is not None:
                current["temporal"] = revision["revised_temporal"]
        current.update(status="pending", next_action=action)
    else:
        current["status"] = "deferred"
    if revision["remaining_question"].strip():
        current["open_question"] = revision["remaining_question"].strip()
    current["attempts"] = [*current["attempts"], revision]
    return rows, active if current["status"] == "pending" else advance(rows)
