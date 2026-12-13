"""Task-local pointers into the checkpoint transcript and validated goal reviews."""
import json
from typing import Literal

from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import tool
from pydantic import BaseModel, ConfigDict, Field

from agent.state_manager import parse_tool_result


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    id: str = Field(min_length=1, max_length=80)


class Requirement(Record):
    content: str = Field(min_length=1)
    status: Literal["open", "partially_supported", "supported"]
    evidence: list[str]
    reason: str


class Claim(Record):
    content: str = Field(min_length=1)
    kind: Literal["observation", "inference", "hypothesis"]
    scope: Literal["single_frame", "across_frames"] = "single_frame"
    supersedes: list[str] = Field(default_factory=list)
    requirements: list[str] = Field(min_length=1)
    evidence: list[str]


class Gap(Record):
    requirement: str
    kind: Literal["missing", "contradiction"]
    question: str = Field(min_length=1)
    claims: list[str]
    evidence: list[str] = Field(min_length=1)
    status: Literal["open", "partially_resolved", "resolved"]
    reason: str = Field(min_length=1)


class Review(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    requirements: list[Requirement] = Field(default_factory=list)
    claims: list[Claim] = Field(default_factory=list)
    gaps: list[Gap] = Field(default_factory=list)
    focus_gap: str = Field(default="", description="Open gap targeted by the next action; select one when several are open.")
    next_action: str = ""
    reason: str = Field(min_length=1)


@tool(args_schema=Review)
def reflect_goal(**kwargs) -> str:
    """First register all deliverables. Later send only changed rows with stable IDs; omitted rows persist. Partial support remains open. Supply a targeted next_action for unresolved core gaps."""
    return "Review submitted"


class EvidenceNote(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    evidence_id: str = Field(min_length=1)
    assessment: str = Field(min_length=1, max_length=600, description="What this result supports, weakens or leaves uncertain")
    open_question: str = Field(default="", max_length=400, description="Remaining uncertainty, if any")


@tool(args_schema=EvidenceNote)
def annotate_evidence(**kwargs) -> str:
    """Attach your interpretation and remaining question to one existing evidence ID, even before the first goal review."""
    return "Evidence annotated"


def save_note(bank, arguments):
    note = EvidenceNote.model_validate(arguments)
    if note.evidence_id not in bank:
        raise ValueError(f"Unknown current-task evidence: {note.evidence_id}")
    row = bank[note.evidence_id]
    bank[note.evidence_id] = {**row, "note": note.model_dump(exclude={"evidence_id"})}
    return "note" not in row


@tool
def recall_evidence(evidence_id: str) -> str:
    """Read the original checkpoint tool result for one task-local evidence ID."""
    return "Evidence requested"


def collect_evidence(bank, message, arguments, focus_gap=None):
    result = parse_tool_result(message.content) or {}
    if message.status == "error" or not result or result.get("status") == "error" or "error" in result:
        return
    observations = result.get("observations") if message.name == "visual_question_answer" else None
    if message.name == "search_video":
        observations = result.get("results") or []
    if observations is None:
        observations = result.get("frames") or [result]
    for observation in observations:
        if not isinstance(observation, dict):
            continue
        key = f"E{len(bank)+1}"
        bank[key] = dict(focus_gap=focus_gap, call_id=message.tool_call_id, tool=message.name,
                         path=observation.get("image_path"), seconds=observation.get("timestamp_seconds"),
                         observation=str(observation.get("answer") or "")[:600],
                         status=observation.get("status", "returned"),
                         signature=json.dumps([message.name, arguments],sort_keys=True,ensure_ascii=False))
        if message.name == "search_video":
            bank[key]["query"] = result.get("query") or arguments.get("query")
            bank[key]["status"] = "candidate"


def candidate_checks(bank):
    """Keep retrieval leads separate from visual confirmations and semantic goal gaps."""
    answered = {}
    groups = {}
    for key, row in bank.items():
        if row.get("tool") == "visual_question_answer" and row.get("status") == "answered":
            answered.setdefault(row.get("source_path") or row.get("path"), []).append(key)
        elif row.get("status") == "candidate":
            groups.setdefault(row["call_id"], []).append((key, row))
    checks = []
    for candidates in groups.values():
        checks.append({
            "query": candidates[0][1].get("query"),
            "candidates": [key for key, row in candidates],
            "observations": [eid for key, row in candidates for eid in answered.get(row["path"], [])],
        })
    return checks


def read_original(bank, key, messages):
    ref = bank.get(key)
    if ref:
        for message in reversed(messages):
            if isinstance(message, HumanMessage):
                break
            if isinstance(message, ToolMessage) and message.tool_call_id == ref["call_id"]:
                return message.content
    raise ValueError(f"Unknown current-task evidence: {key}")


def indexed(rows):
    values = {item.id: item for item in rows}
    if len(values) != len(rows):
        raise ValueError("Each record needs a unique id")
    return values


def action_focus(review):
    open_ids = [gap.id for gap in review.gaps if gap.status != "resolved"]
    if not review.next_action:
        return ""
    if review.focus_gap in open_ids:
        return review.focus_gap
    if not review.focus_gap:
        return open_ids[0] if len(open_ids) == 1 else ""
    raise ValueError(f"Select focus_gap for the next action from {open_ids}")


def validate_review(arguments, previous, bank):
    delta = Review.model_validate(arguments)
    merged = delta.model_dump()
    for key in ("requirements", "claims", "gaps"):
        changes = indexed(getattr(delta, key))
        rows = {row["id"]: row for row in previous.get(key, [])}
        rows.update({k: row.model_dump() for k, row in changes.items()})
        merged[key] = list(rows.values())
    review = Review.model_validate(merged)
    if not review.requirements:
        raise ValueError('First review needs a nonempty requirements array. Each row has id, content, status, evidence (IDs or []), and reason. Link claims to those requirement IDs. You can gather evidence before retrying.')
    review.focus_gap = action_focus(review)
    requirements, claims, gaps = map(indexed, (review.requirements, review.claims, review.gaps))
    for item in [*requirements.values(), *claims.values(), *gaps.values()]:
        if set(item.evidence) - bank.keys():
            raise ValueError(f"{item.id}: unknown evidence ID")
    for req in requirements.values():
        if req.status != "supported" and not req.reason.strip():
            raise ValueError(f"{req.id}: explain what is missing")
        if req.status == "supported" and not any(req.id in c.requirements and c.kind != "hypothesis"
                and set(c.evidence).intersection(req.evidence) for c in claims.values()):
            raise ValueError(f"{req.id}: supported requirement needs a linked evidenced claim")
    previous_claims = {claim["id"]:claim for claim in previous.get("claims", [])}
    for claim in claims.values():
        if set(claim.supersedes) - previous_claims.keys():
            raise ValueError(f"{claim.id}: unknown superseded claim")
        if claim.scope == "across_frames" and claim.kind != "hypothesis":
            times = {bank[e]["seconds"] for e in claim.evidence if bank[e]["tool"] == "visual_question_answer"
                     and bank[e]["status"] == "answered" and bank[e]["seconds"] is not None}
            if len(times) < 2:
                raise ValueError(f"{claim.id}: cross-frame claims require observations at distinct timestamps")
        if set(claim.requirements) - requirements.keys() or (claim.kind != "hypothesis" and not claim.evidence):
            raise ValueError(f"{claim.id}: missing requirement or evidence")
    for gap in gaps.values():
        if gap.requirement not in requirements or set(gap.claims) - claims.keys():
            raise ValueError(f"{gap.id}: unknown requirement or claim")
        if gap.kind == "contradiction" and len(set(gap.claims)) < 2:
            raise ValueError("A contradiction must identify two conflicting claims")
        if gap.status != "resolved" and requirements[gap.requirement].status == "supported":
            raise ValueError("A requirement with an open evidence gap cannot be supported")
    for old in previous.get("requirements", []):
        if old["id"] not in requirements or requirements[old["id"]].content != old["content"]:
            raise ValueError("Retain original deliverables and their ids")
    for old in previous.get("gaps", []):
        gap = gaps.get(old["id"])
        if not gap or gap.requirement != old["requirement"] or gap.question != old["question"]:
            raise ValueError("Keep previously recorded evidence gaps")
        if gap.status == "resolved" and old["status"] != "resolved":
            if not any(int(e[1:]) > previous.get("gap_opened_at", {}).get(old["id"], previous.get("evidence_count", 0)) and bank[e]["tool"] == "visual_question_answer"
                       and bank[e]["status"] == "answered" for e in gap.evidence):
                raise ValueError("Resolving an open visual gap requires a new answered observation")
    if any(r.status != "supported" for r in requirements.values()) and (not review.next_action or not any(g.status != "resolved" for g in gaps.values())):
        raise ValueError("Open deliverables need an evidence-linked open gap and a targeted next action")
    opened = dict(previous.get("gap_opened_at", {}))
    for gap in gaps.values():
        opened.setdefault(gap.id, len(bank))
    return dict(**review.model_dump(), evidence_count=len(bank), gap_opened_at=opened)


def issues(review):
    if not review:
        return ["尚未核查用户交付要求"]
    return [r["content"] + "：" + r["reason"] for r in review["requirements"] if r["status"] != "supported"] + [
        g["question"] for g in review["gaps"] if g["status"] != "resolved"]


def evidence_context(bank):
    return {key:{k:v for k,v in value.items() if k not in ("signature", "call_id") and v is not None}
            for key,value in bank.items()}


def reference_repeated_answers(messages, bank):
    """Render duplicate VQA answers by ID in the model input only."""
    by_call = {}
    for key, row in bank.items():
        if row.get("tool") == "visual_question_answer" and row.get("observation"):
            by_call.setdefault(row["call_id"], {})[
                (row.get("path"), row.get("seconds"), row["observation"])
            ] = key
    rendered = []
    for message in messages:
        if isinstance(message, ToolMessage) and message.name == "visual_question_answer" and message.status != "error":
            lookup = by_call.get(message.tool_call_id, {})
            blocks = message.content
            if isinstance(blocks, list) and (len(blocks) != 1 or not isinstance(blocks[0], dict) or blocks[0].get("type") != "text"):
                rendered.append(message)
                continue
            result = parse_tool_result(blocks) if lookup else None
            if result and isinstance(result.get("observations"), list):
                rows = []
                changed = False
                for row in result["observations"]:
                    key = None
                    if isinstance(row, dict) and isinstance(row.get("answer"), str):
                        key = lookup.get((row.get("image_path"), row.get("timestamp_seconds"), row["answer"]))
                    if key and len(row["answer"]) > len(key) + 2:
                        row = {**row, "answer": f"[{key}]"}
                        changed = True
                    rows.append(row)
                if changed:
                    content = json.dumps({**result, "observations": rows}, ensure_ascii=False)
                    if isinstance(blocks, list):
                        content = [{**blocks[0], "text": content}]
                    message = message.model_copy(update={"content": content})
        rendered.append(message)
    return rendered


class Followup(BaseModel):
    gaps: list[Gap]
    focus_gap: str = Field(default="", description="Open gap targeted by the next action; select one when several are open.")
    next_action: str = ""
    reason: str = Field(min_length=1)


@tool(args_schema=Followup)
def plan_followup(**kwargs) -> str:
    """Review sampling gaps and propose one targeted next tool action or finish. Cite only actual evidence IDs."""
    return "Follow-up submitted"


def validate_followup(arguments, previous, bank):
    followup = Followup.model_validate(arguments)
    followup.focus_gap = action_focus(followup)
    indexed(followup.gaps)
    for gap in followup.gaps:
        if set(gap.evidence) - bank.keys():
            raise ValueError("Unknown evidence ID")
    if followup.next_action and not any(g.status != "resolved" for g in followup.gaps):
        raise ValueError("New action needs an open gap")
    return dict(**followup.model_dump(), requirements=[], claims=[], evidence_count=len(bank))
