"""Summarize measured work without using goal self-reports as reference scores."""
import argparse
import json
from pathlib import Path

from observability.resource_tracker import ResourceTracker


def summarize(root):
    sample = json.loads((root/"initial.json").read_text())
    initial_tokens = sum(ResourceTracker.normalize_usage(r["data"].get("usage") or {}).get("total_tokens") or 0
                         for r in sample["records"])
    shared = len(sample["records"])
    rows = []
    for arm in "ABCD":
        directory=root/arm
        state=json.loads((directory/"state.json").read_text())
        trace=json.loads(next((directory/"traces").glob("*/task_*.json")).read_text())
        summary=trace["summary"]
        reviews=[e["review"] for e in trace["events"] if e["event_type"]=="goal_review"]
        gaps={}
        for review in reviews:
            gaps.update({gap["id"]:gap for gap in review["gaps"]})
        resolved=sum(g["status"]=="resolved" for g in gaps.values())
        compression=[e for e in trace["events"] if e["event_type"]=="compression"]
        rows.append(dict(arm=arm,runtime_status=trace["status"],
            controller_calls=summary["controller"]["calls"],expert_calls=summary["experts"]["calls"]+
                sum("usage" in r["data"] for r in sample["records"]),
            tool_calls=summary["tool_attempts"]+shared,logical_tokens=summary["model_tokens_reported"]+initial_tokens,
            incremental_tokens=summary["model_tokens_reported"],seconds=round(sample["seconds"]+trace["latency_seconds"],2),
            compressions=len(compression), goal_retained=all(e['goal']==state['original_goal'] for e in compression) if compression else None,
            plan_versions=len(state["plan_versions"]), replans=state['replans'], gaps=len(gaps) if reviews else None,
            resolved=resolved if reviews else None,gap_resolution_rate=resolved/len(gaps) if gaps else None,
            cached_calls=sum(e.get("kind")=="cached" for e in trace["events"]),
            followup_evidence=sum(e["tool"]=="visual_question_answer" for e in state["evidence_bank"].values())-12,
            goal_completion_rate=None))
    return dict(shared_initial_tool_calls=shared,shared_initial_tokens=initial_tokens,shared_initial_seconds=sample["seconds"],arms=rows)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("directory",type=Path)
    root=parser.parse_args().directory
    result=summarize(root)
    with (root/"metrics.json").open("x") as file:
        json.dump(result,file,indent=2,ensure_ascii=False)
