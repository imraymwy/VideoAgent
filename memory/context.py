"""Reference-preserving controller projections. Native middleware owns conversation summaries."""
import math
from memory.video import encode


def estimate(value):
    return math.ceil(len(encode(value)) / 4)


def project(store, video, payload, budget, *, mandatory=None):
    required = mandatory or {}
    before = estimate([required,payload])
    if before <= budget and "state" not in payload:
        return payload
    ref = store.offload(video,payload)
    summary = {k:payload[k] for k in ("status","cached","evidence_id","evidence_ids","reason") if k in payload}
    state = payload.get("state") or {}
    summary.update(artifact_ref=ref, **required)
    if state:
        summary.update(exploration_task_id=state["task_id"], sampled_frames=state["sampled_frames"],
                       visual_calls=state["visual_calls"])
    row = payload.get("observation")
    if isinstance(row,dict):
        summary["observation"] = {k:row.get(k) for k in ("verdict","bounds","evidence_id","error_type") if k in row}
    summary["context_estimate_before"] = before
    if estimate(summary) > budget:
        summary["budget_status"] = "mandatory_fields_exceed_budget"
    return summary
