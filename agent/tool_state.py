
from typing import TypedDict
from langgraph.graph import MessagesState


class VideoRecord(TypedDict, total=False):

    video_path: str

    metadata: dict

    frames: list[dict]

    detections: list[dict]

    indexes: list[dict]

    tracking_results: list[dict]


class ToolAgentState(MessagesState):

    task_mode: str
    metadata_fields: list[str]
    resource_version: list[int]
    waiting_goal: str
    grounding_retry: bool
    needs_visual: bool
    observation_cache: dict
    failed_requests: list[str]
    # Current Task
    subtask_plan: list[dict]
    active_task_id: str
    allowed_tool_names: list[str]
    subtask_calls: int
    deliverables: list[str]
    original_goal: str
    goal_review: dict
    evidence_bank: dict
    plan_versions: list[dict]
    replans: int
    stalled_steps: int
    expert_tokens: int
    todos: list[dict]
    report_draft: str
    delivery_issue: str
    deadline: float
    index_unavailable: bool
    completion_status: str
    current_query: str

    active_video: str

    # Structured Video Memory
    video_records: dict[str, VideoRecord]

    # Dynamic Tool State
    selected_tool_names: list[str]

    # Resource State
    llm_calls: int

    tool_calls: int

    input_tokens: int

    output_tokens: int
