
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

    # Current Task
    current_query: str

    active_video: str

    # Structured Video Memory
    video_records: dict[str, VideoRecord]

    # Dynamic Tool State
    selected_tool_names: list[str]

    expansion_count: int

    # Resource State
    llm_calls: int

    tool_calls: int

    input_tokens: int

    output_tokens: int
