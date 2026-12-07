
from langgraph.graph import MessagesState


class ToolAgentState(MessagesState):

    current_query: str

    selected_tool_names: list[str]

    expansion_count: int
