
from langchain_core.tools import tool


@tool
def request_more_tools(
    query: str,
    reason: str
) -> str:
    """
    当当前可用工具不足以完成任务时，
    请求检索并开放更多相关工具。

    Args:
        query: 缺失能力对应的检索描述。
        reason: 为什么当前工具无法完成任务。
    """

    return "Tool expansion requested"
