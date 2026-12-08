from langchain_core.tools import tool


@tool
def tool_search(query: str) -> str:
    """
    Search the complete tool catalog by capability,
    tool name, input or output.

    Matching tools will be loaded and become
    callable in the next step.
    """
    return "Tool search requested"


@tool
def load_tools(names: list[str]) -> str:
    """
    Load tools by their exact registered names.

    Use this when the required tool names are known
    but their schemas are not currently available.

    Multiple tools can be loaded in one call.
    Loaded tools become callable in the next step.
    """
    return "Tool loading requested"