from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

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

TodoText = Annotated[str, StringConstraints(strict=True, strip_whitespace=True, min_length=1, max_length=500)]


class Todo(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: TodoText
    content: TodoText
    status: Literal["pending", "in_progress", "completed"]


class TodoUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    todos: list[Todo] = Field(min_length=1, max_length=64)
    reason: TodoText | None = None
    requirements: list[TodoText] | None = Field(default=None, min_length=1, max_length=64)


@tool(args_schema=TodoUpdate)
def write_todos(todos: list[Todo], reason: str | None = None, requirements: list[str] | None = None) -> str:
    """Replace the task plan using stable ids. On the first plan, list the original user deliverables in requirements, independently from execution steps. Explain scope changes or reopened work."""
    return "Plan update requested"


def update_plan(previous, arguments):
    update = TodoUpdate.model_validate(arguments)
    items = [item.model_dump() for item in update.todos]
    by_id = {item["id"]: item for item in items}
    if len(by_id) != len(items) or len({item["content"] for item in items}) != len(items):
        raise ValueError("Todo ids and descriptions must be unique")
    for old in previous:
        new = by_id.get(old["id"])
        if old["status"] == "completed" and (not new or new["content"] != old["content"]):
            raise ValueError("Keep completed work under its original id and description")
        if not update.reason and (not new or new["content"] != old["content"] or
                                  old["status"] == "completed" and new != old):
            raise ValueError("Explain scope changes and reopening completed work")
    return items
