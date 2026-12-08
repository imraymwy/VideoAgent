import json
import os
import time
from uuid import uuid4
from agent.state_manager import StateManager
from agent.context_builder import ContextBuilder
from langchain_core.messages import (
    HumanMessage,
    ToolMessage
)

from langgraph.graph import (
    StateGraph,
    START,
    END
)

from langgraph.prebuilt import (
    ToolNode,
    tools_condition
)

from langgraph.checkpoint.memory import (
    InMemorySaver
)

from models.langchain_llm import create_llm
from config.prompts import SYSTEM_PROMPT

from retrieval.tool_retriever import ToolRetriever

from tools.meta_tools import tool_search, load_tools

from agent.tool_state import ToolAgentState


DYNAMIC_PROMPT = """
【Dynamic Tool Discovery】
The tool catalog describes available capabilities, not callable functions.
Only tools listed in Currently Callable Tools and provided as function schemas
can be executed in this step.
- Use an already callable tool directly when suitable.
- If exact tool names are known but not loaded, use load_tools(names).
- If tool names are unknown, use tool_search with concise capability keywords,
  preferably in English for English tool descriptions.
- Load multiple known tools together when appropriate.
- Newly loaded tools are callable only in the next step.
- Never guess parameters of an unloaded tool.

【Execution Policy】
Choose tools according to task requirements, available evidence and efficiency.
Consider batch operations when multiple similar operations are required.
Reuse valid artifacts. A file path is not evidence of its contents.
Acquire missing evidence rather than inventing data.
Do not repeat operations that cannot provide new evidence.
Respect requested scope and actual timestamps returned by tools.
If a tool fails, inspect the error and revise the action.
Ordinary conversations require no tool calls.
Respond in the user's language.
"""


class DynamicToolAgent:

    def __init__(self, tools):

        self.tools = tools

        self.tool_map = {
            tool.name: tool
            for tool in tools
        }

        self.llm = create_llm()
        self.state_manager = StateManager()

        self.top_k = int(
            os.getenv("TOOL_TOP_K", "2")
        )

        self.enable_retrieval = (
            os.getenv(
                "ENABLE_TOOL_RETRIEVAL",
                "true"
            ).lower() == "true"
        )
        self.enable_catalog = (
            os.getenv("ENABLE_TOOL_CATALOG", "true").lower() == "true"
        )

        self.enable_auto_recovery = (
            os.getenv(
                "ENABLE_AUTO_SCHEMA_RECOVERY",
                "true"
            ).lower() == "true"
        )

        self.context_builder = ContextBuilder(
            history_turns=1
        )

        if len(self.tool_map) != len(self.tools):
            raise ValueError("Duplicate registered tool names")

        if self.enable_retrieval:
            reserved = {tool_search.name, load_tools.name}
            conflicts = reserved.intersection(self.tool_map)
            if conflicts:
                raise ValueError(f"Reserved tool names: {sorted(conflicts)}")

        self.retriever = (
            ToolRetriever(tools)
            if self.enable_retrieval
            else None
        )

        self.tool_catalog = (
            self.build_tool_catalog()
            if self.enable_retrieval and self.enable_catalog
            else ""
        )

        self.tool_node = ToolNode(
            tools,
            handle_tool_errors=True
        )

        self.checkpointer = InMemorySaver()

        self.graph = self.build_graph()

        self.reset()

    def build_tool_catalog(self) -> str:
        """Build the persistent metadata view from the registered tool descriptions."""
        entries = []
        for name, tool in sorted(self.tool_map.items()):
            description = (tool.description or "").strip()
            summary = description.splitlines()[0] if description else ""
            entries.append({"name": name, "summary": summary})
        return "【工具目录】\n" + json.dumps(entries, ensure_ascii=False)

    def reset(self):

        self.thread_id = uuid4().hex

    async def agent_node(
        self,
        state: ToolAgentState
    ):

        print("\n[Node] Agent")

        selected = [
            self.tool_map[name]
            for name in state.get("selected_tool_names", [])
        ]

        active_tools = list(selected)

        if self.enable_retrieval:
            active_tools.extend([tool_search, load_tools])

        print(
            "[Active Tools]",
            [t.name for t in active_tools]
        )

        print(
            f"[Tool Count] "
            f"{len(selected)}/{len(self.tools)}"
        )

        # 每轮根据当前State重新绑定工具。
        model = self.llm.bind_tools(
            active_tools
        )

        prompt = SYSTEM_PROMPT

        if self.enable_retrieval:
            prompt += "\n" + DYNAMIC_PROMPT
            if self.enable_catalog:
                prompt += "\n" + self.tool_catalog
            prompt += (
                "\n\n【Currently Callable Tools】\n"
                + json.dumps([tool.name for tool in active_tools], ensure_ascii=False)
            )

        messages = self.context_builder.build(
            state,
            prompt
        )

        start = time.perf_counter()

        response = await model.ainvoke(
            messages
        )

        elapsed = time.perf_counter() - start

        print(f"[LLM Latency] {elapsed:.3f}s")

        print(
            "[Token Usage]",
            response.usage_metadata
        )

        for call in response.tool_calls:

            print(f"[Tool Call] {call['name']}")
            print(f"[Arguments] {call['args']}")

        usage = response.usage_metadata or {}


        return {
            "messages": [response],

            "llm_calls": state.get(
                "llm_calls", 0
            ) + 1,

            "input_tokens": state.get(
                "input_tokens", 0
            ) + usage.get("input_tokens", 0),

            "output_tokens": state.get(
                "output_tokens", 0
            ) + usage.get("output_tokens", 0)
        }


    async def execute_node(
        self,
        state: ToolAgentState
    ):

        print("\n[Node] Tool Executor")

        calls = state["messages"][-1].tool_calls

        names = list(
            state.get("selected_tool_names", [])
        )

        allowed_names = set(names)

        results = []

        normal_calls = []

        for call in calls:

            name = call["name"]

            # Meta tools are handled locally, never sent to the MCP server.
            if self.enable_retrieval and name == tool_search.name:
                query = call["args"].get("query")
                valid = isinstance(query, str) and bool(query.strip())
                candidates = (
                    self.retriever.retrieve(query, self.top_k) if valid else []
                )
                matches = []
                for tool in candidates:
                    already_loaded = tool.name in names
                    if not already_loaded:
                        names.append(tool.name)
                    matches.append({
                        "type": "tool_reference",
                        "tool_name": tool.name,
                        "status": "already_loaded" if already_loaded else "newly_loaded",
                        "callable_from": "current_step" if tool.name in allowed_names else "next_step",
                    })
                payload = {
                    "status": "invalid_query" if not valid else (
                        "success" if matches else "no_matches"
                    ),
                    "matches": matches,
                }
                results.append(ToolMessage(
                    content=json.dumps(payload, ensure_ascii=False),
                    tool_call_id=call["id"],
                    name=name,
                    status="success" if valid else "error",
                ))

            elif self.enable_retrieval and name == load_tools.name:
                requested = call["args"].get("names")
                valid = isinstance(requested, list) and bool(requested) and all(
                    isinstance(item, str) and bool(item.strip()) for item in requested
                )
                newly_loaded, already_loaded, unknown = [], [], []
                if valid:
                    for requested_name in dict.fromkeys(requested):
                        if requested_name not in self.tool_map:
                            unknown.append(requested_name)
                        elif requested_name in names:
                            already_loaded.append(requested_name)
                        else:
                            names.append(requested_name)
                            newly_loaded.append(requested_name)
                success = bool(newly_loaded or already_loaded)
                payload = {
                    "status": (
                        "invalid_arguments" if not valid else
                        "partial_success" if unknown and success else
                        "success" if success else "no_valid_tools"
                    ),
                    "newly_loaded": newly_loaded,
                    "already_loaded": already_loaded,
                    "unknown_tools": unknown,
                    "callable_from": "next_step",
                }
                results.append(ToolMessage(
                    content=json.dumps(payload, ensure_ascii=False),
                    tool_call_id=call["id"],
                    name=name,
                    status="success" if success else "error",
                ))

            elif name in allowed_names:
                normal_calls.append(call)

            else:
                # Case 1:
                # 工具已经注册，但当前轮次尚未加载 Schema。
                if (
                    self.enable_retrieval
                    and name in self.tool_map
                ):

                    if self.enable_auto_recovery:

                        # 自动开放工具，但不执行本次调用。
                        if name not in names:
                            names.append(name)

                        print(
                            f"[Auto Schema Recovery] "
                            f"Loaded {name}"
                        )

                        error = {
                            "status": "error",
                            "error_type": "tool_schema_recovered",
                            "tool_name": name,
                            "schema_loaded": True,
                            "executed": False,
                            "callable_from": "next_step",
                            "message": (
                                "The tool was not callable in "
                                "the current step. Its schema "
                                "has now been loaded automatically. "
                                "Retry the tool using its actual "
                                "parameter definitions in the "
                                "next step."
                            )
                        }

                    else:

                        # 保留原来的手动恢复机制，
                        # 用于后续消融实验。
                        error = {
                            "status": "error",
                            "error_type": "tool_not_loaded",
                            "tool_name": name,
                            "schema_loaded": False,
                            "executed": False,
                            "message": (
                                "The tool exists but was not "
                                "callable in this step."
                            ),
                            "suggested_action": {
                                "tool": "load_tools",
                                "arguments": {
                                    "names": [name]
                                }
                            }
                        }

                # Case 2:
                # 工具不存在，禁止加载和执行。
                else:

                    error = {
                        "status": "error",
                        "error_type": "unknown_tool",
                        "tool_name": name,
                        "executed": False,
                        "message": (
                            "The requested tool is not registered."
                        )
                    }

                    if self.enable_retrieval:

                        error["suggested_action"] = {
                            "tool": "tool_search",
                            "arguments": {
                                "query": name
                            }
                        }

                results.append(
                    ToolMessage(
                        content=json.dumps(
                            error,
                            ensure_ascii=False
                        ),
                        tool_call_id=call["id"],
                        name=name,
                        status="error"
                    )
                )

        if normal_calls:

            # 使用原有ToolNode执行合法MCP调用。
            output = await self.tool_node.ainvoke(
                normal_calls
            )

            if isinstance(output, dict):
                results.extend(
                    output["messages"]
                )
            else:
                results.extend(output)

        call_order = {call["id"]: i for i, call in enumerate(calls)}
        results.sort(key=lambda msg: call_order.get(msg.tool_call_id, len(calls)))

        for message in results:

            print(
                f"[Observation] "
                f"{message.content}"
            )
        
        memory_state = {
            "video_records": state.get(
                "video_records", {}
            ),
            "active_video": state.get(
                "active_video", ""
            )
        }

        call_map = {
            call["id"]: call["name"]
            for call in calls
        }

        for message in results:

            if message.name not in allowed_names or getattr(message, "status", None) == "error":
                continue

            tool_name = call_map.get(
                message.tool_call_id
            )

            records, active_video = self.state_manager.update(
                memory_state,
                tool_name,
                message.content
            )

            memory_state = {
                "video_records": records,
                "active_video": active_video
            }

        print(
            "[Active Video]",
            memory_state["active_video"]
        )

        print(
            "[Known Videos]",
            list(memory_state["video_records"])
        )

        return {
            "messages": results,
            "selected_tool_names": names,
            "video_records": memory_state["video_records"],
            "active_video": memory_state["active_video"],
            "tool_calls": state.get("tool_calls", 0)
                        + len(calls)
        }


    def build_graph(self):

        builder = StateGraph(
            ToolAgentState
        )

        builder.add_node(
            "agent",
            self.agent_node
        )

        builder.add_node(
            "tools",
            self.execute_node
        )

        builder.add_edge(START, "agent")

        builder.add_conditional_edges(
            "agent",
            tools_condition,
            {
                "tools": "tools",
                "__end__": END
            }
        )

        builder.add_edge(
            "tools",
            "agent"
        )

        return builder.compile(
            checkpointer=self.checkpointer
        )

    async def run(
        self,
        user_input: str
    ):

        config = {
            "configurable": {
                "thread_id": self.thread_id
            },
            "recursion_limit": 25
        }

        start = time.perf_counter()

        result = await self.graph.ainvoke(
            {
                "messages": [
                    HumanMessage(
                        content=user_input
                    )
                ],
                **({} if self.enable_retrieval else {"selected_tool_names": list(self.tool_map)}),
                "current_query": user_input
            },
            config=config
        )

        elapsed = time.perf_counter() - start

        print(
            f"\n[Total Latency] "
            f"{elapsed:.3f}s"
        )

    # 会话累计资源统计
        print("\n[Session Resource Statistics]")

        llm_calls = result.get("llm_calls", 0)
        tool_calls = result.get("tool_calls", 0)

        input_tokens = result.get(
            "input_tokens", 0
        )

        output_tokens = result.get(
            "output_tokens", 0
        )

        print("LLM Calls:", llm_calls)
        print("Tool Calls:", tool_calls)
        print("Input Tokens:", input_tokens)
        print("Output Tokens:", output_tokens)

        print(
            "Total Tokens:",
            input_tokens + output_tokens
        )

        return result["messages"][-1].content
