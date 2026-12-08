
import os
import time
import asyncio
from uuid import uuid4
from agent.state_manager import StateManager
from agent.context_builder import ContextBuilder
from agent.context_selector import (
    build_retrieval_query,
    build_state_aware_query
)
from langchain_core.messages import (
    HumanMessage,
    SystemMessage,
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

from tools.meta_tools import request_more_tools

from agent.tool_state import ToolAgentState


DYNAMIC_PROMPT = """
当前仅开放部分与任务相关的工具。

如果当前工具不足以完成用户任务，
调用request_more_tools请求更多工具。

不要仅因为某个工具没有出现在当前候选集合中，
就断言系统不支持该功能。

先执行已有且必要的工具，
根据结果决定是否需要扩展其他工具。

对于不需要工具的普通问题，可以直接回答。

如果要查询系统全部可用工具，
可以调用request_more_tools获取完整工具集合。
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
        self.context_builder = ContextBuilder(
            history_turns=1
        )

        self.max_expansions = 2

        self.retriever = (
            ToolRetriever(tools)
            if self.enable_retrieval
            else None
        )

        self.tool_node = ToolNode(
            tools,
            handle_tool_errors=True
        )

        self.checkpointer = InMemorySaver()

        self.graph = self.build_graph()

        self.reset()

    def reset(self):

        self.thread_id = uuid4().hex

    async def retrieve_node(
        self,
        state: ToolAgentState
    ):

        print("\n[Node] Tool Retriever")

        query = state["current_query"]

        if not self.enable_retrieval:

            names = list(self.tool_map)

        else:

            # 普通对话中的指代和追问，
            # 可能需要参考上一轮用户任务。
            humans = [
                msg for msg in state["messages"]
                if isinstance(msg, HumanMessage)
            ]

            previous_query = ""

            if len(humans) >= 2:

                previous = humans[-2].content

                if isinstance(previous, str):
                    previous_query = previous

            retrieval_query = build_state_aware_query(
                current_query=query,
                records=state.get("video_records", {}),
                active_video=state.get("active_video", "")
            )

            selected = await asyncio.to_thread(
                self.retriever.retrieve,
                retrieval_query,
                self.top_k
            )

            names = [
                tool.name
                for tool in selected
            ]

        return {
            "selected_tool_names": names,
            "expansion_count": 0
        }

    async def agent_node(
        self,
        state: ToolAgentState
    ):

        print("\n[Node] Agent")

        selected = [
            self.tool_map[name]
            for name in state["selected_tool_names"]
        ]

        active_tools = list(selected)

        if self.enable_retrieval:
            active_tools.append(
                request_more_tools
            )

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
            prompt += DYNAMIC_PROMPT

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
            state["selected_tool_names"]
        )

        expansion_count = state[
            "expansion_count"
        ]

        allowed_names = set(names)

        results = []

        normal_calls = []

        for call in calls:

            name = call["name"]

            # Meta Tool由Agent本地处理。
            if name == "request_more_tools":

                if not self.enable_retrieval:

                    content = "动态扩展未启用"

                else:

                    expansion_count += 1

                    query = call["args"].get(
                        "query", ""
                    )

                    if (
                        expansion_count
                        >= self.max_expansions
                        or not query.strip()
                    ):

                        # 最终回退至全量工具。
                        names = list(
                            self.tool_map
                        )

                    else:

                        candidates = await asyncio.to_thread(
                            self.retriever.retrieve,
                            query=query,
                            top_k=1,
                            expand=False,
                            exclude_names=names
                        )

                        names = list(
                            dict.fromkeys(
                                names + [
                                    t.name
                                    for t in candidates
                                ]
                            )
                        )

                    content = (
                        "Updated available tools: "
                        + ", ".join(names)
                    )

                    print(
                        "[Tool Expansion]",
                        names
                    )

                results.append(
                    ToolMessage(
                        content=content,
                        tool_call_id=call["id"],
                        name=name
                    )
                )

            elif name in allowed_names:

                normal_calls.append(call)

            else:

                # 禁止执行未开放的工具。
                results.append(
                    ToolMessage(
                        content=(
                            f"Tool {name} is not "
                            "available in current "
                            "candidate set."
                        ),
                        tool_call_id=call["id"],
                        name=name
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

            if getattr(message, "status", None) == "error":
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
            "expansion_count": expansion_count,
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
            "retrieve",
            self.retrieve_node
        )

        builder.add_node(
            "agent",
            self.agent_node
        )

        builder.add_node(
            "tools",
            self.execute_node
        )

        builder.add_edge(
            START,
            "retrieve"
        )

        builder.add_edge(
            "retrieve",
            "agent"
        )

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
