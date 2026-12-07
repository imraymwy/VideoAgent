
import time
from uuid import uuid4

from langchain_core.messages import (
    HumanMessage,
    SystemMessage
)

from langgraph.graph import (
    StateGraph,
    MessagesState,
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
from agent.graph_agent import SYSTEM_PROMPT


class MCPAgent:

    def __init__(self, tools):

        self.tools = tools

        self.llm = create_llm()

        self.llm_with_tools = (
            self.llm.bind_tools(self.tools)
        )

        self.checkpointer = InMemorySaver()

        self.graph = self.build_graph()

        self.reset()

    async def agent_node(
        self,
        state: MessagesState
    ):

        print("\n[Node] Agent")

        messages = [
            SystemMessage(
                content=SYSTEM_PROMPT
            )
        ] + state["messages"]

        start = time.perf_counter()

        response = await (
            self.llm_with_tools.ainvoke(
                messages
            )
        )

        elapsed = time.perf_counter() - start

        print(f"[LLM Latency] {elapsed:.3f}s")
        print(f"[Token Usage] {response.usage_metadata}")

        for call in response.tool_calls:

            print(f"[Tool Call] {call['name']}")
            print(f"[Arguments] {call['args']}")

        return {
            "messages": [response]
        }

    def build_graph(self):

        builder = StateGraph(MessagesState)

        builder.add_node(
            "agent",
            self.agent_node
        )

        builder.add_node(
            "tools",
            ToolNode(
                self.tools,
                handle_tool_errors=True
            )
        )

        builder.add_edge(
            START,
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

    def reset(self):

        self.thread_id = uuid4().hex

    async def run(self, user_input: str):

        config = {
            "configurable": {
                "thread_id": self.thread_id
            },
            "recursion_limit": 25
        }

        start = time.perf_counter()

        answer = None

        async for update in self.graph.astream(
            {
                "messages": [
                    HumanMessage(
                        content=user_input
                    )
                ]
            },
            config=config,
            stream_mode="updates"
        ):

            if "tools" in update:

                tool_messages = update["tools"]["messages"]

                for message in tool_messages:
                    print(
                        f"[Observation] {message.content}"
                    )

            if "agent" in update:

                message = (
                    update["agent"]["messages"][-1]
                )

                if not message.tool_calls:
                    answer = message.content

        elapsed = time.perf_counter() - start

        print(f"\n[Total Latency] {elapsed:.3f}s")

        return answer or "任务未返回有效结果。"
