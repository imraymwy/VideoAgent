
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
from tools.langchain_tools import TOOLS

from config.prompts import SYSTEM_PROMPT

class GraphAgent:

    def __init__(self):

        self.llm = create_llm()

        self.llm_with_tools = (
            self.llm.bind_tools(TOOLS)
        )

        self.checkpointer = InMemorySaver()

        self.graph = self.build_graph()

        self.reset()

    def agent_node(self, state: MessagesState):

        print("\n[Node] Agent")

        messages = [
            SystemMessage(
                content=SYSTEM_PROMPT
            )
        ] + state["messages"]

        start = time.perf_counter()

        response = self.llm_with_tools.invoke(
            messages
        )

        elapsed = time.perf_counter() - start

        print(f"[LLM Latency] {elapsed:.3f}s")
        print(f"[Token Usage] {response.usage_metadata}")

        return {
            "messages": [response]
        }

    def build_graph(self):

        # 享state为MessagesState，便于在节点间传递消息，MessagesState中包含一个messages列表，记录了所有的对话消息
        builder = StateGraph(MessagesState)

        # 注册节点
        builder.add_node(
            "agent",
            self.agent_node
        )

        builder.add_node(
            "tools",
            ToolNode(TOOLS)
        )

        # 设置入口
        builder.add_edge(
            START,
            "agent"
        )

        # 条件路由, 根据tools_condition的结果决定下一步执行哪个节点，是否存在tool calling，如果存在则进入tools节点，否则结束
        builder.add_conditional_edges(
            "agent",
            tools_condition,
            {
                "tools": "tools",
                "__end__": END
            }
        )

        # 工具执行完成后返回Agent
        builder.add_edge(
            "tools",
            "agent"
        )

        return builder.compile(
            checkpointer=self.checkpointer
        )

    def reset(self):

        self.thread_id = uuid4().hex

    # 通过thread_id来区分不同的会话，确保每个会话的状态独立，保存不同的会话状态
    def run(self, user_input: str):

        config = {
            "configurable": {
                "thread_id": self.thread_id
            },
            "recursion_limit": 25
        }

        start = time.perf_counter()

        result = self.graph.invoke(
            {
                "messages": [
                    HumanMessage(
                        content=user_input
                    )
                ]
            },
            config=config
        )

        elapsed = time.perf_counter() - start

        print(f"\n[Total Latency] {elapsed:.3f}s")

        return result["messages"][-1].content
