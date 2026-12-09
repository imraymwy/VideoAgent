
import asyncio
import time
from uuid import uuid4

from agent.dynamic_tool_agent import (
    DynamicToolAgent
)


class SessionNotFoundError(Exception):
    pass


class SessionLimitError(Exception):
    pass


class AgentService:

    def __init__(self, tools):

        self.tools = tools

        self.sessions = {}

        self.execution_lock = asyncio.Lock()

        self.max_sessions = 16

    def create_session(self):

        if len(self.sessions) >= self.max_sessions:

            raise SessionLimitError(
                "Maximum session count reached"
            )

        session_id = uuid4().hex

        agent = DynamicToolAgent(
            self.tools
        )

        self.sessions[session_id] = agent

        return session_id

    def has_session(self, session_id):

        return session_id in self.sessions

    def get_agent(self, session_id):

        agent = self.sessions.get(
            session_id
        )

        if agent is None:

            raise SessionNotFoundError(
                "Session does not exist"
            )

        return agent

    async def delete_session(
        self,
        session_id
    ):

        async with self.execution_lock:

            if session_id not in self.sessions:

                raise SessionNotFoundError(
                    "Session does not exist"
                )

            del self.sessions[session_id]

    @staticmethod
    def normalize_answer(answer):

        if isinstance(answer, str):

            return answer

        if isinstance(answer, list):

            parts = []

            for block in answer:

                if isinstance(block, str):

                    parts.append(block)

                elif isinstance(block, dict):

                    if block.get("type") == "text":

                        parts.append(
                            block.get("text", "")
                        )

            return "\n".join(parts)

        return str(answer)

    async def chat(
        self,
        session_id,
        message,
        event_sink=None
    ):

        async with self.execution_lock:

            agent = self.get_agent(
                session_id
            )

            tracker = agent.resource_tracker

            tracker.event_sink = event_sink

            start = time.perf_counter()

            try:

                if event_sink is not None:

                    event_sink({
                        "event_type": "task_start"
                    })

                answer = await agent.run(
                    message
                )

                elapsed = (
                    time.perf_counter() - start
                )

                return {
                    "session_id": session_id,

                    "answer": self.normalize_answer(
                        answer
                    ),

                    "latency_seconds": elapsed
                }

            except BaseException:

                # 与原CLI异常处理策略保持一致。
                # 避免未完成的工具调用污染后续对话。
                agent.reset()

                raise

            finally:

                tracker.event_sink = None
