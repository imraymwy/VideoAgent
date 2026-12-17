import asyncio
import time

from collections import OrderedDict
from uuid import uuid4
from weakref import WeakValueDictionary

from langchain_core.messages import (
    HumanMessage,
    AIMessage
)

from agent.deep_agent import VideoDeepAgent


class SessionNotFoundError(Exception):
    pass


class SessionLimitError(Exception):
    pass


class AgentService:

    def __init__(
        self,
        tools,
        session_store,
        checkpointer,
        mcp_manager=None
    ):

        self.tools = tools
        self.mcp_manager = mcp_manager

        self.session_store = session_store

        self.checkpointer = checkpointer

        # 这里只保存运行时Agent实例。
        self.sessions = OrderedDict()

        self.session_locks = WeakValueDictionary()

        self.max_cached_agents = 16

    def session_lock(self, session_id):
        lock = self.session_locks.get(session_id)
        if lock is None:
            lock = self.session_locks[session_id] = asyncio.Lock()
        return lock

    async def create_session(self):
        session_id = uuid4().hex
        await self.session_store.create(session_id=session_id, thread_id=uuid4().hex)
        return session_id

    async def has_session(
        self,
        session_id
    ):

        record = await self.session_store.get(
            session_id
        )

        return record is not None

    async def get_session(
        self,
        session_id
    ):

        record = await self.session_store.get(
            session_id
        )

        if record is None:

            raise SessionNotFoundError(
                "Session does not exist"
            )

        return record

    async def list_sessions(self):

        return await (
            self.session_store.list_sessions()
        )

    async def get_agent(self, session_id):

        record = await self.get_session(
            session_id
        )

        agent = self.sessions.get(
            session_id
        )

        if (
            agent is not None
            and agent.thread_id == record["thread_id"]
        ):

            self.sessions.move_to_end(
                session_id
            )

            return agent

        # 如果内存中没有Agent，
        # 从持久化Thread ID重新构造。
        agent = VideoDeepAgent(
            tools=self.tools,
            checkpointer=self.checkpointer,
            thread_id=record["thread_id"],
            mcp_manager=self.mcp_manager
        )

        self.sessions[session_id] = agent

        self.sessions.move_to_end(
            session_id
        )

        # 限制运行时内存缓存数量。
        # 淘汰实例不删除数据库或历史消息。
        while (
            len(self.sessions)
            > self.max_cached_agents
        ):

            self.sessions.popitem(
                last=False
            )

        return agent

    async def delete_session(
        self,
        session_id
    ):

        async with self.session_lock(session_id):

            record = await self.get_session(
                session_id
            )

            from memory.session import SessionMemory
            from memory.video import VideoMemory
            directory = SessionMemory(VideoMemory())
            for child in directory.threads(record["thread_id"]):
                await self.checkpointer.adelete_thread(child)
            directory.forget(record["thread_id"])
            await self.checkpointer.adelete_thread(
                record["thread_id"]
            )

            await self.session_store.delete(
                session_id
            )

            self.sessions.pop(
                session_id,
                None
            )

    async def rename_session(
        self,
        session_id,
        title
    ):

        async with self.session_lock(session_id):

            await self.get_session(
                session_id
            )

            return await self.session_store.rename(
                session_id,
                title
            )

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

    async def get_messages(
        self,
        session_id
    ):

        async with self.session_lock(session_id):

            agent = await self.get_agent(
                session_id
            )

            state = await agent.get_state()

            result = []

            for message in state.get(
                "messages", []
            ):

                if isinstance(
                    message,
                    HumanMessage
                ):

                    role = "user"

                elif isinstance(
                    message,
                    AIMessage
                ):

                    # 隐藏内部工具调用消息。
                    if message.tool_calls:
                        continue

                    role = "assistant"

                else:

                    # 不向聊天历史暴露
                    # SystemMessage和ToolMessage。
                    continue

                content = self.normalize_answer(
                    message.content
                )

                if not content.strip():
                    continue

                result.append({
                    "message_id": message.id,
                    "role": role,
                    "content": content
                })

            return result

    async def chat(
        self,
        session_id,
        message,
        event_sink=None, run_id=None, recovering=False
    ):

        async with self.session_lock(session_id):

            agent = await self.get_agent(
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
                    message, run_id=run_id, recovering=recovering
                )

                elapsed = (
                    time.perf_counter() - start
                )

                await self.session_store.touch(
                    session_id
                )

                return {
                    "session_id": session_id,
                    "answer": self.normalize_answer(
                        answer
                    ),
                    "latency_seconds": elapsed
                }

            except BaseException:

                # 暂时保留原有Thread ID及历史Checkpoint。
                # 不直接reset，否则整个历史会话会被丢弃。
                #
                # 下一次访问时重新构造Agent实例。
                self.sessions.pop(
                    session_id,
                    None
                )

                raise

            finally:

                tracker.event_sink = None

