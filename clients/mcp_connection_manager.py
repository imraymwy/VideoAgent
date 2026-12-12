"""Single-owner MCP stdio lifecycle. Agent tools are schema metadata only."""
import asyncio
import json
import logging
import time
import re
from contextlib import AsyncExitStack

import anyio
from langchain_core.messages import ToolMessage
from langchain_core.utils.function_calling import convert_to_openai_tool

from clients.mcp_client import connect_mcp_session

logger = logging.getLogger(__name__)
READ_ONLY = frozenset({"get_video_info", "read_detection_details"})
TRANSPORT_ERRORS = (anyio.ClosedResourceError, anyio.BrokenResourceError,
                    anyio.EndOfStream, ConnectionError, TimeoutError)


class MCPInfrastructureError(RuntimeError):
    """Terminal infrastructure failure, not a prompt or argument error."""

class MCPReturnedTransportError(ConnectionError):
    """Transport failure wrapped in an adapter result."""

def is_returned_transport_error(message):

    content = message.content

    if isinstance(content, str):
        texts = [content]

    elif isinstance(content, list):
        texts = [
            item["text"]
            for item in content
            if isinstance(item, dict)
            and item.get("type") == "text"
            and isinstance(item.get("text"), str)
        ]

    else:
        return False

    if len(texts) != 1:
        return False

    text = texts[0].strip()

    pattern = (
        r"Error:\s*(?:"
        r"ClosedResourceError\(\)|"
        r"BrokenResourceError\(\)|"
        r"EndOfStream\(\)|"
        r"McpError\(['\"](?:Connection closed|"
        r"Session closed|Transport closed)['\"]\)"
        r")"
        r"(?:\s*Please fix your mistakes\.)?"
    )

    return re.fullmatch(
        pattern,
        text,
        flags=re.IGNORECASE
    ) is not None

def is_transport_error(exc):
    if isinstance(exc, BaseExceptionGroup):
        return bool(exc.exceptions) and all(is_transport_error(e) for e in exc.exceptions)
    if isinstance(exc, TRANSPORT_ERRORS):
        return True
    # Some MCP SDK versions report a closed transport as a protocol exception.
    return (type(exc).__module__.startswith("mcp.") and
            any(s in str(exc).lower() for s in
                ("connection closed", "session closed", "transport closed")))


def failed_message(call, error_type, text, *, fatal=False, executed=None,
                   recovery_attempted=False):
    return ToolMessage(
        name=call["name"], tool_call_id=call["id"], status="error",
        content=json.dumps({"status": "error", "error_type": error_type,
                            "message": text, "infrastructure_failure": fatal,
                            "executed": executed,
                            "recovery_attempted": recovery_attempted}, ensure_ascii=False),
    )


class MCPConnectionManager:
    def __init__(self, connector=connect_mcp_session, *, connect_timeout=20,
                 tool_timeout=180, probe_timeout=3):
        self.connector = connector
        self.connect_timeout = connect_timeout
        self.tool_timeout = tool_timeout
        self.probe_timeout = probe_timeout
        self.queue = asyncio.Queue()
        self.owner = None
        self.stack = None
        self.session = None
        self.raw_tools = {}
        self.tools = []  # stable schema metadata; never execute these directly
        self.schema_signature = None
        self.generation = 0
        self.connected = False
        self.busy = False
        self.closing = False
        self.cleanup_failed = False
        self.last_verified = None
        self.last_error = None

    @staticmethod
    def _signature(tools):
        return json.dumps([convert_to_openai_tool(t) for t in sorted(tools, key=lambda t: t.name)],
                          sort_keys=True, ensure_ascii=False)

    async def start(self):
        if self.owner is not None:
            raise RuntimeError("Manager already started")
        self._spawn_owner()
        try:
            await self._submit("initialize")
        except BaseException:
            await self.close()
            raise
        return self.tools

    def _spawn_owner(self):
        self.owner = asyncio.create_task(self._owner(), name="mcp-connection-owner")
        self.owner.add_done_callback(self._owner_finished)

    @staticmethod
    def _owner_finished(task):
        if not task.cancelled():
            exc = task.exception()
            if exc is not None:
                logger.error("MCP owner exited: %s", type(exc).__name__)

    async def _submit(self, operation, payload=None):
        if self.closing or self.owner is None:
            raise MCPInfrastructureError("MCP connection owner unavailable")
        if self.owner.done():
            # Only a subsequent invocation may restart an exited owner.
            # Never replay the interrupted invocation with unknown effects.
            if (operation != "invoke" or self.schema_signature is None or
                    self.cleanup_failed):
                raise MCPInfrastructureError("MCP connection owner unavailable")
            self._spawn_owner()
        future = asyncio.get_running_loop().create_future()
        self.queue.put_nowait((operation, payload, future))
        # Cancelling this waiter does not cancel the owner. Queued cancelled
        # commands are skipped; already-started tools may finish independently.
        return await future

    async def _open(self):
        if self.cleanup_failed:
            raise MCPInfrastructureError("Previous MCP cleanup failed; restart required")
        stack = AsyncExitStack()
        self.stack = stack
        try:
            async with asyncio.timeout(self.connect_timeout):
                session, tools = await stack.enter_async_context(self.connector())
            signature = self._signature(tools)
            if self.schema_signature is not None and signature != self.schema_signature:
                raise MCPInfrastructureError("MCP tool schemas changed; restart required")
            if len({t.name for t in tools}) != len(tools):
                raise MCPInfrastructureError("Duplicate MCP tool names")
            self.session = session
            self.raw_tools = {t.name: t for t in tools}
            if self.schema_signature is None:
                self.tools = list(tools)
                self.schema_signature = signature
            self.generation += 1
            self.connected = True
            self.last_error = None
            self.last_verified = time.time()
            logger.info("MCP connected generation=%s", self.generation)
        except BaseException:
            await self._disconnect()
            raise

    async def _disconnect(self):
        self.connected = False
        self.session = None
        self.raw_tools = {}
        stack, self.stack = self.stack, None
        if stack is not None:
            try:
                # Entry and exit both occur in the owner task.
                await stack.aclose()
            except asyncio.CancelledError:
                self.cleanup_failed = True
                raise
            except Exception as exc:
                logger.exception("MCP cleanup failed")
                self.last_error = type(exc).__name__
                # A transport-close error may occur while tearing down a dead
                # peer. Other cleanup errors fail closed rather than spawning
                # a second potentially live subprocess.
                if not is_transport_error(exc):
                    self.cleanup_failed = True

    async def _call(self, call):

        async with asyncio.timeout(self.tool_timeout):

            result = await self.raw_tools[
                call["name"]
            ].ainvoke({
                **call,
                "type": "tool_call"
            })

        if not isinstance(result, ToolMessage):

            raise TypeError(
                "MCP adapter did not return "
                "ToolMessage for ToolCall"
            )

        if is_returned_transport_error(result):

            # 额外检查当前连接状态，避免仅根据文本
            # 判断底层通信是否真的断开。
            try:

                async with asyncio.timeout(
                    self.probe_timeout
                ):
                    await self.session.list_tools()

            except Exception as exc:

                raise MCPReturnedTransportError(
                    "MCP adapter returned a transport "
                    "error and connection probe failed"
                ) from exc

            logger.warning(
                "Adapter returned a transport-like error "
                "but the MCP connection probe succeeded"
            )

            # 不将此次失败标记为正常工具执行成功。
            return result

        self.last_verified = time.time()

        return result

    async def _invoke(self, call):
        name = call["name"]
        if name not in {t.name for t in self.tools}:
            return failed_message(call, "unknown_tool", "Tool is not registered", executed=False)
        reconnected = False
        if not self.connected:
            try:
                await self._open()
                reconnected = True
            except Exception as exc:
                self.last_error = type(exc).__name__
                logger.exception("MCP connect failed")
                return failed_message(call, "mcp_unavailable", "MCP connection could not be established.",
                                      fatal=True, executed=False, recovery_attempted=True)
        try:
            result = await self._call(call)
            result.additional_kwargs["mcp_recovery"] = {"generation": self.generation,
                                                          "reconnected": reconnected, "retried": False}
            return result
        except Exception as exc:
            if not is_transport_error(exc):
                # Preserve business/validation errors for the existing ReAct loop.
                logger.warning("MCP tool error %s: %s", name, type(exc).__name__)
                return failed_message(call, "tool_execution_error", str(exc), executed=None)
            self.last_error = type(exc).__name__
            logger.warning("MCP transport failed generation=%s tool=%s error=%s",
                           self.generation, name, type(exc).__name__)
            await self._disconnect()
            if reconnected:
                # At most one connection attempt during this logical call.
                return failed_message(call, "mcp_unavailable", "MCP connection failed after recovery.",
                                      fatal=True, executed=None, recovery_attempted=True)
            try:
                await self._open()
            except Exception as reconnect_exc:
                self.last_error = type(reconnect_exc).__name__
                logger.exception("MCP reconnect failed")
                return failed_message(call, "mcp_unavailable", "MCP reconnect failed.",
                                      fatal=True, executed=None, recovery_attempted=True)
            if name not in READ_ONLY:
                return failed_message(call, "mcp_execution_unknown",
                                      "Connection restored; previous tool execution is unknown. No automatic replay.",
                                      fatal=True, executed=None, recovery_attempted=True)
            try:
                result = await self._call(call)
                result.additional_kwargs["mcp_recovery"] = {"generation": self.generation,
                                                              "reconnected": True, "retried": True}
                return result
            except Exception as retry_exc:
                if not is_transport_error(retry_exc):
                    return failed_message(call, "tool_execution_error", str(retry_exc), executed=None,
                                          recovery_attempted=True)
                self.last_error = type(retry_exc).__name__
                await self._disconnect()
                return failed_message(call, "mcp_unavailable", "MCP read-only retry failed.",
                                      fatal=True, executed=None, recovery_attempted=True)

    async def invoke(self, call):
        try:
            return await self._submit("invoke", call)
        except MCPInfrastructureError:
            return failed_message(call, "mcp_unavailable", "MCP connection owner unavailable.",
                                  fatal=True, executed=None)

    async def _probe(self):
        if not self.connected:
            return self.snapshot("unavailable")
        try:
            async with asyncio.timeout(self.probe_timeout):
                await self.session.list_tools()
            self.last_verified = time.time()
            return self.snapshot("healthy")
        except Exception as exc:
            self.last_error = type(exc).__name__
            await self._disconnect()
            return self.snapshot("unavailable")

    def snapshot(self, status):
        return {"status": status, "connected": self.connected,
                "generation": self.generation, "last_verified": self.last_verified,
                "last_error": self.last_error, "busy": self.busy}

    async def health(self):
        if self.owner is None or self.owner.done() or self.closing:
            return self.snapshot("unavailable")
        if self.busy or not self.queue.empty():
            return self.snapshot("busy" if self.connected else "unavailable")
        try:
            # Do not block /health behind a long-running vision operation.
            return await asyncio.wait_for(self._submit("probe"), self.probe_timeout + 1)
        except (TimeoutError, MCPInfrastructureError):
            return self.snapshot("unknown")

    async def _owner(self):
        current = None
        try:
            while True:
                operation, payload, future = await self.queue.get()
                current = future
                if future.cancelled():
                    current = None
                    continue
                if operation == "close":
                    await self._disconnect()
                    if not future.done():
                        future.set_result(None)
                    current = None
                    return
                self.busy = True
                try:
                    if operation == "initialize":
                        await self._open()
                        result = None
                    elif operation == "invoke":
                        result = await self._invoke(payload)
                    elif operation == "probe":
                        result = await self._probe()
                    else:
                        raise ValueError(operation)
                    if not future.done():
                        future.set_result(result)
                except Exception as exc:
                    if not future.done():
                        future.set_exception(exc)
                except asyncio.CancelledError:
                    if not future.done():
                        future.set_exception(MCPInfrastructureError("MCP owner cancelled"))
                    raise
                finally:
                    self.busy = False
                    current = None
        finally:
            # An unexpected owner exit must not leave waiters blocked forever.
            self.connected = False
            try:
                await self._disconnect()
            finally:
                if current is not None and not current.done():
                    current.set_exception(MCPInfrastructureError("MCP owner exited"))
                while not self.queue.empty():
                    _, _, pending = self.queue.get_nowait()
                    if not pending.done():
                        pending.set_exception(MCPInfrastructureError("MCP owner exited"))

    async def close(self):
        if self.owner is None:
            return
        was_closing = self.closing
        self.closing = True
        if not self.owner.done() and not was_closing:
            future = asyncio.get_running_loop().create_future()
            self.queue.put_nowait(("close", None, future))
            try:
                await asyncio.wait_for(future, self.tool_timeout + self.connect_timeout * 2 + 10)
            except (TimeoutError, MCPInfrastructureError):
                self.owner.cancel()
        await asyncio.gather(self.owner, return_exceptions=True)
