import json
import os
import time
from uuid import uuid4
from agent.state_manager import StateManager
from agent.context_builder import ContextBuilder
from langchain_core.messages import (
    HumanMessage,
    AIMessage,
    ToolMessage
)
from langchain_core.utils.function_calling import (
    convert_to_openai_tool
)

from observability.resource_tracker import (
    ResourceTracker
)

from tools.path_utils import OUTPUT_ROOT

from agent.state_manager import parse_tool_result
from clients.mcp_connection_manager import MCPInfrastructureError, failed_message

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

    def __init__(
        self, 
        tools,
        checkpointer=None,
        thread_id=None,
        mcp_manager=None,
        tracker=None
        ):

        self.tools = tools
        self.mcp_manager = mcp_manager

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

        self.checkpointer = (
            checkpointer
            if checkpointer is not None
            else InMemorySaver()
        )

        self.graph = self.build_graph()

        self.resource_tracker = tracker or ResourceTracker(
            OUTPUT_ROOT / "traces"
        )

        self.reset(thread_id=thread_id)

    def build_tool_catalog(self) -> str:
        """Build the persistent metadata view from the registered tool descriptions."""
        entries = []
        for name, tool in sorted(self.tool_map.items()):
            description = (tool.description or "").strip()
            summary = description.splitlines()[0] if description else ""
            entries.append({"name": name, "summary": summary})
        return "【工具目录】\n" + json.dumps(entries, ensure_ascii=False)

    def reset(self, thread_id=None):

        self.thread_id = thread_id if thread_id is not None else uuid4().hex

        self.resource_tracker.start_session(
            self.thread_id
        )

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

        schema_text = json.dumps(
            [
                convert_to_openai_tool(tool)
                for tool in active_tools
            ],
            ensure_ascii=False
        )

        schema_chars = len(schema_text)

        schema_bytes = len(
            schema_text.encode("utf-8")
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

        try:

            response = await model.ainvoke(
                messages
            )

        except Exception as exc:

            self.resource_tracker.record(
                "controller",

                status="failed",

                latency_seconds=(
                    time.perf_counter() - start
                ),

                usage={},

                error=str(exc),

                schema_chars=schema_chars,

                schema_bytes=schema_bytes,

                active_tool_count=len(active_tools),

                injected_message_count=len(messages)
            )

            raise

        elapsed = time.perf_counter() - start

        usage = response.usage_metadata or {}

        self.resource_tracker.record(
            "controller",

            status="success",

            model=getattr(
                self.llm,
                "model_name",
                None
            ),

            latency_seconds=elapsed,

            usage=ResourceTracker.normalize_usage(
                usage
            ),

            #分析schema lifecycle 
            active_tools=[
                tool.name
                for tool in active_tools
            ],

            active_tool_count=len(active_tools),

            business_tool_count=len(selected),

            registered_tool_count=len(self.tools),
            # 分析工具描述开销
            schema_chars=schema_chars,

            schema_bytes=schema_bytes,

            history_message_count=len(
                state["messages"]
            ),
            # 分析当前轮次注入的消息开销，用来评估prompt token消耗
            injected_message_count=len(messages),

            system_prompt_chars=len(
                messages[0].content
            ),

            generated_tool_calls=[
                {
                    "tool_call_id": call["id"],
                    "tool_name": call["name"]
                }

                for call in response.tool_calls
            ]
        )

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

        tool_event_data = {}

        normal_calls = []

        for call in calls:

            name = call["name"]
            call_start = time.perf_counter()
            loaded_before = set(names)
            event_kind = None

            # Meta tools are handled locally, never sent to the MCP server.
            if self.enable_retrieval and name == tool_search.name:
                event_kind = "search"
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
                event_kind = "exact_load"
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
                event_kind = "business"

            else:
                # Case 1:
                # 工具已经注册，但当前轮次尚未加载 Schema。
                if (
                    self.enable_retrieval
                    and name in self.tool_map
                ):

                    if self.enable_auto_recovery:
                        event_kind = "auto_recovery"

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
                        event_kind = "not_loaded"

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
                    event_kind = "unknown_tool"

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
            tool_event_data[call["id"]] = {
                "kind": event_kind,

                "latency_seconds": (
                    None
                    if event_kind == "business"
                    else time.perf_counter() - call_start
                ),

                "newly_loaded": [
                    name
                    for name in names
                    if name not in loaded_before
                ]
            }

        if normal_calls:

            batch_start = time.perf_counter()

            try:

                if self.mcp_manager is None:
                    output = await self.tool_node.ainvoke(normal_calls)
                else:
                    # Stable dispatch facade: cached agents keep schemas, not
                    # executable references to a previous connection.
                    output = []
                    fatal = False
                    for call in normal_calls:
                        if fatal:
                            message = failed_message(
                                call, "mcp_batch_skipped", "Skipped after infrastructure failure.",
                                fatal=True, executed=False,
                            )
                        else:
                            message = await self.mcp_manager.invoke(call)
                        output.append(message)
                        parsed = parse_tool_result(message.content) or {}
                        fatal = fatal or parsed.get("infrastructure_failure") is True

            except Exception as exc:

                self.resource_tracker.record(
                    "tool_batch",

                    status="failed",

                    tool_names=[
                        call["name"]
                        for call in normal_calls
                    ],

                    latency_seconds=(
                        time.perf_counter()
                        - batch_start
                    ),

                    error=str(exc)
                )

                # 只能确认已经提交执行批次，
                # 无法确认每个工具实际完成了多少工作。
                for call in normal_calls:

                    self.resource_tracker.record(
                        "tool",

                        kind="business",

                        tool_name=call["name"],

                        tool_call_id=call["id"],

                        executed=None,

                        status="failed",

                        latency_seconds=None,

                        execution_state="unknown",

                        error=str(exc)
                    )

                raise

            batch_elapsed = (
                time.perf_counter() - batch_start
            )

            self.resource_tracker.record(
                "tool_batch",

                status="returned",

                tool_names=[
                    call["name"]
                    for call in normal_calls
                ],

                tool_call_ids=[
                    call["id"]
                    for call in normal_calls
                ],

                latency_seconds=batch_elapsed
            )

            # 单工具批次可以直接获得该调用的
            # 客户端端到端执行耗时。
            if len(normal_calls) == 1:

                call_id = normal_calls[0]["id"]

                tool_event_data[call_id][
                    "latency_seconds"
                ] = batch_elapsed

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

            call_id = message.tool_call_id

            event_data = tool_event_data.get(
                call_id, {}
            )

            kind = event_data.get(
                "kind", "unknown"
            )

            parsed = parse_tool_result(
                message.content
            )

            parsed = parsed or {}

            message_error = (
                getattr(
                    message,
                    "status",
                    None
                ) == "error"
            )

            result_status = parsed.get("status")

            content_error = (
                "error" in parsed
                or result_status in {
                    "error",
                    "invalid_response",
                    "invalid_query",
                    "invalid_arguments",
                    "no_valid_tools"
                }
            )

            if kind in {
                "auto_recovery",
                "not_loaded",
                "unknown_tool"
            }:

                status = "rejected"

            elif message_error or content_error:

                status = "failed"

            elif result_status in {
                "partial",
                "partial_success"
            }:

                status = "partial"

            elif result_status == "no_matches":

                status = "no_matches"

            else:

                status = "success"

            self.resource_tracker.record(
                "tool",

                tool_name=message.name,

                tool_call_id=call_id,

                kind=kind,

                executed=(
                    parsed.get("executed") if "executed" in parsed else
                    (None if kind == "business" and message_error else kind == "business")
                ),
                execution_state=("unknown" if kind == "business" and message_error and
                                 parsed.get("executed") is None else
                                 "not_executed" if parsed.get("executed") is False else
                                 "returned" if kind == "business" and not message_error else None),
                mcp_recovery=message.additional_kwargs.get("mcp_recovery") or (
                    {"attempted": True} if parsed.get("recovery_attempted") else None
                ),

                status=status,

                result_status=result_status,

                latency_seconds=event_data.get(
                    "latency_seconds"
                ),

                newly_loaded=event_data.get(
                    "newly_loaded", []
                ),

                observation_chars=len(
                    json.dumps(
                        message.content,
                        ensure_ascii=False,
                        default=str
                    )
                ),

                error_type=parsed.get(
                    "error_type"
                )
            )

            # 通用的专家模型 Usage 提取。
            # 不依赖具体业务工具的名称。
            usage = parsed.get("usage")

            if (
                isinstance(usage, dict)
                and parsed.get("model")
            ):

                self.resource_tracker.record(
                    "expert",

                    tool_name=message.name,

                    tool_call_id=call_id,

                    model=parsed["model"],

                    status=status,

                    usage=(
                        ResourceTracker.normalize_usage(
                            usage
                        )
                    ),

                    latency_seconds=parsed.get(
                        "model_latency_seconds"
                    )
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

    async def get_state(self):

        config = {
            "configurable": {
                "thread_id": self.thread_id
            }
        }

        snapshot = await self.graph.aget_state(
            config
        )

        return snapshot.values or {}

    @staticmethod
    def route_after_tools(state):
        # Inspect only the current tool batch, not historical failures.
        for message in reversed(state["messages"]):
            if not isinstance(message, ToolMessage):
                break
            parsed = parse_tool_result(message.content) or {}
            if parsed.get("infrastructure_failure") is True:
                return "infrastructure_failure"
        return "agent"

    async def infrastructure_failure(self, state):
        # Commit a complete AI/tool transcript before reporting API failure.
        return {"messages": [AIMessage(
            content="MCP 服务暂时不可用，或工具执行状态未知。本次任务未完成；请稍后重试。",
            additional_kwargs={"infrastructure_failure": True},
        )]}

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

        builder.add_node("infrastructure_failure", self.infrastructure_failure)
        builder.add_conditional_edges("tools", self.route_after_tools, {
            "agent": "agent", "infrastructure_failure": "infrastructure_failure",
        })
        builder.add_edge("infrastructure_failure", END)

        return builder.compile(
            checkpointer=self.checkpointer
        )

    
    async def run(
        self,
        user_input: str, *, run_id=None, recovering=False
    ):

        config = {
            "configurable": {
                "thread_id": self.thread_id
            },
            "recursion_limit": 25
        }

        task_id = (
            self.resource_tracker.start_task(
                query=user_input,

                metadata={
                    "enable_retrieval": (
                        self.enable_retrieval
                    ),

                    "enable_catalog": (
                        self.enable_catalog
                    ),

                    "enable_auto_recovery": (
                        self.enable_auto_recovery
                    ),

                    "registered_tool_count": (
                        len(self.tools)
                    ),

                    "tool_top_k": self.top_k
                }
            )
        )

        print(f"\n[Task ID] {task_id}")

        start = time.perf_counter()

        answer = None

        error = None

        status = "failed"

        try:

            inputs = {
                "messages": [
                    HumanMessage(
                        content=user_input, id=run_id
                    )
                ],

                **(
                    {}
                    if self.enable_retrieval
                    else {
                        "selected_tool_names": (
                            list(self.tool_map)
                        )
                    }
                ),

                "current_query": user_input
            }
            result = None
            if recovering:
                snapshot = await self.graph.aget_state(config)
                messages = snapshot.values.get("messages", [])
                if any(m.id == run_id for m in messages):
                    if "tools" in snapshot.next:
                        raise MCPInfrastructureError("Worker interrupted during a tool step; outcome unknown")
                    inputs = None
                    if not snapshot.next:
                        result = snapshot.values
            if result is None:
                result = await self.graph.ainvoke(inputs, config=config, durability="sync")

            final_message = result["messages"][-1]
            answer = final_message.content
            if final_message.additional_kwargs.get("infrastructure_failure") is True:
                raise MCPInfrastructureError(str(answer))

            status = "completed"

            elapsed = (
                time.perf_counter() - start
            )

            print(
                f"\n[Total Latency] "
                f"{elapsed:.3f}s"
            )

            # 保留旧统计口径，
            # 用于交叉验证新Tracker。
            print(
                "\n[Session Resource Statistics]"
            )

            llm_calls = result.get(
                "llm_calls", 0
            )

            tool_calls = result.get(
                "tool_calls", 0
            )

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

            return answer

        except BaseException as exc:

            error = {
                "type": type(exc).__name__,
                "message": str(exc)
            }

            raise

        finally:

            try:

                trace_path = (
                    self.resource_tracker.finish_task(
                        status=status,

                        answer=answer,

                        error=error
                    )
                )

                if trace_path:

                    print(
                        "\n[Execution Trace]",
                        trace_path
                    )

            except Exception as trace_error:

                # 资源记录失败不覆盖原始任务异常，
                # 也不应该改变正常Agent的回答。
                print(
                    "[Trace Write Error]",
                    str(trace_error)
                )

