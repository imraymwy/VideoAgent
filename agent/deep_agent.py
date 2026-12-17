"""Connect the Deep Agents SDK to the session's managed MCP tools."""
import asyncio
from contextvars import ContextVar
import json
import os
import re
import time
from typing import NotRequired
from uuid import uuid4

from deepagents import create_deep_agent
from deepagents.graph import DeepAgentState
from langchain.tools import ToolRuntime
from langchain.agents.middleware import AgentMiddleware, ModelCallLimitMiddleware, ToolCallLimitMiddleware, wrap_model_call
from langchain_core.callbacks import AsyncCallbackHandler
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import StructuredTool
from langgraph.checkpoint.memory import InMemorySaver

from agent.frame_handoff import approved_paths, prepare_calls, verified_inputs
from agent.state_manager import parse_tool_result
from agent.task_control import REFERENCE, resolve
from clients.mcp_connection_manager import MCPInfrastructureError
from config.prompts import SYSTEM_PROMPT
from models.langchain_llm import create_llm
from observability.resource_tracker import ResourceTracker
from memory.ingest import ingest
from memory.context import estimate, project
from memory.video import VideoMemory
from memory.session import SessionMemory
from tools.path_utils import OUTPUT_ROOT, resolve_video_path


active_trace = ContextVar("active_trace", default=None)


class ContextBudgetExceeded(Exception):
    pass


class VideoState(DeepAgentState):
    active_video: NotRequired[str]
    task_memory: NotRequired[dict]
    history_tasks: NotRequired[list]


class ModelTrace(AsyncCallbackHandler):
    def __init__(self, tracker):
        self.tracker = tracker
        self.started = {}

    async def on_chat_model_start(self, serialized, messages, *, run_id, **kwargs):
        self.started[run_id] = time.monotonic()

    async def on_llm_end(self, response, *, run_id, **kwargs):
        message = response.generations[0][0].message
        self.tracker.record(
            "controller", status="success", latency_seconds=time.monotonic() - self.started.pop(run_id),
            usage=self.tracker.normalize_usage(message.usage_metadata),
            generated_tool_calls=[dict(tool_name=c["name"], tool_call_id=c["id"]) for c in message.tool_calls],
        )


@wrap_model_call
async def bind_video(request, handler):
    video = request.state.get("active_video")
    if video:
        system = request.system_message
        blocks = list(system.content_blocks) if system else []
        blocks.append({"type": "text", "text": f"当前会话已解析的视频路径（MCP 数据）：{video}"})
        request = request.override(system_message=SystemMessage(content=blocks))
    task = request.state.get("task_memory")
    if task:
        messages = list(request.messages)
        budget = int(os.getenv("VIDEOAGENT_CONTEXT_TOKENS","8192"))
        from langchain_core.utils.function_calling import convert_to_openai_tool
        schemas = [convert_to_openai_tool(t) for t in request.tools]
        sizes = {"system":estimate(request.system_message.content if request.system_message else ""),
                 "tool_schema":estimate(schemas),"conversation":0,"tool_result":0,
                 "retrieved_memory":0,"task_state":estimate(task),"summary":0}
        for msg in messages:
            kind = "conversation"
            if isinstance(msg,ToolMessage):
                kind = "retrieved_memory" if msg.name=="read_video_memory" else "tool_result"
            sizes[kind] += estimate(msg.model_dump(mode="json"))
        last_user = max((i for i,m in enumerate(messages) if isinstance(m,HumanMessage)),default=0)
        retained = {"task":task,"todos":request.state.get("todos",[])}
        if sum(sizes.values()) > budget and last_user:
            history = [m.model_dump(mode="json") for m in messages[:last_user]]
            store = VideoMemory()
            retained["history"] = {"artifact_ref":store.offload(task["video_id"],history),
                "turn_count":sum(isinstance(m,HumanMessage) for m in messages[:last_user]),
                "last_user_goal":next((m.text[:256] for m in reversed(messages[:last_user])
                                       if isinstance(m,HumanMessage)),"")}
            messages = messages[last_user:]
        system = request.system_message
        blocks = list(system.content_blocks) if system else []
        blocks.append({"type":"text","text":json.dumps(retained,ensure_ascii=False)})
        sizes["summary"] = estimate(retained.get("history",{}))
        after = (sizes["tool_schema"] + estimate(blocks)
                 + sum(estimate(m.model_dump(mode="json")) for m in messages))
        tracker = active_trace.get()
        if tracker:
            tracker.record("context", categories_estimated=sizes, estimated_before=sum(sizes.values()),
                           estimated_after=after, budget=budget, local_summary_model_tokens=0)
        if after > budget:
            raise ContextBudgetExceeded()
        request = request.override(messages=messages,system_message=SystemMessage(content=blocks))
    return await handler(request)


class OverviewEvidence(AgentMiddleware):
    """Seed global counts and unlocalized event questions with actual video evidence."""
    def __init__(self, invoke, *, can_extract=True):
        self.invoke = invoke
        self.can_extract = can_extract

    async def abefore_agent(self, state, runtime):
        last = state["messages"][-1]
        video = state.get("active_video")
        if not video or not isinstance(last, HumanMessage) or not isinstance(last.content, str):
            return None
        question = last.content
        if re.search(r"\d+\s*(?:秒|分|时|s\b)|\d+:\d+|这[一张个]*[帧图]|这[个幅]画面", question, re.I):
            return None
        if not re.search(r"角色|人物|出场|谁被|谁把|谁将|哪一幕|哪一段|when did|who was|characters?", question, re.I):
            return None
        call = {"id": uuid4().hex, "name": "retrieve_video_frames",
                "args": {"video_path": video, "query": question}}
        result = await self.invoke(call)
        messages = [AIMessage(content="", tool_calls=[call]), result]
        overview = parse_tool_result(result.content) or {}
        candidates = overview.get("candidates", [])
        event = re.search(r"谁被|谁把|谁将|哪一幕|when did|who was", question, re.I)
        if candidates and event and self.can_extract:
            # Revisit the strongest lead at the source resolution. Its rank comes
            # from the visual search; no title, subject or timestamp is hardcoded.
            center = candidates[0]["seconds"]
            spacing = (overview["end_seconds"] - overview["start_seconds"]) / max(1, overview["sampled_frames"])
            radius = max(1.0, spacing)
            local = {"id": uuid4().hex, "name": "extract_frames", "args": {
                "video_path": video, "start_seconds": max(overview["start_seconds"], center-radius),
                "end_seconds": min(overview["end_seconds"], center+radius),
                "sampling_mode": "uniform", "max_frames": 8}}
            sampled = await self.invoke(local)
            messages.extend([AIMessage(content="", tool_calls=[local]), sampled])
            candidates = [{"seconds": f["timestamp_seconds"], "image_path": f["image_path"]}
                          for f in (parse_tool_result(sampled.content) or {}).get("frames", [])]

        if candidates:
            ordered = sorted(candidates, key=lambda c: c["seconds"])
            verification = {"id":uuid4().hex, "name":"visual_question_answer", "args":{
                "image_paths":[c["image_path"] for c in ordered], "timestamps":[c["seconds"] for c in ordered],
                "question": question + "。逐帧简短核实外观、同框个体或动作起因。有证据的角色数只报下界；不同表情和光照不能证明是不同角色。飞行动作本身不能证明被弹射。"}}
            checked = await self.invoke(verification)
            messages.extend([AIMessage(content="", tool_calls=[verification]), checked])
        return {"messages": messages}


class VideoDeepAgent:
    def __init__(self, tools, *, mcp_manager, checkpointer=None, thread_id=None):
        self.memory = VideoMemory()
        self.sessions = SessionMemory(self.memory)
        self.tools = tools
        self.manager = mcp_manager
        self.resource_tracker = ResourceTracker(OUTPUT_ROOT / "traces")
        self.max_seconds = float(os.getenv("AGENT_MAX_SECONDS", "900"))
        max_model_calls = int(os.getenv("AGENT_MAX_LLM_CALLS", "48"))
        self.recursion_limit = 8 * max_model_calls + 32
        middleware = [bind_video]
        names = {tool.name for tool in tools}
        if {"retrieve_video_frames", "visual_question_answer"} <= names:
            middleware.append(OverviewEvidence(self.invoke_mcp, can_extract="extract_frames" in names))
        self.graph = create_deep_agent(
            model=create_llm(), state_schema=VideoState, tools=[self.managed_tool(tool) for tool in tools],
            checkpointer=checkpointer if checkpointer is not None else InMemorySaver(),
            system_prompt=SYSTEM_PROMPT + """
元数据问题直接使用 get_video_info；同一会话中的明确简称可以沿用已确认的视频。
视频位于 MCP 视频目录。直接把已解析的视频路径交给业务工具。SDK 的 ls/glob 只访问虚拟工作区。
长片可用 retrieve_video_frames 获取候选；需要多个时间段时，使用已有的 search_segments，或按需 build_segment_index(mode="visual")。有文本索引时可选 text 或 hybrid。将候选交给 begin_exploration，并用 observe_interval 分别验证；需要局部细化时对相关候选使用 subdivide_interval 和 refine=True。
角色题必须引用已核实的具体时间，给采样中可区分个体的保守下界。禁止将不同光照下的同一角色拆分。为每个个体列出各自可见的时间。只有一次目击就写一次；只露出部分身体时保留不确定性。稀疏采样不能证明全片精确总数。可按需选择图像或连续片段观察；定位应引用已观察的源时间和产物。
项目信息和画面通过 MCP 工具获取。复杂任务按需使用内置规划和子代理；
委派时提供视频路径、交付要求和证据范围。单帧内容和全片统计分别核实。
""",
            middleware=[
                *middleware,
                ModelCallLimitMiddleware(run_limit=max_model_calls),
                ToolCallLimitMiddleware(run_limit=int(os.getenv("AGENT_MAX_TOOL_CALLS", "120"))),
            ],
        )
        self.reset(thread_id)

    def managed_tool(self, tool):
        async def dispatch(runtime: ToolRuntime, **args):
            call = dict(name=tool.name, args=args, id=runtime.tool_call_id)
            if tool.name == "visual_question_answer" and isinstance(args.get("image_paths"), list):
                frames = verified_inputs(runtime.state["messages"])
                root = OUTPUT_ROOT.resolve()
                batches = prepare_calls([call], frames, root)
                try:
                    if len(batches) != 1:
                        raise ValueError("Split the images into smaller batches.")
                    call = batches[0]
                    call["args"]["image_paths"] = await approved_paths(
                        call["args"]["image_paths"], frames, root, self.max_seconds,
                    )
                except ValueError as exc:
                    return ToolMessage(content=str(exc), status="error", name=tool.name,
                                       tool_call_id=runtime.tool_call_id)
            return await self.invoke_mcp(call)

        return StructuredTool.from_function(
            coroutine=dispatch, name=tool.name, description=tool.description, args_schema=tool.args_schema,
        )

    async def invoke_mcp(self, call):
        start = time.monotonic()
        result = await self.manager.invoke(call)
        payload = parse_tool_result(result.content) or {}
        self.resource_tracker.record(
            "tool", tool_name=call["name"], tool_call_id=call["id"], kind="business",
            status="failed" if result.status == "error" or payload.get("error") else "success",
            executed=payload.get("executed", True), latency_seconds=time.monotonic() - start,
            error_type=payload.get("error_type"), mcp_recovery=result.additional_kwargs.get("mcp_recovery"),
        )
        if "usage" in payload:
            self.resource_tracker.record(
                "expert", tool_name=call["name"], tool_call_id=call["id"], model=payload.get("model"),
                latency_seconds=payload.get("model_latency_seconds"), usage=self.resource_tracker.normalize_usage(payload["usage"]),
                status=payload.get("status"), request_id=payload.get("request_id"),
                artifact_paths=payload.get("image_paths") or payload.get("sheets") or
                    ([payload["clip_path"]] if payload.get("clip_path") else []),
                timestamps=payload.get("timestamps"), evidence=payload.get("evidence"))
        if payload.get("infrastructure_failure"):
            raise MCPInfrastructureError(payload.get("message", "MCP unavailable"))
        task = getattr(self,"current_memory",None)
        if task and task["video_id"] and payload:
            video = task["video_id"]
            ids = ingest(self.memory,task,call,payload,self.source_frames)
            if ids:
                task["evidence_ids"] = list(dict.fromkeys(task["evidence_ids"]+ids))
                payload = dict(payload,evidence_ids=ids)
                result = result.model_copy(update={"content":json.dumps(payload,ensure_ascii=False)})
            state = payload.get("state") or {}
            if state and state.get("video_id")==video:
                eid = (payload.get("observation") or {}).get("evidence_id")
                if eid and eid not in task["evidence_ids"]:
                    self.memory.link(video,eid,task["task_id"])
                    task["evidence_ids"].append(eid)
                task["exploration_state_ref"] = self.memory.offload(video,state)
                task["resource_usage"] = {k:state.get(k) for k in ("sampled_frames","visual_calls","elapsed_seconds")}
                result = result.model_copy(update={"content":json.dumps(project(self.memory,video,payload,
                    int(os.getenv("VIDEOAGENT_TOOL_RESULT_TOKENS","2048")),mandatory={"evidence_id":eid}))})
            elif call["name"] in {"detect_objects","track_objects","visual_question_answer","video_question_answer"}:
                # Keep the validated observation fields available; archive provider text separately.
                if "provider_response" in payload:
                    ref = self.memory.offload(video,payload)
                    payload = {k:v for k,v in payload.items() if k not in {"provider_response","raw_response"}}
                    payload["artifact_ref"] = ref
                result = result.model_copy(update={"content":json.dumps(project(self.memory,video,payload,
                    int(os.getenv("VIDEOAGENT_TOOL_RESULT_TOKENS","2048"))),ensure_ascii=False)})
        return result

    def reset(self, thread_id=None):
        self.thread_id = thread_id or uuid4().hex
        self.resource_tracker.start_session(self.thread_id)

    def config(self):
        current = self.sessions.current(self.thread_id)
        return {"configurable": {"thread_id": current[2] if current else self.thread_id}, "recursion_limit": self.recursion_limit}

    async def get_state(self):
        return (await self.graph.aget_state(self.config())).values or {}

    async def run(self, user_input, *, run_id=None, recovering=False):
        config = self.config()
        config["callbacks"] = [ModelTrace(self.resource_tracker)]
        snapshot = await self.graph.aget_state(config)
        active = snapshot.values.get("active_video", "")
        if REFERENCE.search(user_input):
            active, _ = resolve(user_input)
        from tools.exploration import identity
        video = await asyncio.to_thread(identity,resolve_video_path(active)) if active else ""
        current = self.sessions.current(self.thread_id)
        if video or current:
            self.sessions.activate(self.thread_id,video,active)
            config["configurable"] = self.config()["configurable"]
            snapshot = await self.graph.aget_state(config)
        task_id = run_id or uuid4().hex
        task = dict(task_id=task_id,objective=user_input,video_id=video,active_video=active,
                    evidence_ids=[],unresolved_questions=[user_input],resource_usage={},status="running")
        if recovering and snapshot.values.get("task_memory",{}).get("task_id")==task_id:
            task = dict(snapshot.values["task_memory"])
        self.source_frames = {}
        self.current_memory = task
        history_tasks = list(snapshot.values.get("history_tasks",[]))
        if task_id not in history_tasks:
            history_tasks.append(task_id)
        inputs = {"history_tasks":history_tasks,"active_video": active, "messages": [],"task_memory":task}
        if not recovering or not any(m.id == run_id for m in snapshot.values.get("messages", [])):
            # Close interrupted tool calls before appending a new user turn. Never replay them.
            pending = {}
            for message in snapshot.values.get("messages", []):
                if isinstance(message, AIMessage):
                    pending = {c["id"]: c["name"] for c in message.tool_calls}
                elif isinstance(message, ToolMessage):
                    pending.pop(message.tool_call_id, None)
            inputs["messages"].extend(ToolMessage(name=name, tool_call_id=cid, status="error",
                content="Previous turn interrupted; tool outcome unknown.") for cid, name in pending.items())
        inputs["messages"].append(HumanMessage(content=user_input, id=task_id))
        self.resource_tracker.start_task(user_input, metadata={"execution_mode": "deepagents",
                                                "registered_tool_count": len(self.tools)})
        token = active_trace.set(self.resource_tracker)
        try:
            result = None
            if recovering:
                if any(m.id == run_id for m in snapshot.values.get("messages", [])):
                    if "tools" in snapshot.next:
                        raise MCPInfrastructureError("Interrupted tool call; execution outcome unknown")
                    inputs = None
                    if not snapshot.next:
                        result = snapshot.values
            if result is None:
                async with asyncio.timeout(self.max_seconds):
                    result = await self.graph.ainvoke(inputs, config=config, durability="sync")
            last = result["messages"][-1]
            if not isinstance(last, AIMessage) or last.tool_calls:
                raise RuntimeError("Deep Agent stopped before producing an answer")
            answer = last.text
        except ContextBudgetExceeded:
            answer = "上下文预算不足，任务尚未完成。" + json.dumps(
                {"objective":user_input,"evidence_ids":task["evidence_ids"]},ensure_ascii=False)
            task.update(status="partial",trace_ref=str(self.resource_tracker.finish_task("partial",answer=answer)))
            await self.graph.aupdate_state(config,{"task_memory":task,"messages":[AIMessage(content=answer)]})
            return answer
        except BaseException as exc:
            self.resource_tracker.finish_task("failed", error=type(exc).__name__)
            raise
        finally:
            active_trace.reset(token)
            self.current_memory = None
        plan = result.get("todos",[])
        task.update(status="answered",plan=plan,completed_steps=[t for t in plan if t.get("status")=="completed"],
                    current_steps=[t for t in plan if t.get("status")=="in_progress"])
        task["unresolved_questions"] = [user_input]  # Answer correctness has no automatic judge.
        task["trace_ref"] = str(self.resource_tracker.finish_task("completed", answer=answer))
        await self.graph.aupdate_state(config,{"task_memory":task})
        self.current_memory = None
        return answer
