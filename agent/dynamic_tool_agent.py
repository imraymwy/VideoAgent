import asyncio
import json
import math
import os
import re
import time
from functools import partial
from uuid import uuid4
from enum import Enum
from agent.subtask_plan import plan_subtasks, submit_subtask, revise_subtask, transition
from agent.frame_fallback import fallback_frame_step, frame_request
from agent.frame_handoff import approved_paths, prepare_calls, verified_inputs
from agent.goal_tracking import candidate_checks, reference_repeated_answers, annotate_evidence, save_note, collect_evidence, evidence_context, issues, read_original, reflect_goal, recall_evidence, validate_review, plan_followup, validate_followup
from agent.observation_cache import cache_entry, request_key, valid as cache_valid
from agent.task_control import SHORT_NUMERIC_FORMAT, REFERENCE, metadata_fields, needs_plan, resolve, version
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

from tools.path_utils import OUTPUT_ROOT, PROJECT_ROOT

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

from tools.meta_tools import tool_search, load_tools, write_todos, update_plan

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


INDEX_TOOLS = {"build_video_index", "search_video"}


class ToolBindingMode(str, Enum):
    STATIC = "static"
    DYNAMIC = "dynamic"


class DynamicToolAgent:

    def __init__(
        self, 
        tools,
        checkpointer=None,
        thread_id=None,
        mcp_manager=None,
        tracker=None
        ):

        self.max_llm = int(os.getenv("AGENT_MAX_LLM_CALLS", "48"))
        self.max_tools = int(os.getenv("AGENT_MAX_TOOL_CALLS", "120"))
        self.max_seconds = float(os.getenv("AGENT_MAX_SECONDS", "900"))
        if min(self.max_llm, self.max_tools, self.max_seconds) <= 0 or not math.isfinite(self.max_seconds):
            raise ValueError("Execution budgets must be positive and finite")
        self.execution_mode = os.getenv("AGENT_EXECUTION_MODE", "E").upper()
        if self.execution_mode not in {"A","B","C","D","E"}:
            raise ValueError("AGENT_EXECUTION_MODE must be A, B, C, D or E")
        self.max_tokens = int(os.getenv("AGENT_MAX_TOKENS", "500000"))
        self.max_replans = int(os.getenv("AGENT_MAX_REPLANS", "4"))
        self.max_stalled = int(os.getenv("AGENT_MAX_STALLED", "5"))
        self.history_batches = int(os.getenv("AGENT_HISTORY_BATCHES", "6"))
        if min(self.max_tokens, self.max_stalled, self.history_batches) < 1 or self.max_replans < 0:
            raise ValueError("Invalid adaptive execution budget")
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

        self.binding_mode = ToolBindingMode(os.getenv("TOOL_BINDING_MODE", "static").strip().lower())
        self.enable_retrieval = self.binding_mode == ToolBindingMode.DYNAMIC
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

        if {plan_subtasks.name, submit_subtask.name, revise_subtask.name, annotate_evidence.name, write_todos.name, reflect_goal.name, recall_evidence.name, plan_followup.name}.intersection(self.tool_map):
            raise ValueError("Reserved tool name: write_todos")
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

    @staticmethod
    def frame_reference_paths(messages):
        paths = {}
        for message in reversed(messages):
            if isinstance(message, HumanMessage):
                break
            if not isinstance(message, ToolMessage) or message.status == "error":
                continue
            if message.name not in {"extract_frames", "extract_frame_at_timestamp"}:
                continue
            result = parse_tool_result(message.content) or {}
            for frame in result.get("frames", [result]):
                path = frame.get("image_path")
                if isinstance(path, str):
                    paths.setdefault(path.rsplit("/", 1)[-1], set()).add(path)

        return paths

    @staticmethod
    def resolve_frame_references(answer, messages):
        """Expand abbreviated frame names only when the current task identifies one file."""
        if not isinstance(answer, str) or ".jpg" not in answer:
            return answer
        paths = DynamicToolAgent.frame_reference_paths(messages)

        def expand(match):
            candidates = paths.get(match.group(), set())
            return next(iter(candidates)) if len(candidates) == 1 else match.group()

        return re.sub(r"(?<![\w/.-])frame_\d+\.jpg(?![\w./-])", expand, answer)

    @staticmethod
    def missing_delivery(state, answer):
        """Check objectively countable screenshot requests against observed artifacts."""
        query = state.get("current_query", "")
        if not re.search(r"截图|screenshot", query, re.I):
            return ""
        paths = DynamicToolAgent.frame_reference_paths(state["messages"])
        if not paths:
            return ""  # Other tools and prior turns may also supply images.
        required = 1
        segments = re.search(r"(\d+)\s*(?:段|segments?\b)", query, re.I)
        if segments and re.search(r"每段|each segment|per segment", query, re.I):
            required = int(segments.group(1))
        cited = sum(path in str(answer) for candidates in paths.values() for path in candidates)
        if cited < required:
            return f"正文需引用至少 {required} 个已观察截图路径，目前仅引用 {cited} 个。"
        return ""

    def remaining_seconds(self, state):
        deadline = state.get("deadline")
        return self.max_seconds if deadline is None else deadline - time.time()

    async def agent_node(
        self,
        state: ToolAgentState, *, phase=None
    ):

        print("\n[Node] Agent")

        if self.remaining_seconds(state) <= 0 or state.get("llm_calls", 0) >= self.max_llm:
            return self.partial_result(state, "执行预算已耗尽")
        if state.get("task_mode") == "direct":
            return self.direct_metadata(state)
        consumed = sum(state.get(k, 0) for k in ("input_tokens","output_tokens","expert_tokens"))
        if consumed >= self.max_tokens:
            return self.partial_result(state, "Token预算已达到")
        if (phase == "planner" and state.get("active_video") and "get_video_info" in self.tool_map
                and state.get("task_mode") == "plan" and not state.get("tool_calls")):
            call = dict(id=str(uuid4()), name="get_video_info", args={"video_path": state["active_video"]})
            names = list(dict.fromkeys([*state.get("selected_tool_names", []), "get_video_info"]))
            return {"messages": [AIMessage(content="", tool_calls=[call])],
                    "allowed_tool_names": ["get_video_info"], "selected_tool_names": names}
        fallback = fallback_frame_step(state) if self.execution_mode != "E" or phase == "frame" else None
        if fallback:
            if phase == "frame":
                fallback["allowed_tool_names"] = state.get("selected_tool_names", [])
            return fallback
        layered = self.execution_mode == "E"
        plan = state.get("subtask_plan", [])
        active = state.get("active_task_id", "")
        current = next((s for s in plan if s["id"] == active), None)
        stalled = state.get("stalled_steps", 0) >= self.max_stalled
        if stalled and (not layered or not current):
            return self.partial_result(state, "连续工具轮次无进展")
        bank = state.get("evidence_bank", {})
        goal = state.get("goal_review", {})
        visual = [e for e in bank.values() if e["tool"] == "visual_question_answer"]
        adaptive = self.execution_mode in {"C","D"} and bool(visual) and (state.get("todos") or state.get("task_mode") == "plan")
        reflection = bool(adaptive and state.get("completion_status") == "reflect")
        selected = [
            self.tool_map[name]
            for name in state.get("selected_tool_names", [])
        ]

        review = state.get("completion_status") == "continue_plan"
        index_unavailable = state.get("index_unavailable", False)
        if index_unavailable:
            selected = [tool for tool in selected if tool.name not in INDEX_TOOLS]
        active_tools = [write_todos] if review else [*selected, write_todos]

        review_tool = plan_followup if self.execution_mode == "C" else reflect_goal
        if adaptive and not review:
            active_tools.extend([review_tool, recall_evidence])
            if self.execution_mode == "D":
                active_tools.append(annotate_evidence)
        if reflection:
            active_tools = [review_tool]
        if self.enable_retrieval and not review and not reflection:
            active_tools.extend([tool_search, load_tools])

        forced = review_tool.name if reflection else write_todos.name if review else None
        if layered:
            active_tools = [t for t in active_tools if t.name != write_todos.name]
            if phase == "planner":
                active_tools = [plan_subtasks]
                if state.get("task_mode") == "plan":
                    forced = plan_subtasks.name
            elif phase == "replanner":
                active_tools, forced = [revise_subtask], revise_subtask.name
            elif phase == "executor":
                active_tools.extend([submit_subtask, annotate_evidence, recall_evidence])
                if stalled or state.get("subtask_calls", 0) >= self.max_stalled * 2:
                    forced = submit_subtask.name
            elif phase == "report":
                active_tools, forced = [], None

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
        model = self.llm.bind_tools(active_tools, **({"tool_choice": forced} if forced else {})) if active_tools else self.llm

        prompt = SYSTEM_PROMPT + (
            "\nFor tasks requiring evidence gathering across multiple steps, use write_todos when a plan will help track the deliverables. "
            "Skip planning for simple requests. Update progress immediately after observing results. "
            "Reuse completed work, cover every requested deliverable, and revise scope only with justification. "
            "根据用户目标、已有观察和可用工具自行选择采样范围、证据来源和下一步动作。"
            "引用工具实际返回的时间戳、截图路径及索引标识。"
            "一般任务直接使用业务工具。仅在需要管理多个交付项时使用计划。"
            "Complete items only with supporting evidence. If blocked, start the answer with [PARTIAL] and list remaining work."
        )

        prompt += "\nInspect the requested resource proactively. Use successful observations before claiming visual verification. If essential user input is missing, respond with [WAITING] and one question."
        if state.get("current_query") != state["messages"][-1].content:
            prompt += "\nCurrent task: " + state.get("current_query", "")
        if state.get("active_video"):
            prompt += "\nResolved video: " + state["active_video"]
        if state.get("grounding_retry"):
            prompt += "\nObtain a visual observation before answering. If inspection fails, report the limitation."
        if layered:
            if phase == "react":
                instruction = "直接解决当前请求。按需调用业务工具，取得充分证据后回答。"
            elif phase == "frame":
                instruction = "检查用户指定的单帧并依据观察回答。"
            elif not plan:
                instruction = "按原任务的交付要求制定有序子任务，每项写明验收条件。单帧观察和两个独立画面的对比均设 temporal=false。仅在用户要求验证连续过程、跨时身份或因果关系时设 true。相对时间使用已核实的时长计算；时长未知则保留相对位置。"
            elif not current:
                instruction = "按原目标汇总各项结果，引用证据编号、时间戳和真实截图路径，说明未解决事项。" + json.dumps(plan, ensure_ascii=False)
            elif current["status"] == "pending":
                instruction = "只处理当前子任务。用业务工具取得证据，通过 submit_subtask 提交验收结果。证据不足时提交已确认部分和剩余问题。" + json.dumps(current, ensure_ascii=False)
            else:
                instruction = "评估当前子任务的阻碍，决定更换动作重试还是暂缓并继续后续任务。" + json.dumps(current, ensure_ascii=False)
            metadata = state.get("video_records", {}).get(state.get("active_video"), {})
            duration = metadata.get("metadata", {}).get("duration_seconds")
            if (duration and metadata.get("metadata_version") == state.get("resource_version")
                    and isinstance(duration, (float, int)) and math.isfinite(duration)):
                instruction += f"\n已核实视频时长 {duration} 秒，全片中点 {duration / 2:.3f} 秒。"
            prompt = SYSTEM_PROMPT + "\n" + instruction
        if adaptive:
            prompt += ("\n围绕用户交付要求反思。识别跨帧身份冲突，单帧不能证明连续动作、因果、全片缺失或结局。"
                       "先用证据ID引用观察。存在核心缺口时用 reflect_goal 登记问题及新增任务，通过 focus_gap 指明下一步想回答的问题，自选合适工具验证；"
                       "不要重复同一观察。用 recall_evidence 恢复原始记录。新增证据返回后再次反思，说明修正了哪些结论。"
                       "跨帧主张设置 scope=across_frames；更正主张时用 supersedes 标记旧主张。报告区分观察、推断、假设；核心要求须有依据，最终正文按主张引用证据编号如 [E17]。")
        if layered and current and current["status"] in {"blocked", "partially_supported"}:
            review_ids = current.get("evidence_review", {}).get("observation_ids", [])
            observations = {eid: {k:bank[eid].get(k) for k in ("seconds","path","status","observation")} for eid in review_ids if eid in bank}
            prompt += ("\n调整计划前核对所选时间区间内的已有视觉观察。未指定区间时列出当前任务的观察。"
                       "检查待核实问题的前提；若观察已回答或缩小问题，自主更新问题或验收；否则说明现有画面缺少什么，"
                       "决定是否定向补采。未观察到连续过程不能说明该时段没有采样。\n"
                       + json.dumps(observations, ensure_ascii=False))
        if self.execution_mode == "C":
            prompt = prompt.replace("reflect_goal", "plan_followup")
        if index_unavailable:
            prompt += "\nIndex processing stopped before a usable result was returned. Index tools are unavailable for this task. Use observed frames or independent frame extraction and visual QA. Revise optional implementation steps with a reason. If the user explicitly required the index, return [PARTIAL]."
        if review:
            prompt += "\nThe preceding draft is unsubmitted. Compare it with each open todo. Update finished items via write_todos, gather missing evidence, then deliver the complete report. If blocked, report [PARTIAL] and the blocker."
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

        checks = candidate_checks(bank) if self.execution_mode in {"C", "D","E"} else []
        if self.execution_mode != "A" and bank:
            rounds = [i for i,m in enumerate(messages) if isinstance(m, AIMessage) and m.tool_calls]
            humans = [i for i,m in enumerate(messages) if isinstance(m, HumanMessage)]
            turn_start = humans[-1] if humans else 1
            rounds = [i for i in rounds if i > turn_start]
            if len(rounds) > self.history_batches:
                cut = rounds[-self.history_batches]
                messages = [messages[0], messages[turn_start], *messages[cut:]]
                self.resource_tracker.record("compression", removed=cut-turn_start-1,
                    goal=state.get("original_goal"), open_issues=issues(goal), todos=state.get("todos", []),
                    unverified_searches=[c for c in checks if not c["observations"]],
                    evidence_notes={k:v["note"] for k,v in bank.items() if v.get("note")},
                    plan_version=len(state.get("plan_versions", [])))
        if bank and self.execution_mode != "A":
            context = dict(goal=state.get("original_goal", state.get("current_query")), evidence=evidence_context(bank))
            if adaptive and self.execution_mode == "D":
                messages = reference_repeated_answers(messages, bank)
            if adaptive:
                context["original_deliverables"] = state.get("deliverables", [])
                context["review"] = goal
                context["candidate_checks"] = checks
                if checks:
                    messages[0] = messages[0].model_copy(update={"content": messages[0].content +
                        "\n检索候选不是事实。candidate_checks 中 observations 为空表示缺少对应画面验证。根据目标选择候选，调用 VQA；取得观察后用证据备注或计划更新记录判断。回读旧结果不能验证新候选。"})
                context["plan_version"] = len(state.get("plan_versions", []))
            messages[0] = messages[0].model_copy(update={"content":messages[0].content +
                "\nTask records (data):\n" + json.dumps(context, ensure_ascii=False)})
        todos = state.get("todos", [])
        delivering = bool(todos) and all(t["status"] == "completed" for t in todos)
        if delivering and not reflection and not (adaptive and issues(goal)):
            instruction = (
                "现在向用户提交可独立阅读的完整成果。逐项对照原任务，直接给出正文、实际证据和仍待证实之处。"
                "完成通知不能替代正文。已有证据充足时直接写报告。\n原任务：" + state["current_query"]
            )
            if state.get("report_draft"):
                instruction += "\n未提交的草稿（可修订）：\n" + state["report_draft"]
            if state.get("delivery_issue"):
                instruction += "\n上次交付缺口：" + state["delivery_issue"]
            messages.append(HumanMessage(content=instruction))
        if (adaptive or layered) and state.get("completion_status") == "revise_delivery" and not delivering:
            messages.append(HumanMessage(content=state.get("delivery_issue") or "请提交目标所要求的完整正文。"))
        if review and not reflection:
            messages.append(HumanMessage(content=(
                "请现在调用 write_todos，依据已有证据逐项核对状态并保留稳定 id。"
                "仍缺证据的事项保持未完成。随后继续执行或交付包含时间戳、完整截图路径的报告。"
            )))
        start = time.perf_counter()

        try:

            response = await asyncio.wait_for(model.ainvoke(messages), self.remaining_seconds(state))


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

            return {
                **self.partial_result(state, f"模型调用失败 ({type(exc).__name__})"),
                "llm_calls": state.get("llm_calls", 0) + 1,
            }

        elapsed = time.perf_counter() - start

        invalid_submission = layered and bool(response.invalid_tool_calls)
        if invalid_submission:
            # Do not replay malformed provider arguments on the next controller request.
            extra = {k:v for k,v in response.additional_kwargs.items() if k not in {"tool_calls", "function_call"}}
            response = response.model_copy(update={
                "additional_kwargs":extra, "invalid_tool_calls":[],
                "content":response.content if response.tool_calls else "The last tool arguments were invalid JSON. Resubmit a concise valid call.",
            })
        if any(call["name"] == "visual_question_answer" for call in response.tool_calls):
            root = (PROJECT_ROOT / os.getenv("VIDEOAGENT_OUTPUT_DIR", "outputs")).resolve()
            calls = prepare_calls(response.tool_calls, verified_inputs(state["messages"]), root)
            response = response.model_copy(update={"tool_calls": calls})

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


        final = {"messages": [response], "completion_status": "running"}
        if not response.tool_calls:
            if any(t["status"] != "completed" for t in state.get("todos", [])):
                reason = "模型停止时仍有未完成事项"
                if isinstance(response.content, str) and response.content.startswith("[PARTIAL]"):
                    reason = response.content.removeprefix("[PARTIAL]").strip()
                if str(response.content).startswith("[PARTIAL]") or state.get("completion_status") == "continue_plan":
                    final = self.partial_result(state, reason)
                else:
                    final = {"messages": [response], "completion_status": "continue_plan",
                             "report_draft": str(response.content)}
            elif isinstance(response.content, str) and response.content.startswith("[PARTIAL]"):
                final["completion_status"] = "partial"
            else:
                final["completion_status"] = "completed"
                answer = self.resolve_frame_references(response.content, state["messages"])
                issue = self.missing_delivery(state, answer) if delivering else ""
                if issue and state.get("delivery_issue"):
                    final = self.partial_result(state, issue)
                elif issue:
                    final.update(completion_status="revise_delivery", delivery_issue=issue)
                elif answer != response.content:
                    final["messages"] = [response.model_copy(update={"content": answer})]
        proposed_final = final.get("completion_status") in {"completed","continue_plan","partial","revise_delivery"}
        if adaptive and not response.tool_calls and proposed_final:
            stale = goal.get("evidence_count", -1) < len(bank)
            unresolved = self.execution_mode == "D" and issues(goal)
            cited = set(re.findall(r"\bE[0-9]+\b", str(response.content)))
            missing_citations = self.execution_mode == "D" and not unresolved and any(
                not cited.intersection(r["evidence"]) for r in goal.get("requirements", []))
            if missing_citations and not stale and not str(response.content).startswith("[PARTIAL]"):
                issue = "逐项交付用户要求，并在正文引用各项要求实际关联的证据编号 [E...]"
                if state.get("delivery_issue") == issue:
                    final = self.partial_result(state, issue)
                else:
                    final.update(messages=[response], completion_status="revise_delivery", delivery_issue=issue)
            if stale or unresolved:
                if state.get("replans", 0) >= self.max_replans and not stale:
                    final = self.partial_result(state, "重规划预算已耗尽")
                else:
                    final = {"messages":[response], "completion_status":"reflect","report_draft":str(response.content)}
        if layered and plan and not response.tool_calls:
            if current:
                final = {"messages":[response], "completion_status":"subtask_continue",
                         "stalled_steps":state.get("stalled_steps", 0)+1}
            else:
                cited = set(re.findall(r"\bE[0-9]+\b", str(response.content)))
                missing = any(not cited.intersection(s.get("evidence", [])) for s in plan if s["status"] == "supported")
                if missing and not state.get("delivery_issue"):
                    final.update(completion_status="revise_delivery", delivery_issue="逐项引用验收证据编号")
                elif missing:
                    final = self.partial_result(state, "最终报告缺少子任务证据引用")
                elif any(s["status"] != "supported" for s in plan):
                    unresolved = [s["requirement"] + "：" + (s.get("open_question") or s.get("finding", "")) for s in plan if s["status"] != "supported"]
                    final.update(completion_status="partial", messages=[response.model_copy(update={"content": "[PARTIAL] " + str(response.content) + "\n待核实：" + "；".join(unresolved)})])
        if invalid_submission and not response.tool_calls:
            final = {"messages":[response], "completion_status":"subtask_continue",
                     "stalled_steps":state.get("stalled_steps",0)+1}
        if layered and not plan and state.get("task_mode") == "plan" and not response.tool_calls:
            final = {"messages": [response], "completion_status": "subtask_continue",
                     "stalled_steps": state.get("stalled_steps", 0) + 1}
        if layered:
            final["allowed_tool_names"] = [tool.name for tool in active_tools]
        if layered and current:
            final["subtask_calls"] = state.get("subtask_calls", 0) + 1
        if final.get("completion_status") == "partial":
            final["completion_status"] = "partially_completed" if bank else "failed"
        if not response.tool_calls and str(response.content).startswith("[WAITING]"):
            final = {"completion_status":"waiting_for_user", "waiting_goal":state["current_query"],
                     "messages":[AIMessage(content=str(response.content)[9:].strip())]}
        elif not response.tool_calls and state.get("needs_visual") and not any(
            row.get("observation") and row.get("status") in {"answered","returned"} for row in visual
        ) and final.get("completion_status") == "completed":
            if state.get("grounding_retry"):
                final = {"completion_status":"failed", "messages":[AIMessage(content="未获得可验证的视觉观察，无法确认答案。")]}
            else:
                final = {"completion_status":"ground", "grounding_retry":True,
                         "messages":[AIMessage(content="需要检查视频画面。")]}
        if not response.tool_calls and final.get("completion_status") in {"completed", "partially_completed"}:
            cited = set(re.findall(r"\bE[0-9]+\b", str(response.content)))
            if cited.difference(bank):
                final = self.partial_result(state, "答案引用了无法核实的证据编号")
        if not response.tool_calls and final.get("completion_status") == "completed" and state.get("needs_visual"):
            query = state["current_query"]
            aggregate = re.search(r"多少|总数|how many|total number", query, re.I)
            localized = re.search(r"画面中|截图|第.{0,6}帧|\d+\s*(?:秒|seconds?)|this frame", query, re.I)
            samples = {row["seconds"] for row in visual if row.get("status") == "answered" and row.get("seconds") is not None}
            record = state.get("video_records", {}).get(state.get("active_video"), {})
            frame_count = record.get("metadata", {}).get("frame_count")
            if aggregate and not localized and samples and (not frame_count or len(samples) < frame_count):
                findings = [f"[{key}] {row['seconds']} s：{row['observation']}" for key,row in bank.items()
                            if row.get("tool") == "visual_question_answer" and row.get("status") == "answered"
                            and row.get("seconds") is not None and row.get("observation")]
                if findings:
                    answer = ("已检查的采样画面提供以下观察。采样未覆盖全片，无法确认全片总数。\n"
                              + "\n".join(findings[:12]))
                    final = {"messages":[AIMessage(content=answer)], "completion_status":"partially_completed"}
        if consumed + usage.get("input_tokens",0) + usage.get("output_tokens",0) >= self.max_tokens:
            final = self.partial_result(state, "Token预算已达到")
        return {
            **final,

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
        cache = dict(state.get("observation_cache", {}))
        failures = set(state.get("failed_requests", []))
        signatures = {}
        dispatched = set()
        refresh = bool(re.search(r"重新|刷新|refresh", state.get("current_query", ""), re.I))

        todos = state.get("todos", [])
        call_focus = {}
        approved_sources = {}
        bank = dict(state.get("evidence_bank", {}))
        goal = state.get("goal_review", {})
        deliverables = list(state.get("deliverables", []))
        versions = list(state.get("plan_versions", []))
        replans = state.get("replans", 0)
        expert_tokens = state.get("expert_tokens", 0)
        progress = False
        plan = state.get("subtask_plan", [])
        active = state.get("active_task_id", "")
        boundary = False
        admitted = 0
        stopped = None
        for call in calls:

            name = call["name"]
            key = request_key(name, call["args"], state.get("active_video", ""))
            signature = key or json.dumps([name, call["args"]], sort_keys=True)
            signatures[call["id"]] = (key, signature)
            call_start = time.perf_counter()
            loaded_before = set(names)
            event_kind = None

            # Meta tools are handled locally, never sent to the MCP server.
            if state.get("tool_calls", 0) + admitted >= self.max_tools or self.remaining_seconds(state) <= 0:
                stopped = "工具调用或时间预算已耗尽"
                results.append(ToolMessage(content=stopped, tool_call_id=call["id"], name=name, status="error"))
                continue
            admitted += 1
            if self.execution_mode == "E" and state.get("task_mode") != "direct" and name not in state.get("allowed_tool_names", []):
                results.append(ToolMessage(name=name, tool_call_id=call["id"], status="error", content="Tool unavailable in this phase."))
                continue
            local_review = plan_followup.name if self.execution_mode == "C" else reflect_goal.name
            if self.execution_mode == "E" and (boundary or (len(calls) > 1 and name in {plan_subtasks.name, submit_subtask.name, revise_subtask.name})):
                results.append(ToolMessage(name=name, tool_call_id=call["id"], status="error", content="Submit a plan boundary alone."))
                continue
            if self.execution_mode == "E" and name in {plan_subtasks.name, submit_subtask.name, revise_subtask.name}:
                event_kind = "subtask"
                try:
                    if name == revise_subtask.name and replans >= self.max_replans and call["args"].get("decision") == "retry":
                        raise ValueError("Retry budget exhausted; defer this task.")
                    plan, active = transition(name, call["args"], plan, active, bank)
                    boundary = progress = True
                    if name == revise_subtask.name:
                        replans += int(call["args"].get("decision") == "retry")
                    versions.append(dict(version=len(versions)+1, action=name, active_task_id=active, arguments=call["args"]))
                    self.resource_tracker.record("subtask_transition", active_task_id=active, action=name, arguments=call["args"])
                    value, status = f"Recorded. Active task: {active or 'final report'}", "success"
                except ValueError as exc:
                    value, status = str(exc), "error"
                results.append(ToolMessage(name=name, tool_call_id=call["id"], content=value, status=status))
            elif name == annotate_evidence.name and self.execution_mode in {"D","E"}:
                event_kind = "annotation"
                try:
                    first_note = save_note(bank, call["args"])
                    progress = progress or first_note
                    value, status = "Evidence note saved. Goal status unchanged.", "success"
                except ValueError as exc:
                    value, status = str(exc), "error"
                results.append(ToolMessage(name=name, tool_call_id=call["id"], content=value, status=status))
            elif name in {local_review, recall_evidence.name} and (self.execution_mode in {"C","D"} or (self.execution_mode == "E" and name == recall_evidence.name)):
                event_kind = "reflection" if name == local_review else "recall"
                try:
                    if name == recall_evidence.name:
                        value = read_original(bank, call["args"].get("evidence_id"), state["messages"])
                    else:
                        validator = validate_followup if self.execution_mode == "C" else validate_review
                        updated = validator(call["args"], goal, bank)
                        if self.execution_mode == "D" and deliverables:
                            required = {r["content"] for r in updated["requirements"]}
                            if set(deliverables) - required:
                                raise ValueError("Review every original deliverable, preserving its exact content")
                        action = updated["next_action"]
                        if action and action != goal.get("next_action"):
                            if replans >= self.max_replans:
                                stopped = "重规划预算已耗尽"
                                raise ValueError(stopped)
                            replans += 1
                            todos = [*todos, {"id":"revision-"+uuid4().hex[:8],"content":action,"status":"pending"}]
                            versions.append(dict(version=len(versions)+1, reason=updated["reason"], todos=todos))
                        progress = progress or updated != goal
                        goal = updated
                        self.resource_tracker.record("goal_review", review=goal, replans=replans)
                        value = "Review recorded. Execute the evidence-driven next action." if action else "Review recorded."
                    status = "success"
                except ValueError as exc:
                    value, status = str(exc), "error"
                results.append(ToolMessage(name=name, tool_call_id=call["id"], content=value, status=status))
            elif name == write_todos.name:
                event_kind = "planning"
                try:
                    updated = update_plan(todos, call["args"])
                    requested = call["args"].get("requirements")
                    if requested:
                        if len(set(requested)) != len(requested) or (deliverables and requested != deliverables):
                            raise ValueError("Keep the original distinct requirements across revisions")
                        if not deliverables and self.execution_mode == "D":
                            deliverables = requested
                    scope = {t["id"]: t["content"] for t in todos}
                    revised_scope = {t["id"]: t["content"] for t in updated}
                    if goal and todos and scope != revised_scope:
                        if not call["args"].get("reason"):
                            raise ValueError("Explain this evidence-driven plan revision")
                        if replans >= self.max_replans:
                            stopped = "重规划预算已耗尽"
                            raise ValueError(stopped)
                        replans += 1
                    if {t["id"]:t["status"] for t in todos} == {t["id"]:t["status"] for t in updated} and scope.keys() == revised_scope.keys():
                        updated = todos
                    if updated != todos:
                        self.resource_tracker.record("todo_update", previous=todos, todos=updated,
                                                 reason=call["args"].get("reason"))
                    if updated != todos:
                        progress = True
                        versions.append(dict(version=len(versions)+1,reason=call["args"].get("reason") or "Todo progress",todos=updated))
                    msg = json.dumps(updated if updated != todos else {"status":"no_change","message":"Execute a pending action or finish if blocked."}, ensure_ascii=False)
                    if updated == todos:
                        event_kind = "duplicate"
                    todos = updated
                    status = "success"
                except ValueError as exc:
                    msg, status = str(exc), "error"
                results.append(ToolMessage(content=msg, tool_call_id=call["id"], name=name, status=status))
            elif self.enable_retrieval and name == tool_search.name:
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

            elif name in allowed_names and key and not refresh and cache_valid(cache.get(key)):
                event_kind = "cached"
                results.append(ToolMessage(name=name, tool_call_id=call["id"], content=cache[key]["content"]))
            elif name in allowed_names and (signature in failures or signature in dispatched):
                event_kind = "duplicate"
                results.append(ToolMessage(name=name, tool_call_id=call["id"], status="error",
                    content="Unchanged request already attempted. Change the failed arguments or use another action."))
            elif state.get("index_unavailable") and name in INDEX_TOOLS:
                event_kind = "not_loaded"
                results.append(ToolMessage(name=name, tool_call_id=call["id"], status="error",
                                           content="Index outcome unknown. Use direct video evidence; index tools are disabled for this task."))
            elif name in allowed_names:
                if name == "visual_question_answer" and isinstance(call["args"].get("image_paths"), list):
                    root = (PROJECT_ROOT / os.getenv("VIDEOAGENT_OUTPUT_DIR", "outputs")).resolve()
                    try:
                        paths = await approved_paths(call["args"]["image_paths"], verified_inputs(state["messages"]),
                                                     root, self.remaining_seconds(state))
                    except (ValueError, PermissionError) as exc:
                        results.append(ToolMessage(name=name, tool_call_id=call["id"], status="error", content=str(exc)))
                        if isinstance(exc, PermissionError):
                            stopped = str(exc)
                        continue
                    approved_sources[call["id"]] = dict(zip(paths, call["args"]["image_paths"]))
                    call = {**call, "args": {**call["args"], "image_paths": paths}}
                call_focus[call["id"]] = goal.get("focus_gap")
                dispatched.add(signature)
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
                    output = await asyncio.wait_for(self.tool_node.ainvoke(normal_calls), self.remaining_seconds(state))
                else:
                    # Stable dispatch facade: cached agents keep schemas, not
                    # executable references to a previous connection.
                    output = []
                    fatal = False
                    spent = state.get("input_tokens",0) + state.get("output_tokens",0) + expert_tokens
                    for call in normal_calls:
                        if spent >= self.max_tokens:
                            stopped = "Token预算已耗尽"
                            message = failed_message(call, "token_budget", stopped, executed=False)
                        elif fatal:
                            message = failed_message(
                                call, "mcp_batch_skipped", "Skipped after infrastructure failure.",
                                fatal=True, executed=False,
                            )
                        else:
                            message = await asyncio.wait_for(self.mcp_manager.invoke(call), self.remaining_seconds(state))
                        output.append(message)
                        parsed = parse_tool_result(message.content) or {}
                        spent += ResourceTracker.normalize_usage(parsed.get("usage") or {}).get("total_tokens") or 0
                        fatal = fatal or parsed.get("infrastructure_failure") is True

            except TimeoutError:
                stopped = "工具超时，未确认执行结果"
                if self.mcp_manager is None:
                    output = []
                returned = {m.tool_call_id for m in output}
                output.extend(ToolMessage(content=stopped, name=c["name"], tool_call_id=c["id"], status="error")
                              for c in normal_calls if c["id"] not in returned)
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

            key, signature = signatures[call_id]
            if kind == "business" and status == "failed" and not parsed.get("infrastructure_failure") and not message.additional_kwargs.get("mcp_recovery", {}).get("reconnected"):
                failures.add(signature)
            if kind == "business" and key and status == "success":
                entry = cache_entry(message.name, parsed, message.content)
                if entry:
                    cache[key] = entry
                    if len(cache) > 48:
                        del cache[next(iter(cache))]
            if kind == "cached" and not any(row["signature"] == json.dumps([message.name, next(c["args"] for c in calls if c["id"] == call_id)], sort_keys=True, ensure_ascii=False) for row in bank.values()):
                collect_evidence(bank, message, next(c["args"] for c in calls if c["id"] == call_id))
            # 通用的专家模型 Usage 提取。
            # 不依赖具体业务工具的名称。
            if kind == "business" and status in {"success", "partial"}:
                arguments = next(c["args"] for c in calls if c["id"] == call_id)
                before = len(bank)
                collect_evidence(bank, message, arguments, call_focus.get(call_id))
                if call_id in approved_sources:
                    for n in range(before + 1, len(bank) + 1):
                        row = bank[f"E{n}"]
                        for staged, original in approved_sources[call_id].items():
                            if staged != original and row.get("path") and (PROJECT_ROOT / row["path"]) == (PROJECT_ROOT / staged):
                                row["source_path"] = original
                progress = progress or len(bank) > before
            usage = parsed.get("usage") if kind == "business" else None

            if (
                isinstance(usage, dict)
                and parsed.get("model")
            ):

                expert_tokens += ResourceTracker.normalize_usage(usage).get("total_tokens") or 0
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

            if tool_name == "get_video_info" and active_video == state.get("active_video") and state.get("resource_version") and parse_tool_result(message.content) == records.get(active_video, {}).get("metadata"):
                records[active_video]["metadata_version"] = state["resource_version"]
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
            "messages": results, "observation_cache":cache, "failed_requests":sorted(failures),
            "task_mode": "plan" if todos or plan else state.get("task_mode","react"),
            "subtask_plan":plan, "active_task_id":active, "subtask_calls":0 if boundary else state.get("subtask_calls",0),
            "deliverables":deliverables, "evidence_bank":bank, "goal_review":goal, "replans":replans, "plan_versions":versions,
            "expert_tokens":expert_tokens, "stalled_steps":0 if progress else state.get("stalled_steps",0)+1,
            "todos": todos,
            "completion_status": stopped or "running",
            "selected_tool_names": names,
            "video_records": memory_state["video_records"],
            "active_video": memory_state["active_video"],
            "tool_calls": state.get("tool_calls", 0)
                        + admitted
        }

    @staticmethod
    def partial_result(state, reason):
        todos = state.get("todos", [])
        done = [t["content"] for t in todos if t["status"] == "completed"]
        pending = [t["content"] for t in todos if t["status"] != "completed"]
        for step in state.get("subtask_plan", []):
            detail = step["requirement"] + "：" + step.get("finding", step["acceptance"])
            (done if step["status"] == "supported" else pending).append(detail)
            if step.get("open_question"):
                pending.append(step["open_question"])
        evidence = []
        bank = state.get("evidence_bank", {})
        paths = {row["path"] for row in bank.values() if row.get("path")}
        if paths:
            evidence.append(f"已取得 {len(paths)} 个不同截图路径。")
        for key, row in bank.items():
            if row.get("observation"):
                time_label = f"{row['seconds']} s " if row.get("seconds") is not None else ""
                evidence.append(f"[{key}] {time_label}{row.get('path') or ''} — {row['observation']}")
            if row.get("note"):
                note = row["note"]
                evidence.append(f"[{key}] Agent 判断：{note['assessment']}")
                if note["open_question"]:
                    pending.append(f"[{key}] {note['open_question']}")
        observations = list(evidence)
        evidence = []
        for message in reversed(state["messages"]):
            if isinstance(message, HumanMessage):
                break
            if isinstance(message, ToolMessage) and message.name not in {
                write_todos.name, load_tools.name, tool_search.name, annotate_evidence.name,
                recall_evidence.name, reflect_goal.name, plan_followup.name,
            } and message.status != "error":
                if bank and message.name in {"extract_frames", "extract_frame_at_timestamp", "visual_question_answer"}:
                    continue
                parsed = parse_tool_result(message.content)
                if parsed and ("error" in parsed or parsed.get("status") == "error"):
                    continue
                content = json.dumps(parsed, ensure_ascii=False) if parsed else str(message.content)
                evidence.append(f"{message.name}: {content[:1600]}")
        if state.get("goal_review"):
            pending += issues(state["goal_review"])
        elif state.get("deliverables"):
            pending += state["deliverables"]
        status = "budget_exhausted" if any(x in reason for x in ("预算", "超时", "TimeoutError")) else "partially_completed" if observations or evidence else "failed"
        answer = "\n".join([{"budget_exhausted":"预算耗尽：","partially_completed":"任务部分完成：","failed":"任务未完成："}[status] + reason, "已完成：" + ("、".join(done) or "暂无标记为完成的计划项"),
                            *reversed(evidence), *observations, "待完成：" + ("、".join(pending) or state.get("current_query", ""))])
        return {"messages": [AIMessage(content=answer)], "completion_status": status}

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
            if message.name in INDEX_TOOLS and parsed.get("error_type") == "index_worker_terminated":
                return "use_evidence"
            if parsed.get("infrastructure_failure") is True:
                if parsed.get("error_type") == "mcp_batch_skipped":
                    continue
                if message.name == "build_video_index" and parsed.get("error_type") == "mcp_execution_unknown":
                    return "use_evidence"
                return "infrastructure_failure"
        return "partial" if state.get("completion_status") not in (None, "running") else "agent"

    async def infrastructure_failure(self, state):
        # Commit a complete AI/tool transcript before reporting API failure.
        result = self.partial_result(state, "MCP 服务不可用，或工具执行状态未知")
        result["messages"][0].additional_kwargs["infrastructure_failure"] = True
        return result

    def prepare_task(self, state):
        query = state["current_query"]
        source, problem = resolve(query, state.get("active_video"), state.get("video_records", {}))
        waiting = state.get("waiting_goal")
        reference = REFERENCE.search(query)
        supplement = (reference and not query[reference.end():].strip(" 。.") and
                      not re.search(r"查询|分析|描述|多久|帧率|画面|duration|describe", query[:reference.end()], re.I))
        parameter = re.fullmatch(r"(?:第|从|在|用)?\s*\d+(?:\.\d+)?\s*(?:秒|分钟|帧|个|s|seconds?)?[。.]?", query.strip(), re.I)
        if waiting and parameter:
            query = waiting + "（用户补充：" + query + "）"
        if waiting and supplement:
            query = waiting
        fields = metadata_fields(query)
        direct = bool(fields and "get_video_info" in self.tool_map)
        visual = bool("visual_question_answer" in self.tool_map and
                      (reference or source or re.search(r"视频|画面|角色|video|scene", query, re.I)))
        if problem and reference or (direct or visual) and not source:
            return {"waiting_goal": query, "completion_status": "waiting_for_user",
                    "messages": [AIMessage(content=problem or "请提供要查看的视频文件名或路径。")]}
        if direct:
            mode = "direct"
        elif self.execution_mode == "E" and frame_request(query):
            mode = "frame"
        elif needs_plan(query):
            mode = "plan"
        else:
            mode = "react"
        names = list(self.tool_map)
        if self.enable_retrieval:
            hint = "get_video_info" if direct else query
            if visual and not direct:
                hint += " visual_question_answer " + ("timestamp" if re.search(r"秒|seconds?", query) else "scene")
            names = [t.name for t in self.retriever.retrieve(hint, self.top_k)]
            if direct:
                names = ["get_video_info"]
            for name, dependency in [("search_video", "build_video_index"),
                                     ("visual_question_answer", "extract_frame_at_timestamp" if re.search(r"秒|seconds?", query) else "extract_frames")]:
                if name in names and dependency in self.tool_map and dependency not in names:
                    names.append(dependency)
        self.resource_tracker.record("initial_retrieval" if self.enable_retrieval else "static_binding", active_tools=names, mode=mode)
        return {"task_mode": mode, "metadata_fields": fields, "active_video": source,
                "resource_version": version(source) if source else [], "waiting_goal": "",
                "needs_visual": visual and not direct, "grounding_retry": False,
                "selected_tool_names": names, "original_goal": query, "current_query": query}

    def direct_metadata(self, state):
        path = state["active_video"]
        record = state.get("video_records", {}).get(path, {})
        fields = state["metadata_fields"]
        data = record.get("metadata", {})
        keys = [key for field in fields for key in (["width", "height"] if field == "resolution" else [field])]
        if (record.get("metadata_version") == state.get("resource_version")
                and all(data.get(key) is not None for key in keys)
                and (state.get("tool_calls") or not re.search(r"刷新|重新|refresh", state["current_query"], re.I))):
            if not state.get("tool_calls"):
                self.resource_tracker.record("metadata_cache_hit", video_path=path)
            labels = {"width":"宽度（像素）", "height":"高度（像素）", "fps":"帧率（fps）",
                      "frame_count":"总帧数", "duration_seconds":"时长（秒）"}
            answer = "，".join(f"{labels[key]}：{data[key]}" for key in keys)
            format_request = SHORT_NUMERIC_FORMAT.search(state["current_query"].strip())
            if format_request:
                units = {"width":"像素", "height":"像素", "fps":" fps", "frame_count":"帧", "duration_seconds":"秒"}
                answer = "，".join(str(data[k]) + (units[k] if "单位" in format_request[0] else "") for k in keys)
            return {"messages":[AIMessage(content=answer)], "completion_status":"completed"}
        if state.get("tool_calls"):
            return {"messages":[AIMessage(content="未获得有效的视频元信息。")], "completion_status":"failed"}
        call = {"id":str(uuid4()), "name":"get_video_info", "args":{"video_path":path}}
        return {"messages":[AIMessage(content="", tool_calls=[call])]}

    def control_progress(self, state):
        active = state.get("active_task_id")
        plan = state.get("subtask_plan", [])
        current = next((row for row in plan if row["id"] == active), None)
        if current is None:
            return {}
        pending = current["status"] == "pending"
        stalled = state.get("stalled_steps", 0) >= self.max_stalled
        exhausted = state.get("subtask_calls", 0) >= 2 * self.max_stalled
        if pending and (stalled or exhausted):
            action = submit_subtask.name
            args = dict(task_id=active, outcome="blocked", evidence=[],
                        finding="当前执行尝试达到停滞或轮次上限", open_question=current["acceptance"])
        elif not pending and (stalled or state.get("replans", 0) >= self.max_replans):
            action = revise_subtask.name
            args = dict(task_id=active, decision="defer", reason="重规划停滞或重试预算已耗尽")
        else:
            return {}
        plan, active = transition(action, args, plan, active, state.get("evidence_bank", {}))
        versions = state.get("plan_versions", [])
        event = dict(version=len(versions)+1, action=action, active_task_id=active, arguments=args)
        self.resource_tracker.record("progress_control", **event)
        return dict(subtask_plan=plan, active_task_id=active, subtask_calls=0,
                    stalled_steps=0, plan_versions=[*versions, event])

    def build_execution_graph(self, builder):
        def phase(state):
            if state.get("task_mode") in {"direct", "frame", "react"}:
                return state["task_mode"]
            plan = state.get("subtask_plan", [])
            if not plan:
                return "planner"
            active = state.get("active_task_id")
            if not active:
                return "report"
            current = next(step for step in plan if step["id"] == active)
            return "executor" if current["status"] == "pending" else "replanner"

        def after_model(state):
            if state.get("completion_status") in {"ground", "subtask_continue", "revise_delivery"}:
                return "progress"
            return tools_condition(state)

        builder.add_node("prepare_task", self.prepare_task)
        builder.add_edge(START, "prepare_task")
        builder.add_conditional_edges("prepare_task", lambda s: END if s.get("completion_status") == "waiting_for_user" else "progress", [END, "progress"])
        builder.add_node("progress", self.control_progress)
        phases = ["direct", "frame", "react", "planner", "executor", "replanner", "report"]
        def dispatch(state):
            if phase(state) == "replanner" and state.get("replans", 0) >= self.max_replans:
                return "progress"
            return phase(state)

        builder.add_conditional_edges("progress", dispatch, [*phases, "progress"])
        for name in phases:
            builder.add_node(name, partial(self.agent_node, phase=name))
            builder.add_conditional_edges(name, after_model, ["progress", "tools", END])
        builder.add_node("tools", self.execute_node)
        builder.add_conditional_edges("tools", self.route_after_tools, {
            "agent": "progress", "partial": "partial", "use_evidence": "use_evidence",
            "infrastructure_failure": "infrastructure_failure"})
        builder.add_node("partial", lambda s: self.partial_result(s, s["completion_status"]))
        builder.add_node("use_evidence", lambda s: {"index_unavailable": True, "completion_status": "running"})
        builder.add_edge("use_evidence", "progress")
        builder.add_node("infrastructure_failure", self.infrastructure_failure)
        builder.add_edge("infrastructure_failure", END)
        builder.add_edge("partial", END)
        return builder.compile(checkpointer=self.checkpointer)

    def build_graph(self):

        builder = StateGraph(
            ToolAgentState
        )

        if self.execution_mode == "E":
            return self.build_execution_graph(builder)

        builder.add_node(
            "agent",
            self.agent_node
        )

        builder.add_node(
            "tools",
            self.execute_node
        )

        builder.add_node("prepare_task", self.prepare_task)
        builder.add_edge(START, "prepare_task")
        builder.add_conditional_edges("prepare_task", lambda s: END if s.get("completion_status") == "waiting_for_user" else "agent", [END, "agent"])

        builder.add_conditional_edges(
            "agent",
            lambda state: "agent" if state.get("completion_status") in {"ground","continue_plan", "revise_delivery", "reflect","subtask_continue"} else tools_condition(state),
            {
                "agent": "agent",
                "tools": "tools",
                "__end__": END
            }
        )

        builder.add_node("partial", lambda state: self.partial_result(state, state["completion_status"]))
        builder.add_edge("partial", END)
        builder.add_node("use_evidence", lambda state: {"index_unavailable": True, "completion_status": "running"})
        builder.add_edge("use_evidence", "agent")
        builder.add_node("infrastructure_failure", self.infrastructure_failure)
        builder.add_conditional_edges("tools", self.route_after_tools, {
            "agent": "agent", "partial": "partial", "use_evidence": "use_evidence", "infrastructure_failure": "infrastructure_failure",
        })
        builder.add_edge("infrastructure_failure", END)

        return builder.compile(
            checkpointer=self.checkpointer
        )

    
    def initial_state(self, user_input, run_id):
        return {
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

            "original_goal":user_input, "deliverables":[], "goal_review":{}, "evidence_bank":{}, "plan_versions":[],
            "subtask_plan":[], "active_task_id":"", "subtask_calls":0,
            "failed_requests":[], "replans":0, "stalled_steps":0, "expert_tokens":0,
            "todos": [], "report_draft": "", "delivery_issue": "", "index_unavailable": False, "deadline": time.time() + self.max_seconds,
            "completion_status": "running",
            "llm_calls": 0, "tool_calls": 0, "input_tokens": 0, "output_tokens": 0,
            "current_query": user_input
        }

    async def run(
        self,
        user_input: str, *, run_id=None, recovering=False
    ):

        config = {
            "configurable": {
                "thread_id": self.thread_id
            },
            "recursion_limit": 4 * self.max_llm + 12
        }

        task_id = (
            self.resource_tracker.start_task(
                query=user_input,

                metadata={
                    "execution_mode": self.execution_mode,
                    "tool_binding_mode":self.binding_mode.value,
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

            inputs = self.initial_state(user_input, run_id)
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

            status = result.get("completion_status", "completed")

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

