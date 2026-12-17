import json
import time

from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4


def utc_now():
    return datetime.now(timezone.utc).isoformat()


class ResourceTracker:

    def __init__(self, output_root):

        self.output_root = Path(output_root)

        self.session_id = None

        self.session_tasks = []

        self.current_task = None

        self.task_start = None

        self.event_sink = None

    @staticmethod
    def write_json(path, data):

        path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        temp_path = path.with_name(
            f".{path.name}.{uuid4().hex}.tmp"
        )

        try:
            with temp_path.open(
                "w",
                encoding="utf-8"
            ) as f:

                json.dump(
                    data,
                    f,
                    ensure_ascii=False,
                    indent=2
                )

            temp_path.replace(path)

        finally:
            temp_path.unlink(missing_ok=True)

    def start_session(self, session_id):

        if self.current_task is not None:
            raise RuntimeError(
                "Cannot reset an active task"
            )

        self.session_id = session_id

        self.session_tasks = []

        self.session_dir = (
            self.output_root / session_id
        )

        self.session_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        self.next_task_number = 1

        # 从原始Task Trace恢复统计。
        for path in sorted(
            self.session_dir.glob("task_*.json")
        ):

            try:

                number = int(
                    path.stem.split("_")[-1]
                )

            except ValueError:

                continue

            # 即使历史文件损坏，也不能覆盖原文件。
            self.next_task_number = max(
                self.next_task_number,
                number + 1
            )

            try:

                data = json.loads(
                    path.read_text(
                        encoding="utf-8"
                    )
                )

                self.session_tasks.append({
                    "task_id": data["task_id"],
                    "status": data["status"],
                    "latency_seconds": (
                        data["latency_seconds"]
                    ),
                    "summary": data["summary"]
                })

            except Exception as exc:

                print(
                    "[Trace Recovery Warning]",
                    path,
                    str(exc)
                )

    def start_task(self, query, metadata=None):

        if self.current_task is not None:
            raise RuntimeError(
                "Another task is already active"
            )

        task_number = self.next_task_number
        self.next_task_number += 1

        task_id = f"task_{task_number:04d}"

        self.task_start = time.perf_counter()

        self.current_task = {
            "schema_version": "1.0",
            "session_id": self.session_id,
            "task_id": task_id,
            "query": query,
            "started_at": utc_now(),
            "metadata": metadata or {},
            "events": []
        }

        return task_id

    def record(self, event_type, **data):

        if self.current_task is None:
            return

        events = self.current_task["events"]

        event = {
            "event_id": len(events) + 1,
            "event_type": event_type,
            "timestamp": utc_now(),
            "task_elapsed_seconds": round(
                time.perf_counter()
                - self.task_start,
                6
            ),
            **data
        }

        events.append(deepcopy(event))
        if self.event_sink is not None:

            try:

                self.event_sink(
                    deepcopy(event)
                )

            except Exception as exc:

                print(
                    "[Event Sink Error]",
                    str(exc)
                )

    @staticmethod
    def normalize_usage(usage):

        usage = usage or {}

        input_tokens = usage.get(
            "input_tokens",
            usage.get("prompt_tokens")
        )

        output_tokens = usage.get(
            "output_tokens",
            usage.get("completion_tokens")
        )

        total_tokens = usage.get(
            "total_tokens"
        )

        if (
            total_tokens is None
            and input_tokens is not None
            and output_tokens is not None
        ):
            total_tokens = (
                input_tokens + output_tokens
            )

        details = (
            usage.get("input_token_details")
            or usage.get("prompt_tokens_details")
            or {}
        )

        cached_tokens = details.get(
            "cache_read",
            details.get("cached_tokens")
        )

        image_tokens = details.get(
            "image_tokens"
        )

        text_tokens = details.get(
            "text_tokens"
        )

        return {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": total_tokens,
            "cached_tokens": cached_tokens,
            "image_tokens": image_tokens,
            "video_tokens": details.get("video_tokens"),
            "text_tokens": text_tokens
        }

    @staticmethod
    def aggregate_model_events(events):

        token_fields = [
            "input_tokens",
            "output_tokens",
            "total_tokens",
            "cached_tokens",
            "image_tokens",
            "video_tokens",
            "text_tokens"
        ]

        summary = {
            "calls": len(events),
            "latency_seconds": 0.0,
            "timed_calls": 0,
            "usage_reported_calls": 0,
            "token_coverage": {}
        }

        for field in token_fields:

            values = [
                event["usage"][field]

                for event in events

                if event.get(
                    "usage", {}
                ).get(field) is not None
            ]

            summary[field] = (
                sum(values)
                if values
                else None
            )

            summary["token_coverage"][field] = (
                len(values)
            )

        for event in events:

            latency = event.get(
                "latency_seconds"
            )

            if latency is not None:

                summary[
                    "latency_seconds"
                ] += latency

                summary["timed_calls"] += 1

            if event.get(
                "usage", {}
            ).get("total_tokens") is not None:

                summary[
                    "usage_reported_calls"
                ] += 1

        summary["latency_seconds"] = round(
            summary["latency_seconds"],
            6
        )

        return summary

    @classmethod
    def summarize(cls, events):

        controller_events = [
            event for event in events
            if event["event_type"]
            == "controller"
        ]

        expert_events = [
            event for event in events
            if event["event_type"]
            == "expert"
        ]

        tool_events = [
            event for event in events
            if event["event_type"]
            == "tool"
        ]

        batch_events = [
            event for event in events
            if event["event_type"]
            == "tool_batch"
        ]

        controller = (
            cls.aggregate_model_events(
                controller_events
            )
        )

        experts = (
            cls.aggregate_model_events(
                expert_events
            )
        )

        tool_summary = {}

        for event in tool_events:

            name = event["tool_name"]

            item = tool_summary.setdefault(
                name,
                {
                    "attempts": 0,
                    "executions": 0,
                    "success": 0,
                    "partial": 0,
                    "failed": 0,
                    "rejected": 0,
                    "other": 0,
                    "timed_calls": 0,
                    "latency_seconds": 0.0
                }
            )

            item["attempts"] += 1

            if event.get("executed"):
                item["executions"] += 1

            status = event.get("status")

            if status in {
                "success",
                "partial",
                "failed",
                "rejected"
            }:
                item[status] += 1

            else:
                item["other"] += 1

            latency = event.get(
                "latency_seconds"
            )

            if latency is not None:

                item[
                    "latency_seconds"
                ] += latency

                item["timed_calls"] += 1

        discovery = {
            "search_calls": 0,
            "exact_load_calls": 0,
            "automatic_recoveries": 0,
            "newly_loaded_tools": 0,
            "latency_seconds": 0.0
        }

        for event in tool_events:

            kind = event.get("kind")

            if kind == "search":

                discovery["search_calls"] += 1

            elif kind == "exact_load":

                discovery[
                    "exact_load_calls"
                ] += 1

            elif kind == "auto_recovery":

                discovery[
                    "automatic_recoveries"
                ] += 1

            else:
                continue

            discovery[
                "newly_loaded_tools"
            ] += len(
                event.get("newly_loaded", [])
            )

            discovery["latency_seconds"] += (
                event.get("latency_seconds") or 0
            )

        context = {
            "schema_chars_total": sum(
                event.get("schema_chars", 0)
                for event in controller_events
            ),
            "schema_bytes_total": sum(
                event.get("schema_bytes", 0)
                for event in controller_events
            ),
            "active_tools_peak": max(
                [
                    event.get(
                        "active_tool_count", 0
                    )
                    for event in controller_events
                ],
                default=0
            ),
            "injected_messages_total": sum(
                event.get(
                    "injected_message_count", 0
                )
                for event in controller_events
            )
        }

        # 不将缺失的 usage 当作零消耗。
        all_model_events = (
            controller_events + expert_events
        )

        known_tokens = [
            event["usage"]["total_tokens"]

            for event in all_model_events

            if event.get(
                "usage", {}
            ).get("total_tokens") is not None
        ]

        return {
            "controller": controller,
            "experts": experts,

            "model_tokens_reported": (
                sum(known_tokens)
            ),

            "model_usage_complete": (
                len(known_tokens)
                == len(all_model_events)
            ),

            "tool_attempts": len(tool_events),

            "business_tool_executions": sum(
                int(event.get("executed") is True)

                for event in tool_events

                if event.get("kind")
                == "business"
            ),

            "tool_batch_calls": len(
                batch_events
            ),

            "tool_batch_wall_seconds": round(
                sum(
                    event.get(
                        "latency_seconds", 0
                    )
                    for event in batch_events
                ),
                6
            ),

            "tool_statistics": tool_summary,

            "discovery": discovery,

            "context": context
        }

    def finish_task(
        self,
        status,
        answer=None,
        error=None
    ):

        if self.current_task is None:
            return None

        task = self.current_task

        task["finished_at"] = utc_now()

        task["status"] = status

        task["latency_seconds"] = round(
            time.perf_counter()
            - self.task_start,
            6
        )

        task["answer"] = answer

        task["error"] = error

        task["summary"] = self.summarize(
            task["events"]
        )

        task_path = (
            self.session_dir
            / f"{task['task_id']}.json"
        )

        try:

            self.write_json(
                task_path,
                task
            )

            self.session_tasks.append({
                "task_id": task["task_id"],
                "status": status,
                "latency_seconds": task[
                    "latency_seconds"
                ],
                "summary": task["summary"]
            })

            self.write_session_summary()

            return task_path

        finally:

            self.current_task = None

            self.task_start = None

    def write_session_summary(self):

        data = {
            "session_id": self.session_id,

            "task_count": len(
                self.session_tasks
            ),

            "completed_tasks": sum(
                task["status"] == "completed"
                for task in self.session_tasks
            ),

            "failed_tasks": sum(
                task["status"] == "failed"
                for task in self.session_tasks
            ),

            "total_latency_seconds": round(
                sum(
                    task["latency_seconds"]
                    for task in self.session_tasks
                ),
                6
            ),

            "controller_calls": sum(
                task["summary"][
                    "controller"
                ]["calls"]
                for task in self.session_tasks
            ),

            "model_tokens_reported": sum(
                task["summary"][
                    "model_tokens_reported"
                ]
                for task in self.session_tasks
            ),

            "tasks": self.session_tasks
        }

        self.write_json(
            self.session_dir
            / "session_summary.json",
            data
        )

