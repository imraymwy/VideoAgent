"""Single-process FIFO worker and durable replay log for the SQLite deployment."""
import asyncio
import fcntl
import json
import logging
import sqlite3
from uuid import uuid4

from clients.mcp_connection_manager import MCPInfrastructureError


class SubmissionConflict(ValueError):
    pass


class RunManager:
    def __init__(self, path, service):
        self.service = service
        self.lock = open(str(path) + ".lock", "a")
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self.lock.close()
            raise RuntimeError("The run database already has a worker")
        self.db = sqlite3.connect(path)
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS runs (
                run_id TEXT PRIMARY KEY, session_id TEXT NOT NULL,
                request_key TEXT NOT NULL, message TEXT NOT NULL, status TEXT NOT NULL,
                UNIQUE(session_id, request_key)
            );
            CREATE INDEX IF NOT EXISTS pending_runs ON runs(status)
                WHERE status IN ('queued', 'running');
            CREATE TABLE IF NOT EXISTS events (
                seq INTEGER PRIMARY KEY, run_id TEXT NOT NULL, name TEXT NOT NULL, data TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS run_events ON events(run_id, seq);
        """)
        self.session_changes = asyncio.Lock()
        self.wake = asyncio.Event()
        self.active = None
        self.task = None
        self.closing = False
        self.worker = asyncio.create_task(self.work())

    def get(self, run_id):
        row = self.db.execute("SELECT run_id, session_id, message, status FROM runs WHERE run_id=?", (run_id,)).fetchone()
        return dict(row) if row else None

    def list(self, session_id):
        return [dict(row) for row in self.db.execute(
            "SELECT run_id, session_id, message, status FROM runs WHERE session_id=? ORDER BY rowid DESC", (session_id,)
        )]

    def delete_history(self, session_id):
        with self.db:
            self.db.execute("DELETE FROM events WHERE run_id IN (SELECT run_id FROM runs WHERE session_id=?)", (session_id,))
            self.db.execute("DELETE FROM runs WHERE session_id=?", (session_id,))

    def append(self, run_id, name, data):
        self.db.execute("INSERT INTO events(run_id,name,data) VALUES(?,?,?)",
                        (run_id, name, json.dumps(data, ensure_ascii=False)))

    def submit(self, session_id, message, key):
        old = self.db.execute("SELECT run_id,message FROM runs WHERE session_id=? AND request_key=?",
                              (session_id, key)).fetchone()
        if old:
            if old["message"] != message:
                raise SubmissionConflict("Idempotency key already used for another message")
            return self.get(old["run_id"])
        run_id = uuid4().hex
        with self.db:
            self.db.execute("INSERT INTO runs VALUES(?,?,?,?, 'queued')", (run_id, session_id, key, message))
            self.append(run_id, "accepted", {"run_id": run_id, "session_id": session_id})
        self.wake.set()
        return self.get(run_id)

    def finish(self, run_id, status, event=None, payload=None):
        with self.db:
            if event:
                self.append(run_id, event, payload)
            self.append(run_id, "done", {"status": status})
            self.db.execute("UPDATE runs SET status=? WHERE run_id=?", (status, run_id))

    def cancel(self, run_id):
        status = self.get(run_id)["status"]
        if status == "queued" or (status == "running" and self.active != run_id):
            self.finish(run_id, "cancelled")
        elif status == "running":
            with self.db:
                self.db.execute("UPDATE runs SET status='cancelling' WHERE run_id=?", (run_id,))
                self.append(run_id, "cancelling", {"status": "cancelling"})
            self.task.cancel()
        return self.get(run_id)

    def events(self, run_id, after):
        return self.db.execute("SELECT seq,name,data FROM events WHERE run_id=? AND seq>? ORDER BY seq LIMIT 128",
                               (run_id, after)).fetchall()

    async def work(self):
        for row in self.db.execute("SELECT run_id FROM runs WHERE status='cancelling'").fetchall():
            self.finish(row[0], "cancelled")
        while not self.closing:
            row = self.db.execute("SELECT * FROM runs WHERE status IN ('queued','running') ORDER BY rowid LIMIT 1").fetchone()
            if row is None:
                self.wake.clear()
                await self.wake.wait()
                continue
            run_id = self.active = row["run_id"]
            with self.db:
                self.db.execute("UPDATE runs SET status='running' WHERE run_id=?", (run_id,))
            def sink(event):
                with self.db:
                    for name, data in project_event(event, row["session_id"]):
                        self.append(run_id, name, data)
            self.task = asyncio.create_task(self.service.chat(
                row["session_id"], row["message"], event_sink=sink, run_id=run_id,
                recovering=row["status"] == "running"))
            try:
                answer = await self.task
                self.finish(run_id, "completed", "answer", answer)
            except asyncio.CancelledError:
                if not self.closing or self.get(run_id)["status"] == "cancelling":
                    self.finish(run_id, "cancelled")
            except Exception as exc:
                logging.exception("Run %s failed", run_id)
                error = {"message": "Agent execution failed"}
                if isinstance(exc, MCPInfrastructureError):
                    error = {"message": str(exc), "error_type": "mcp_infrastructure_failure"}
                self.finish(run_id, "failed", "error", error)
            finally:
                self.active = self.task = None

    async def close(self):
        self.closing = True
        self.wake.set()
        if self.task:
            self.task.cancel()
        try:
            await self.worker
        finally:
            self.db.close()
            self.lock.close()


def project_event(event, session_id):
    kind = event.get("event_type")
    if kind == "task_start":
        yield "start", {"session_id": session_id}
    elif kind == "controller":
        yield kind, {k: event.get(k) for k in ("status", "latency_seconds", "usage", "active_tool_count")}
        for call in event.get("generated_tool_calls", []):
            yield "tool_requested", {k: call.get(k) for k in ("tool_name", "tool_call_id")}
    elif kind == "tool":
        keys = ("tool_name", "tool_call_id", "kind", "status", "executed", "latency_seconds",
                "error_type", "mcp_recovery", "execution_state")
        yield "tool_result", {**{k: event.get(k) for k in keys}, "newly_loaded": event.get("newly_loaded", [])}
    elif kind == "expert":
        yield kind, {k: event.get(k) for k in ("model", "tool_name", "usage", "latency_seconds")}
