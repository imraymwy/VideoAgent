import asyncio
import json
import logging
import sqlite3
import time

from contextlib import asynccontextmanager
from uuid import uuid4

from fastapi import (
    FastAPI,
    HTTPException,
    Request,
    UploadFile,
    File
)

from langgraph.checkpoint.sqlite.aio import (
    AsyncSqliteSaver
)

from storage.session_store import (
    SessionStore
)

from fastapi.responses import (
    StreamingResponse
)

from clients.mcp_connection_manager import (
    MCPConnectionManager, MCPInfrastructureError
)

from tools.path_utils import PROJECT_ROOT

from api.agent_service import (
    AgentService,
    SessionNotFoundError,
    SessionLimitError
)

from api.run_manager import RunManager, SubmissionConflict

from api.schemas import (
    ChatRequest,
    ChatResponse,
    SessionResponse,
    UploadResponse,
    SessionInfo,
    RenameSessionRequest,
    MessageInfo,
    SessionMessagesResponse
)


logger = logging.getLogger(__name__)


VIDEO_ROOT = (
    PROJECT_ROOT / "data" / "videos"
).resolve()

DATABASE_ROOT = (
    PROJECT_ROOT / "data" / "database"
).resolve()

SESSION_DB = (
    DATABASE_ROOT / "sessions.db"
)

CHECKPOINT_DB = (
    DATABASE_ROOT / "checkpoints.db"
)

MAX_UPLOAD_BYTES = 200 * 1024 * 1024

UPLOAD_CHUNK_SIZE = 1024 * 1024


@asynccontextmanager
async def lifespan(app: FastAPI):

    DATABASE_ROOT.mkdir(
        parents=True,
        exist_ok=True
    )

    session_store = SessionStore(
        SESSION_DB
    )

    try:

        await session_store.initialize()

        print(
            "[API] Session database initialized"
        )

        async with AsyncSqliteSaver.from_conn_string(
            str(CHECKPOINT_DB)
        ) as checkpointer:

            await checkpointer.setup()

            print(
                "[API] Checkpoint database initialized"
            )

            manager = MCPConnectionManager()
            tools = await manager.start()
            try:
                app.state.agent_service = AgentService(
                    tools=tools,
                    session_store=session_store,
                    checkpointer=checkpointer,
                    mcp_manager=manager,
                )
                print("[API] MCP connected:", len(tools), "tools")
                print("[API] Persistent sessions:", await session_store.count())
                runs = RunManager(DATABASE_ROOT / "runs.db", app.state.agent_service)
                app.state.runs = runs
                try:
                    yield
                finally:
                    await runs.close()
            finally:
                await manager.close()

    finally:

        await session_store.close()

        print(
            "[API] Storage connections closed"
        )


app = FastAPI(
    title="VideoAgent API",

    description=(
        "Multimodal Video Intelligence Agent "
        "powered by LangGraph, MCP and Qwen"
    ),

    version="2.0",

    lifespan=lifespan
)


def get_service(
    request: Request
) -> AgentService:

    return request.app.state.agent_service


@app.get("/health/live")
async def live():
    return {"status": "ok"}


@app.get("/health/ready")
async def ready(request: Request):
    service = get_service(request)
    try:
        async with asyncio.timeout(5):
            if service.session_store.conn is None:
                raise RuntimeError("Session store closed")
            await service.session_store.count()
            mcp = await service.mcp_manager.health()
    except (TimeoutError, sqlite3.Error, ValueError, RuntimeError) as exc:
        raise HTTPException(503, "Dependency probe failed") from exc

    verified = mcp["last_verified"]
    recent_busy = (mcp["status"] == "busy" and verified is not None
                   and 0 <= time.time() - verified <= 180)
    if not mcp["connected"] or not (mcp["status"] == "healthy" or recent_busy):
        raise HTTPException(503, "MCP unavailable or verification expired")
    return {"status": "ready", "mcp_status": mcp["status"], "last_verified": verified}


@app.get("/health")
async def health(request: Request):

    service = get_service(request)

    mcp = await service.mcp_manager.health()

    return {
        "status": "ok" if mcp["status"] in {"healthy", "busy"} else "degraded",
        "mcp": mcp,

        "service": "VideoAgent",

        "registered_tools": len(
            service.tools
        ),

        "active_sessions": await(
            service.session_store.count()
        ),

        "cached_agents": len(
            service.sessions
        ),
        "storage": "sqlite"
    }


@app.post(
    "/api/sessions",
    response_model=SessionResponse,
    status_code=201
)
async def create_session(
    request: Request
):

    service = get_service(request)

    try:

        session_id = await service.create_session()

    except SessionLimitError as exc:

        raise HTTPException(
            status_code=429,
            detail=str(exc)
        ) from exc

    return {
        "session_id": session_id
    }


@app.delete(
    "/api/sessions/{session_id}"
)
async def delete_session(
    session_id: str,
    request: Request
):

    service = get_service(request)

    runs = request.app.state.runs
    async with runs.session_changes:
        if any(run["status"] in {"running", "queued", "cancelling"} for run in runs.list(session_id)):
            raise HTTPException(409, "Stop active runs before deleting this session")
        try:
            await service.delete_session(session_id)
        except SessionNotFoundError as exc:
            raise HTTPException(404, str(exc)) from exc
        runs.delete_history(session_id)

    return {
        "status": "deleted",

        "session_id": session_id
    }


@app.post(
    "/api/videos/upload",
    response_model=UploadResponse,
    status_code=201
)
async def upload_video(
    file: UploadFile = File(...)
):

    original_filename = (
        file.filename or "video.mp4"
    )

    output_path = None

    temp_path = None

    try:

        if not original_filename.lower().endswith(
            ".mp4"
        ):

            raise HTTPException(
                status_code=400,
                detail="Only MP4 files are supported"
            )

        VIDEO_ROOT.mkdir(
            parents=True,
            exist_ok=True
        )

        # 使用服务端生成的文件名，
        # 不直接使用客户端文件名作为路径。
        filename = (
            f"{uuid4().hex}.mp4"
        )

        output_path = (
            VIDEO_ROOT / filename
        )

        temp_path = (
            VIDEO_ROOT / f".{filename}.part"
        )

        size_bytes = 0

        with temp_path.open("wb") as target:

            while True:

                chunk = await file.read(
                    UPLOAD_CHUNK_SIZE
                )

                if not chunk:
                    break

                size_bytes += len(chunk)

                if size_bytes > MAX_UPLOAD_BYTES:

                    raise HTTPException(
                        status_code=413,
                        detail="Video exceeds 200 MiB"
                    )

                await asyncio.to_thread(
                    target.write,
                    chunk
                )

        if size_bytes == 0:

            raise HTTPException(
                status_code=400,
                detail="Empty video file"
            )

        temp_path.replace(
            output_path
        )

        return {
            "filename": filename,

            "original_filename": (
                original_filename
            ),

            "video_path": (
                output_path.relative_to(
                    PROJECT_ROOT.resolve()
                ).as_posix()
            ),

            "size_bytes": size_bytes
        }

    finally:

        if temp_path is not None:

            temp_path.unlink(
                missing_ok=True
            )

        await file.close()


@app.post(
    "/api/chat",
    response_model=ChatResponse
)
async def chat(
    body: ChatRequest,
    request: Request
):

    run = await create_run(body, request)
    async for row in read_events(request.app.state.runs, run["run_id"], 0):
        if row and row["name"] == "answer":
            return json.loads(row["data"])
        if row and row["name"] == "error":
            error = json.loads(row["data"])
            raise HTTPException(503 if error.get("error_type") else 500, error["message"])
    raise HTTPException(409, "Run cancelled")


@app.get(
    "/api/sessions",
    response_model=list[SessionInfo]
)
async def list_sessions(
    request: Request
):

    service = get_service(request)

    return await service.list_sessions()


@app.get(
    "/api/sessions/{session_id}",
    response_model=SessionInfo
)
async def get_session(
    session_id: str,
    request: Request
):

    service = get_service(request)

    try:

        return await service.get_session(
            session_id
        )

    except SessionNotFoundError as exc:

        raise HTTPException(
            status_code=404,
            detail=str(exc)
        ) from exc


@app.patch(
    "/api/sessions/{session_id}",
    response_model=SessionInfo
)
async def rename_session(
    session_id: str,
    body: RenameSessionRequest,
    request: Request
):

    service = get_service(request)

    title = body.title.strip()

    if not title:

        raise HTTPException(
            status_code=400,
            detail="Title cannot be empty"
        )

    try:

        return await service.rename_session(
            session_id,
            title
        )

    except SessionNotFoundError as exc:

        raise HTTPException(
            status_code=404,
            detail=str(exc)
        ) from exc


@app.get(
    "/api/sessions/{session_id}/messages",
    response_model=SessionMessagesResponse
)
async def get_session_messages(
    session_id: str,
    request: Request
):

    service = get_service(request)

    try:

        messages = await service.get_messages(
            session_id
        )

        return {
            "session_id": session_id,
            "messages": messages
        }

    except SessionNotFoundError as exc:

        raise HTTPException(
            status_code=404,
            detail=str(exc)
        ) from exc


@app.post("/api/runs", status_code=202)
async def create_run(body: ChatRequest, request: Request):
    async with request.app.state.runs.session_changes:
        if not await get_service(request).has_session(body.session_id):
            raise HTTPException(404, "Session does not exist")
        try:
            return request.app.state.runs.submit(body.session_id, body.message,
                                                 request.headers.get("Idempotency-Key") or uuid4().hex)
        except SubmissionConflict as exc:
            raise HTTPException(409, str(exc)) from exc


@app.get("/api/sessions/{session_id}/runs")
async def list_runs(session_id: str, request: Request):
    if not await get_service(request).has_session(session_id):
        raise HTTPException(404, "Session does not exist")
    return request.app.state.runs.list(session_id)


@app.get("/api/runs/{run_id}")
async def get_run(run_id: str, request: Request):
    run = request.app.state.runs.get(run_id)
    if run is None:
        raise HTTPException(404, "Run does not exist")
    return run


@app.post("/api/runs/{run_id}/cancel")
async def cancel_run(run_id: str, request: Request):
    await get_run(run_id, request)
    return request.app.state.runs.cancel(run_id)


async def read_events(runs, run_id, after):
    heartbeat = time.monotonic()
    while True:
        rows = runs.events(run_id, after)
        for row in rows:
            after = row["seq"]
            yield row
            if row["name"] == "done":
                return
        if rows:
            heartbeat = time.monotonic()
            continue
        run = runs.get(run_id)
        if run is None or run["status"] in {"completed", "cancelled", "failed"}:
            return
        if time.monotonic() - heartbeat >= 10:
            yield None
            heartbeat = time.monotonic()
        await asyncio.sleep(0.2)


@app.get("/api/runs/{run_id}/events")
async def run_events(run_id: str, request: Request, after: int = 0):
    await get_run(run_id, request)
    try:
        cursor = int(request.headers.get("Last-Event-ID", after))
        if not 0 <= cursor <= 2**63 - 1:
            raise ValueError
    except ValueError:
        raise HTTPException(400, "Invalid event cursor")

    async def stream():
        async for row in read_events(request.app.state.runs, run_id, cursor):
            if row is None:
                yield ": heartbeat\n\n"
            else:
                yield f"event: {row['name']}\ndata: {row['data']}\nid: {row['seq']}\n\n"

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/api/chat/stream")
async def chat_stream(body: ChatRequest, request: Request):
    run = await create_run(body, request)
    return await run_events(run["run_id"], request)
