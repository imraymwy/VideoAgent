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
                yield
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


def encode_sse(event, data):

    payload = json.dumps(
        data,
        ensure_ascii=False
    )

    return (
        f"event: {event}\n"
        f"data: {payload}\n\n"
    )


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

    try:

        await service.delete_session(
            session_id
        )

    except SessionNotFoundError as exc:

        raise HTTPException(
            status_code=404,
            detail=str(exc)
        ) from exc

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

    service = get_service(request)

    try:

        return await service.chat(
            session_id=body.session_id,

            message=body.message
        )

    except SessionNotFoundError as exc:

        raise HTTPException(
            status_code=404,
            detail=str(exc)
        ) from exc

    except MCPInfrastructureError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    except Exception as exc:

        logger.exception(
            "Agent execution failed"
        )

        raise HTTPException(
            status_code=500,
            detail="Agent execution failed"
        ) from exc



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


@app.post("/api/chat/stream")
async def chat_stream(
    body: ChatRequest,
    request: Request
):

    service = get_service(request)

    if not await service.has_session(
        body.session_id
    ):

        raise HTTPException(
            status_code=404,
            detail="Session does not exist"
        )

    async def event_generator():

        queue = asyncio.Queue()

        def event_sink(event):

            event_type = event.get(
                "event_type"
            )

            if event_type == "task_start":

                queue.put_nowait((
                    "start",
                    {
                        "session_id": (
                            body.session_id
                        )
                    }
                ))

            elif event_type == "controller":

                queue.put_nowait((
                    "controller",
                    {
                        "status": event.get(
                            "status"
                        ),

                        "latency_seconds": event.get(
                            "latency_seconds"
                        ),

                        "usage": event.get(
                            "usage"
                        ),

                        "active_tool_count": event.get(
                            "active_tool_count"
                        )
                    }
                ))

                # Controller 已生成工具调用，
                # 但不代表工具已经开始执行。
                for call in event.get(
                    "generated_tool_calls", []
                ):

                    queue.put_nowait((
                        "tool_requested",
                        {
                            "tool_name": call.get(
                                "tool_name"
                            ),

                            "tool_call_id": call.get(
                                "tool_call_id"
                            )
                        }
                    ))

            elif event_type == "tool":

                queue.put_nowait((
                    "tool_result",
                    {
                        "tool_name": event.get(
                            "tool_name"
                        ),

                        "tool_call_id": event.get(
                            "tool_call_id"
                        ),

                        "kind": event.get(
                            "kind"
                        ),

                        "status": event.get(
                            "status"
                        ),

                        "executed": event.get(
                            "executed"
                        ),

                        "latency_seconds": event.get(
                            "latency_seconds"
                        ),

                        "newly_loaded": event.get(
                            "newly_loaded", []
                        ),

                        "error_type": event.get(
                            "error_type"
                        ),
                        "mcp_recovery": event.get("mcp_recovery"),
                        "execution_state": event.get("execution_state")
                    }
                ))

            elif event_type == "expert":

                queue.put_nowait((
                    "expert",
                    {
                        "model": event.get(
                            "model"
                        ),

                        "tool_name": event.get(
                            "tool_name"
                        ),

                        "usage": event.get(
                            "usage"
                        ),

                        "latency_seconds": event.get(
                            "latency_seconds"
                        )
                    }
                ))

        async def run_agent():

            try:

                result = await service.chat(
                    session_id=body.session_id,

                    message=body.message,

                    event_sink=event_sink
                )

                queue.put_nowait((
                    "answer",
                    result
                ))

                queue.put_nowait((
                    "done",
                    {"status": "completed"}
                ))

            except MCPInfrastructureError as exc:
                queue.put_nowait(("error", {"message": str(exc), "error_type": "mcp_infrastructure_failure"}))
                queue.put_nowait(("done", {"status": "failed"}))

            except Exception:

                logger.exception(
                    "Streaming agent failed"
                )

                queue.put_nowait((
                    "error",
                    {
                        "message": (
                            "Agent execution failed"
                        )
                    }
                ))

                queue.put_nowait((
                    "done",
                    {"status": "failed"}
                ))

            finally:

                queue.put_nowait(None)

        worker = asyncio.create_task(
            run_agent()
        )

        try:

            yield encode_sse(
                "accepted",
                {
                    "session_id": (
                        body.session_id
                    )
                }
            )

            while True:

                if await request.is_disconnected():
                    break

                try:

                    item = await asyncio.wait_for(
                        queue.get(),
                        timeout=10.0
                    )

                except asyncio.TimeoutError:

                    # SSE comment heartbeat。
                    yield ": heartbeat\n\n"

                    continue

                if item is None:
                    break

                event, data = item

                yield encode_sse(
                    event,
                    data
                )

        finally:

            if not worker.done():

                worker.cancel()

            await asyncio.gather(
                worker,
                return_exceptions=True
            )

    return StreamingResponse(
        event_generator(),

        media_type="text/event-stream",

        headers={
            "Cache-Control": "no-cache",

            "X-Accel-Buffering": "no"
        }
    )

