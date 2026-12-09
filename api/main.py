
import asyncio
import json
import logging

from contextlib import asynccontextmanager
from uuid import uuid4

from fastapi import (
    FastAPI,
    HTTPException,
    Request,
    UploadFile,
    File
)

from fastapi.responses import (
    StreamingResponse
)

from clients.mcp_client import (
    connect_mcp_tools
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
    UploadResponse
)


logger = logging.getLogger(__name__)


VIDEO_ROOT = (
    PROJECT_ROOT / "data" / "videos"
).resolve()

MAX_UPLOAD_BYTES = 200 * 1024 * 1024

UPLOAD_CHUNK_SIZE = 1024 * 1024


@asynccontextmanager
async def lifespan(app: FastAPI):
# MCP Server 在 FastAPI 启动时连接，整个应用运行期间保持连接，应用关闭时统一释放资源。不需要每次用户发送问题都重新启动 MCP Server。

    async with connect_mcp_tools() as tools:

        app.state.agent_service = (
            AgentService(tools)
        )

        print(
            "[API] MCP connected:",
            len(tools),
            "tools"
        )

        yield

        print("[API] Shutting down")


app = FastAPI(
    title="VideoAgent API",

    description=(
        "Multimodal Video Intelligence Agent "
        "powered by LangGraph, MCP and Qwen"
    ),

    version="1.2.0",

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


@app.get("/health")
async def health(request: Request):

    service = get_service(request)

    return {
        "status": "ok",

        "service": "VideoAgent",

        "registered_tools": len(
            service.tools
        ),

        "active_sessions": len(
            service.sessions
        )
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

        session_id = (
            service.create_session()
        )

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

    except Exception as exc:

        logger.exception(
            "Agent execution failed"
        )

        raise HTTPException(
            status_code=500,
            detail="Agent execution failed"
        ) from exc


@app.post("/api/chat/stream")
async def chat_stream(
    body: ChatRequest,
    request: Request
):

    service = get_service(request)

    if not service.has_session(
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
                        )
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
