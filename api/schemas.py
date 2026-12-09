
from pydantic import BaseModel, Field


class ChatRequest(BaseModel):

    session_id: str = Field(
        ...,
        min_length=1,
        max_length=64
    )

    message: str = Field(
        ...,
        min_length=1,
        max_length=10000
    )


class ChatResponse(BaseModel):

    session_id: str

    answer: str

    latency_seconds: float


class SessionResponse(BaseModel):

    session_id: str


class UploadResponse(BaseModel):

    filename: str

    original_filename: str

    video_path: str

    size_bytes: int

class SessionInfo(BaseModel):

    session_id: str

    title: str

    created_at: str

    updated_at: str


class RenameSessionRequest(BaseModel):

    title: str = Field(
        ...,
        min_length=1,
        max_length=100
    )


class MessageInfo(BaseModel):

    message_id: str | None = None

    role: str

    content: str


class SessionMessagesResponse(BaseModel):

    session_id: str

    messages: list[MessageInfo]
