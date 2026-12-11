
import type {
  HealthResponse,
  SessionInfo,
  SessionResponse,
  SessionMessagesResponse,
  ChatResponse,
  UploadResponse,
} from '../types'

export async function request<T>(
  path: string,
  options?: RequestInit,
): Promise<T> {

  const response = await fetch(path, options)

  if (!response.ok) {
    const body = await response
      .json()
      .catch(() => null)

    const detail = body?.detail

    const message =
      typeof detail === 'string'
        ? detail
        : detail
          ? JSON.stringify(detail)
          : `HTTP ${response.status}`

    throw new Error(message)
  }

  return response.json() as Promise<T>
}

export const api = {

  health(): Promise<HealthResponse> {
    return request('/health')
  },

  listSessions(): Promise<SessionInfo[]> {
    return request('/api/sessions')
  },

  createSession(): Promise<SessionResponse> {
    return request('/api/sessions', {
      method: 'POST',
    })
  },

  getSession(
    sessionId: string,
  ): Promise<SessionInfo> {
    return request(
      `/api/sessions/${encodeURIComponent(sessionId)}`,
    )
  },

  renameSession(
    sessionId: string,
    title: string,
  ): Promise<SessionInfo> {
    return request(
      `/api/sessions/${encodeURIComponent(sessionId)}`,
      {
        method: 'PATCH',

        headers: {
          'Content-Type': 'application/json',
        },

        body: JSON.stringify({ title }),
      },
    )
  },

  deleteSession(
    sessionId: string,
  ): Promise<{
    status: string
    session_id: string
  }> {
    return request(
      `/api/sessions/${encodeURIComponent(sessionId)}`,
      {
        method: 'DELETE',
      },
    )
  },

  getMessages(
    sessionId: string,
  ): Promise<SessionMessagesResponse> {
    return request(
      `/api/sessions/${encodeURIComponent(sessionId)}/messages`,
    )
  },

  chat(
    sessionId: string,
    message: string,
  ): Promise<ChatResponse> {

    return request('/api/chat', {
      method: 'POST',

      headers: {
        'Content-Type': 'application/json',
      },

      body: JSON.stringify({
        session_id: sessionId,
        message,
      }),
    })
  },

  uploadVideo(
    file: File,
  ): Promise<UploadResponse> {

    const formData = new FormData()

    formData.append('file', file)

    return request('/api/videos/upload', {
      method: 'POST',
      body: formData,
    })
  },
}
