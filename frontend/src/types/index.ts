
export interface HealthResponse {
  status: string
  service: string
  registered_tools: number
  active_sessions: number
  cached_agents: number
  storage: string
}

export interface SessionInfo {
  session_id: string
  title: string
  created_at: string
  updated_at: string
}

export interface SessionResponse {
  session_id: string
}

export interface ChatMessage {
  message_id: string | null
  role: 'user' | 'assistant'
  content: string
}

export interface SessionMessagesResponse {
  session_id: string
  messages: ChatMessage[]
}

export interface ChatResponse {
  session_id: string
  answer: string
  latency_seconds: number
}

export interface UploadResponse {
  filename: string
  original_filename: string
  video_path: string
  size_bytes: number
}
