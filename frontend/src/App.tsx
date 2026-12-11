
import { useCallback, useEffect, useState } from 'react'

import {
  Video,
  Database,
  Server,
  Wrench,
  Plus,
  RefreshCw,
  CircleCheck,
  CircleAlert,
  MessageSquare,
} from 'lucide-react'

import { ExecutionPanel } from './ExecutionPanel'
import { api } from './api/client'

import type {
  HealthResponse,
  SessionInfo,
  ChatMessage,
} from './types'

function App() {

  const [health, setHealth] =
    useState<HealthResponse | null>(null)

  const [sessions, setSessions] =
    useState<SessionInfo[]>([])

  const [activeSession, setActiveSession] =
    useState<string | null>(() => sessionStorage.getItem('videoagent.session'))

  const [messages, setMessages] =
    useState<ChatMessage[]>([])

  const [loading, setLoading] =
    useState(false)

  const [error, setError] =
    useState('')

  const [historyVersion, setHistoryVersion] = useState(0)
  const refreshHistory = useCallback(() => setHistoryVersion(v => v + 1), [])

  useEffect(() => {
    if (!activeSession) return
    sessionStorage.setItem('videoagent.session', activeSession)
    let live = true
    api.getMessages(activeSession).then(result => {
      if (live) setMessages(result.messages)
    }).catch(err => { if (live) setError(String(err)) })
    return () => { live = false }
  }, [activeSession, historyVersion])

  async function refresh() {

    setLoading(true)
    setError('')

    try {

      const [healthData, sessionData] =
        await Promise.all([
          api.health(),
          api.listSessions(),
        ])

      setHealth(healthData)
      setSessions(sessionData)

    } catch (err) {

      setHealth(null)

      setError(
        err instanceof Error
          ? err.message
          : 'Connection failed',
      )

    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    void refresh()
  }, [])

  async function createSession() {

    setLoading(true)
    setError('')

    try {

      const result = await api.createSession()

      const [sessionData, healthData] =
        await Promise.all([
          api.listSessions(),
          api.health(),
        ])

      setSessions(sessionData)
      setHealth(healthData)
      setActiveSession(result.session_id)
      setMessages([])

    } catch (err) {

      setError(
        err instanceof Error
          ? err.message
          : 'Failed to create session',
      )

    } finally {
      setLoading(false)
    }
  }

  function openSession(sessionId: string) {
    if (sessionId === activeSession) return
    setMessages([])
    setActiveSession(sessionId)
  }

  return (

    <div className="min-h-screen bg-slate-50">

      <header className="border-b bg-white px-8 py-5">

        <div className="mx-auto flex max-w-6xl items-center justify-between">

          <div className="flex items-center gap-3">

            <div className="rounded-xl bg-slate-900 p-3 text-white">
              <Video size={24} />
            </div>

            <div>
              <h1 className="text-xl font-semibold">
                VideoAgent
              </h1>

              <p className="text-sm text-slate-500">
                Multimodal Video Intelligence
              </p>
            </div>

          </div>

          <div className="flex items-center gap-2 text-sm">

            {health?.status === 'ok' ? (
              <>
                <CircleCheck
                  size={18}
                  className="text-emerald-600"
                />
                Backend Connected
              </>
            ) : (
              <>
                <CircleAlert
                  size={18}
                  className="text-slate-400"
                />
                {loading
                  ? 'Connecting...'
                  : 'Backend Unavailable'}
              </>
            )}

          </div>

        </div>

      </header>

      <main className="mx-auto max-w-6xl p-8">

        <div className="mb-6 flex items-center justify-between">

          <div>
            <h2 className="text-2xl font-semibold">
              System Dashboard
            </h2>

            <p className="mt-1 text-sm text-slate-500">
              Agent backend and persistent sessions
            </p>
          </div>

          <button
            disabled={loading}
            onClick={refresh}
            className="flex items-center gap-2 rounded-lg border bg-white px-4 py-2 text-sm hover:bg-slate-100"
          >
            <RefreshCw size={16} />
            Refresh
          </button>

        </div>

        {error && (
          <div className="mb-6 rounded-lg border border-red-200 bg-red-50 p-4 text-sm text-red-700">
            {error}
          </div>
        )}

        <div className="mb-8 grid gap-4 sm:grid-cols-2 lg:grid-cols-4">

          {[
            {
              icon: Server,
              label: 'Backend',
              value: health ? 'Online' : '—',
            },
            {
              icon: Wrench,
              label: 'Registered Tools',
              value: health?.registered_tools ?? '—',
            },
            {
              icon: Database,
              label: 'Storage',
              value:
                health?.storage.toUpperCase() ?? '—',
            },
            {
              icon: MessageSquare,
              label: 'Persistent Sessions',
              value: health?.active_sessions ?? '—',
            },
          ].map(item => (

            <div
              key={item.label}
              className="rounded-xl border bg-white p-5 shadow-sm"
            >

              <item.icon
                size={20}
                className="mb-4 text-slate-500"
              />

              <p className="text-sm text-slate-500">
                {item.label}
              </p>

              <p className="mt-1 text-2xl font-semibold">
                {item.value}
              </p>

            </div>

          ))}

        </div>

        <div className="grid gap-6 lg:grid-cols-3">

          <section className="rounded-xl border bg-white p-5">

            <div className="mb-5 flex items-center justify-between">

              <h3 className="font-semibold">
                Sessions
              </h3>

              <button
                disabled={loading}
                onClick={createSession}
                className="rounded-lg bg-slate-900 p-2 text-white hover:bg-slate-700"
                title="New Session"
              >
                <Plus size={18} />
              </button>

            </div>

            {sessions.length === 0 && (
              <p className="text-sm text-slate-400">
                No sessions found.
              </p>
            )}

            <div className="space-y-2">

              {sessions.map(session => (

                <button
                  key={session.session_id}
                  disabled={loading}
                  onClick={() =>
                    openSession(session.session_id)
                  }
                  className={`w-full rounded-lg border p-3 text-left transition ${
                    activeSession === session.session_id
                      ? 'border-slate-400 bg-slate-100'
                      : 'border-transparent hover:bg-slate-50'
                  }`}
                >

                  <p className="truncate text-sm font-medium">
                    {session.title}
                  </p>

                  <p className="mt-1 text-xs text-slate-400">
                    {new Date(
                      session.updated_at,
                    ).toLocaleString()}
                  </p>

                </button>

              ))}

            </div>

          </section>

          <section className="min-h-96 rounded-xl border bg-white p-6 lg:col-span-2">

            <h3 className="mb-5 font-semibold">
              Conversation History
            </h3>

            {messages.length === 0 && (

              <div className="flex min-h-64 flex-col items-center justify-center text-slate-400">

                <MessageSquare
                  size={36}
                  strokeWidth={1.5}
                />

                <p className="mt-3 text-sm">
                  {activeSession
                    ? 'No messages yet.'
                    : 'Select a session to view its messages.'}
                </p>

              </div>

            )}

            <div className="space-y-5">

              {messages.map((message, index) => (

                <div
                  key={message.message_id ?? index}
                  className={`flex ${
                    message.role === 'user'
                      ? 'justify-end'
                      : 'justify-start'
                  }`}
                >

                  <div className={`max-w-[85%] rounded-xl px-4 py-3 ${
                    message.role === 'user'
                      ? 'bg-slate-900 text-white'
                      : 'bg-slate-100 text-slate-800'
                  }`}>

                    <p className="mb-1 text-xs opacity-60">
                      {message.role === 'user'
                        ? 'You'
                        : 'VideoAgent'}
                    </p>

                    <p className="whitespace-pre-wrap break-words text-sm leading-relaxed">
                      {message.content}
                    </p>

                  </div>

                </div>

              ))}

            </div>

          </section>

        </div>

        {activeSession && <ExecutionPanel key={activeSession} session={activeSession} onDone={refreshHistory} />}
      </main>

    </div>
  )
}

export default App
