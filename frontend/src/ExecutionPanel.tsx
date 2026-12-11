import { useEffect, useRef, useState } from 'react'
import { request } from './api/client'

type Run = { run_id: string, message: string, status: string }
type EventData = { tool_name?: string, answer?: string, message?: string, status?: string }
type Entry = { id: string, name: string, data: EventData }

const eventLabels: Record<string, string> = {
  accepted: 'Queued', start: 'Agent started', controller: 'Controller',
  tool_requested: 'Tool requested', tool_result: 'Tool result', expert: 'Expert',
  cancelling: 'Stopping', error: 'Error', answer: 'Answer', done: 'Finished',
}

type Submission = { message: string, key: string }

export function ExecutionPanel({ session, onDone }: { session: string, onDone: () => void }) {
  const selectionKey = `videoagent.run.${session}`
  const submissionKey = `videoagent.pending.${session}`
  const [restored] = useState<Submission | null>(() =>
    JSON.parse(sessionStorage.getItem(submissionKey) ?? 'null'))

  const [runs, setRuns] = useState<Run[]>([])
  const [selected, select] = useState('')
  const [events, setEvents] = useState<Entry[]>([])
  const [message, setMessage] = useState(restored?.message ?? '')
  const [error, setError] = useState('')
  const [sending, setSending] = useState(false)
  const pending = useRef<Submission | null>(restored)
  const selectedRef = useRef('')
  function choose(id: string) {
    sessionStorage.setItem(selectionKey, id)
    selectedRef.current = id
    select(id)
  }

  useEffect(() => {
    let live = true
    request<Run[]>(`/api/sessions/${session}/runs`).then(rows => {
      if (!live) return
      setRuns(current => [...current, ...rows.filter(r => !current.some(c => c.run_id === r.run_id))])
      if (!selectedRef.current && rows.length) {
        const previous = sessionStorage.getItem(selectionKey)
        choose(rows.find(r => r.run_id === previous)?.run_id ?? rows[0].run_id)
      }
    }).catch(e => { if (live) setError(String(e)) })
    return () => { live = false }
  }, [session, selectionKey])

  useEffect(() => {
    setEvents([])
    if (!selected) return
    const stream = new EventSource(`/api/runs/${selected}/events`)
    for (const name of Object.keys(eventLabels)) {
      stream.addEventListener(name, event => {
        if (!(event instanceof MessageEvent)) return
        const data = JSON.parse(event.data) as EventData
        setEvents(old => [...old, { id: event.lastEventId, name, data }])
        const status = (name === 'done' || name === 'cancelling') ? data.status : name === 'start' ? 'running' : null
        if (status) setRuns(old => old.map(r => r.run_id === selected ? { ...r, status } : r))
        if (name === 'done') {
          stream.close()
          onDone()
        }
      })
    }
    return () => stream.close()
  }, [selected, onDone])

  async function submit() {
    if (!message.trim() || sending) return
    setSending(true)
    setError('')
    try {
      if (pending.current?.message !== message) pending.current = { message, key: crypto.randomUUID() }
      sessionStorage.setItem(submissionKey, JSON.stringify(pending.current))
      const run = await request<Run>('/api/runs', {
        method: 'POST', headers: { 'Content-Type': 'application/json', 'Idempotency-Key': pending.current.key },
        body: JSON.stringify({ session_id: session, message }),
      })
      setRuns(old => [run, ...old.filter(r => r.run_id !== run.run_id)])
      choose(run.run_id)
      setMessage('')
      pending.current = null
      sessionStorage.removeItem(submissionKey)
    } catch (e) { setError(String(e)) }
    finally { setSending(false) }
  }

  async function cancel() {
    try {
      const run = await request<Run>(`/api/runs/${selected}/cancel`, { method: 'POST' })
      setRuns(old => old.map(r => r.run_id === selected ? run : r))
    } catch (e) { setError(String(e)) }
  }

  return <section className="mt-6 space-y-3 rounded-xl border bg-white p-5">
    <h3 className="font-semibold">Execution Panel</h3>
    <form className="flex gap-3" onSubmit={e => { e.preventDefault(); void submit() }}>
      <input aria-label="Task" placeholder="Describe the video task" className="flex-1 rounded border p-2"
        value={message} maxLength={10000} onChange={e => setMessage(e.target.value)} />
      <button disabled={sending || !message.trim()}>Submit</button>
    </form>
    {error && <p role="alert">{error}</p>}
    {runs.length > 0 && <select aria-label="Run" value={selected} onChange={e => choose(e.target.value)}>
      {runs.map(r => <option key={r.run_id} value={r.run_id}>{r.status} · {r.message}</option>)}
    </select>}
    {runs.some(r => r.run_id === selected && ['queued', 'running'].includes(r.status)) &&
      <button className="ml-3" onClick={cancel}>Stop task</button>}
    <ol className="space-y-2 text-sm">{events.map(e => <li key={e.id}>
      <strong>{eventLabels[e.name]}</strong>
      <span className="ml-2 whitespace-pre-wrap break-words">
        {e.data.answer ?? e.data.message ?? [e.data.tool_name, e.data.status].filter(Boolean).join(' · ')}
      </span>
      <details><summary>Event details</summary>
        <pre className="overflow-x-auto whitespace-pre-wrap">{JSON.stringify(e.data, null, 2)}</pre>
      </details>
    </li>)}</ol>
  </section>
}
