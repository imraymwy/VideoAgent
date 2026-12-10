"""Join checkpoint observations to resource events by protocol ID, never by position."""
import re
from agent.state_manager import parse_tool_result


def sanitize(value):
    if isinstance(value, dict):
        return {k: sanitize(v) for k, v in value.items()
                if not re.search(r'api.?key|authorization|password|secret|base64|image_url|^data$', k, re.I)}
    if isinstance(value, list):
        return [sanitize(x) for x in value[:128]]
    if isinstance(value, str):
        value = re.sub(r'(?i)bearer\s+\S+|sk-[\w-]{8,}|data:[^ ]+;base64,[\w/+=]+|[A-Za-z0-9+/=]{120,}', '[redacted]', value)
        return value[:6000]
    return value


def adapt(raw, messages=()):
    args, obs, parents = {}, {}, {}
    for m in messages:
        for call in getattr(m, 'tool_calls', ()):
            args[call['id']] = call['args']
        if hasattr(m, 'tool_call_id'):
            obs[m.tool_call_id] = parse_tool_result(m.content)
    events = raw.get('events')
    if events is None:
        raise ValueError('missing events')
    calls = []
    for e in events:
        if e['event_type'] == 'controller':
            for call in e.get('generated_tool_calls', []):
                parents[call.get('tool_call_id')] = e.get('event_id')
        if e['event_type'] == 'tool':
            cid = e.get('tool_call_id')
            calls.append(dict(e, controller_call_id=parents.get(cid), tool_arguments=args.get(cid),
                              tool_observation=obs.get(cid), requested=True if cid in parents or cid in args else None,
                              submitted=e.get('submitted')))
    return sanitize(dict(query=raw.get('query'), answer=raw.get('answer'), status=raw.get('status'),
                         task_id=raw.get('task_id'), thread_id=raw.get('session_id'), calls=calls,
                         events=events, summary=raw.get('summary', {}), latency_seconds=raw.get('latency_seconds'),
                         error_type=(raw.get('error') or {}).get('type')))
