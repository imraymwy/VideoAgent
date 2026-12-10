"""Join checkpoint observations to resource events
by protocol ID, never by position.
"""

import re

from agent.state_manager import parse_tool_result


def sanitize(value):

    if isinstance(value, dict):

        return {
            k: sanitize(v)
            for k, v in value.items()
            if not re.search(
                r'api.?key|authorization|password|secret|'
                r'base64|image_url|^data$',
                k,
                re.I
            )
        }

    if isinstance(value, list):

        return [
            sanitize(x)
            for x in value[:128]
        ]

    if isinstance(value, str):

        value = re.sub(
            r'(?i)bearer\s+\S+|sk-[\w-]{8,}|'
            r'data:[^ ]+;base64,[\w/+=]+|'
            r'[A-Za-z0-9+/=]{120,}',
            '[redacted]',
            value
        )

        return value[:6000]

    return value


def extract_text_content(content):
    """Extract text without retaining image payloads."""

    if isinstance(content, str):
        return content

    if isinstance(content, list):

        parts = []

        for item in content:

            if isinstance(item, str):
                parts.append(item)

            elif isinstance(item, dict):

                if item.get("type") == "text":

                    text = item.get("text")

                    if isinstance(text, str):
                        parts.append(text)

        return "\n".join(parts) or None

    if isinstance(content, dict):

        for key in ("message", "error", "text"):

            value = content.get(key)

            if isinstance(value, str):
                return value

    return None


def classify_tool_error(message):
    """Conservative classification of observed errors."""

    if not isinstance(message, str):
        return None

    patterns = {

        "argument_validation_error": (
            r"validation error",
            r"field required",
            r"validationerror",
        ),

        "permission_denied": (
            r"permission denied",
            r"access denied",
            r"权限不足",
            r"拒绝访问",
        ),

        "file_not_found": (
            r"文件不存在",
            r"视频不存在",
            r"file not found",
            r"no such file",
            r"filenotfounderror",
        ),

        "invalid_timestamp": (
            r"时间戳超出",
            r"时间戳越界",
            r"timestamp.*out of range",
            r"超出视频时长",
        ),

        "transport_error": (
            r"closedresourceerror",
            r"brokenresourceerror",
            r"brokenpipeerror",
            r"connection reset",
        ),
    }

    for error_type, expressions in patterns.items():

        if any(
            re.search(pattern, message, re.I)
            for pattern in expressions
        ):
            return error_type

    return "unknown_tool_error"


def adapt(raw, messages=()):

    args = {}
    obs = {}
    parents = {}

    # Preserve textual observations separately.
    observation_texts = {}

    for message in messages:

        for call in getattr(
            message,
            'tool_calls',
            ()
        ):

            args[call['id']] = call['args']

        if hasattr(message, 'tool_call_id'):

            cid = message.tool_call_id

            obs[cid] = parse_tool_result(
                message.content
            )

            observation_texts[cid] = (
                extract_text_content(
                    message.content
                )
            )

    events = raw.get('events')

    if events is None:
        raise ValueError('missing events')

    calls = []

    for event in events:

        if event['event_type'] == 'controller':

            for call in event.get(
                'generated_tool_calls',
                []
            ):

                parents[
                    call.get('tool_call_id')
                ] = event.get('event_id')

        if event['event_type'] == 'tool':

            cid = event.get('tool_call_id')

            observation = obs.get(cid)

            error_message = None
            observed_error_type = None

            if event.get('status') == 'failed':

                error_message = (
                    observation_texts.get(cid)
                )

                if error_message:

                    observed_error_type = (
                        classify_tool_error(
                            error_message
                        )
                    )

            calls.append(
                dict(
                    event,

                    controller_call_id=(
                        parents.get(cid)
                    ),

                    tool_arguments=args.get(cid),

                    tool_observation=observation,

                    tool_error_message=error_message,

                    tool_error_type=observed_error_type,

                    requested=(
                        True
                        if cid in parents or cid in args
                        else None
                    ),

                    submitted=event.get('submitted')
                )
            )

    return sanitize(
        dict(
            query=raw.get('query'),
            answer=raw.get('answer'),
            status=raw.get('status'),
            task_id=raw.get('task_id'),
            thread_id=raw.get('session_id'),
            calls=calls,
            events=events,
            summary=raw.get('summary', {}),
            latency_seconds=raw.get('latency_seconds'),
            error_type=(
                raw.get('error') or {}
            ).get('type')
        )
    )