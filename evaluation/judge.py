"""Optional independent reviewer; provider returns its own accounting."""
from time import monotonic
from evaluation.trace_adapter import sanitize


async def review(provider=None, *, user_query, reference_answer, actual_answer, tool_evidence, rubric):
    if provider is None:
        return {'verdict':'skipped'}
    start=monotonic()
    try:
        result=await provider(sanitize(dict(user_query=user_query,reference_answer=reference_answer,
                                            actual_answer=actual_answer,tool_evidence=tool_evidence,rubric=rubric)))
        if (result['verdict'] not in ('pass','fail','uncertain') or not 0<=result['score']<=1
            or not isinstance(result['unsupported_claims'],list) or not isinstance(result['reason'],str)
            or not result['model']):raise ValueError('invalid review')
        return dict(sanitize(result),latency_seconds=monotonic()-start)
    except Exception as exc:
        return dict(verdict='skipped',error_type=type(exc).__name__,latency_seconds=monotonic()-start)
