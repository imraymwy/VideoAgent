import json
from pathlib import Path
from evaluation.metrics import aggregate


def compare(a,b):
    def read(path):
        path=Path(path)
        return (json.loads((path/'manifest.json').read_text()),
                {(c['case_id'],c['repeat']):c for c in map(json.loads,(path/'case_results.jsonl').read_text().splitlines())})
    left,x=read(a)
    right,y=read(b)
    keys=('dataset_hash','mode','model_name','model_parameters','tool_versions','fixture_hashes','timeout')
    mismatch=[k for k in keys if left.get(k)!=right.get(k)]
    differing=[k for k in left['agent_config'] if left['agent_config'][k]!=right['agent_config'].get(k)]
    if len(differing)>1:mismatch.append('multiple_config_factors')
    if mismatch:return dict(comparable=False,reasons=mismatch,incomparable_cases=sorted(set(x)|set(y)))
    shared=sorted(set(x)&set(y))
    result=dict(comparable=True,changed_config=differing,incomparable_cases=sorted(set(x)^set(y)),
                improved_cases=[],regressed_cases=[],unchanged_cases=[],unresolved_cases=[])
    for k in shared:
        old,new=x[k]['status'],y[k]['status']
        if old==new:bucket='unchanged_cases'
        elif (old,new)==('fail','pass'):bucket='improved_cases'
        elif (old,new)==('pass','fail'):bucket='regressed_cases'
        else:bucket='unresolved_cases'
        result[bucket].append(k)
    m,n=(aggregate([v[k] for k in shared]) for v in (x,y))
    delta={}
    for k in ('task_success_rate','grounding_score','tool_argument_score','latency_seconds','total_tokens'):
        field='rate' if 'rate' in m[k] else 'mean'
        u,v=m[k][field],n[k][field]
        delta[k]=None if u is None or v is None else v-u
    return dict(result,metric_delta=delta,latency_delta=delta['latency_seconds'],token_delta=delta['total_tokens'],
                new_failure_types=sorted(set(n['failure_types'])-set(m['failure_types'])))
