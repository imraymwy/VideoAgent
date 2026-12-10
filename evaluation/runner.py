import argparse
import asyncio
import hashlib
import fcntl
import json
import os
import re
import subprocess
from contextlib import AsyncExitStack
from datetime import datetime, timezone
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path
from uuid import uuid4

from evaluation.dataset import load, digest
from evaluation.metrics import score, costs, aggregate
from evaluation.trace_adapter import adapt, sanitize

ROOT=Path(__file__).resolve().parents[1]
RUNS=ROOT/'evaluation/runs'


def commit_hash():
    try:
        result = subprocess.run(['git','rev-parse','HEAD'],cwd=ROOT,capture_output=True,text=True)
        return result.stdout.strip() if result.returncode==0 else None
    except FileNotFoundError:
        return None


def write(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp')
    temp.write_text(obj if isinstance(obj,str) else json.dumps(obj,ensure_ascii=False,indent=2))
    temp.replace(path)


def failure(kind):
    return dict(status='error',task_success=None,failure_types=[kind],primary_failure_type=kind)


def classify(trace):
    error=trace.get('error_type') or ''
    if error=='MCPInfrastructureError': return 'infrastructure_error'
    if any(e.get('event_type')=='controller' and e.get('status')=='failed' for e in trace.get('events',[])):
        return 'llm_api_failure'
    return 'execution_failure'


async def execute(case, rep, directory, factory, timeout, judge=None):
    sessions,histories,turns={},{},[]
    threads = {}
    async def loop():
        for i,spec in enumerate(case['turns'],1):
            write(directory/'progress'/f"{case['case_id']}.{rep}.{i}.start.json",dict(started=datetime.now(timezone.utc).isoformat()))
            label=spec.get('session','default')
            if label not in sessions:
                sessions[label]=factory(label)
                histories[label]=[]
            trace=await sessions[label](spec['query'],i)
            if trace.get('query')!=spec['query']:
                raise ValueError('trace/query mismatch')
            tid = trace.get('thread_id')
            if tid is not None:
                if label in threads and threads[label]!=tid or any(t==tid and key!=label for key,t in threads.items()):
                    raise ValueError('offline thread isolation mismatch')
                threads[label] = tid
            trace.update(run_id=directory.name,case_id=case['case_id'],turn_id=i,repeat=rep)
            dest=directory/'traces'/f"{case['case_id']}.{rep}.{i}.json"
            write(dest,sanitize(trace))
            turn=dict(spec,evaluation_methods=case.get('evaluation_methods',['task_success','trajectory','grounding','arguments','context']),reference={**case['reference'],**spec.get('reference',{})},
                      expected_behavior={**case['expected_behavior'],**case.get('constraints',{}),**spec.get('expected_behavior',{})})
            if trace['status']=='completed':
                result=score(turn,trace,histories[label])
            else:
                result=failure(classify(trace))
            if judge and result['status']=='uncertain':
                from evaluation.judge import review
                result['judge_review'] = await review(judge,user_query=spec['query'],reference_answer=turn['reference'],
                                                      actual_answer=trace.get('answer'),tool_evidence=trace['calls'],
                                                      rubric=spec.get('rubric','Assess task completion and cite unsupported claims.'))
            turns.append(dict(result,**costs(trace),turn_id=i,thread_id=trace.get('thread_id'),
                              trace_reference=str(dest.relative_to(directory))))
            write(directory/'progress'/f"{case['case_id']}.{rep}.{i}.end.json",turns[-1])
            histories[label].extend(trace['calls'])
            if result['status']=='error':break
    try:
        await asyncio.wait_for(loop(),timeout)
    except TimeoutError:
        turns.append(failure('timeout'))
    except Exception as exc:
        turns.append(dict(failure('evaluation_harness_error'),exception_type=type(exc).__name__))
    return turns


def summarize(case,rep,turns):
    statuses={t['status'] for t in turns}
    status=next((k for k in ['error','fail','uncertain','pass'] if k in statuses),'skipped')
    if any(t.get('primary_failure_type')=='interrupted_attempt' for t in turns) or (turns and len(turns)<len(case['turns']) and status!='error'):
        status='interrupted'
    result=dict(case_id=case['case_id'],category=case['category'],repeat=rep,status=status,
                task_success={'pass':True,'fail':False}.get(status),evaluation_status=status,
                planned_turns=len(case['turns']),turns=turns,
                failure_type=next((t['primary_failure_type'] for t in turns if t.get('primary_failure_type')),None),
                trace_reference=[t['trace_reference'] for t in turns if 'trace_reference' in t])
    for k in ['tool_trajectory_score','tool_argument_score','grounding_score','context_score']:
        vals=[t[k] for t in turns if t.get(k) is not None]
        result[k]=sum(vals)/len(vals) if vals else None
    for k in ['latency_seconds','controller_calls','business_tool_calls','input_tokens','output_tokens']:
        result[k]=sum(t[k] for t in turns) if turns and all(t.get(k) is not None for t in turns) else None
    return result


def save(directory,rows,plan=None):
    def lines(items):return ''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in items)
    write(directory/'turn_results.jsonl',lines(dict(t,case_id=c['case_id'],repeat=c['repeat']) for c in rows for t in c['turns']))
    metrics=aggregate(rows,plan)
    write(directory/'metrics.json',metrics)
    write(directory/'failure_analysis.json',metrics['failure_types'])
    write(directory/'summary.md','# Evaluation '+directory.name+'\n\n'+
          '\n'.join(f"- {c['case_id']} ({c['repeat']}): {c['status']}" for c in rows)+'\n')
    write(directory/'case_results.jsonl',lines(rows))


async def main(a):
    judge=None
    if a.judge:
        from importlib import import_module
        module,fn=a.judge.split(':',1)
        judge=getattr(import_module(module),fn)
    cfg=json.loads(Path(a.config).read_text())
    if cfg['binding'] not in ('dynamic','full') or cfg['context'] not in ('structured','full'):
        raise ValueError('invalid configuration')
    selected=[c for c in load(a.dataset) if (not a.category or c['category']==a.category) and
              (not a.case or c['case_id'] in a.case)]
    if a.limit:selected=selected[:a.limit]
    if not selected:raise ValueError('empty selection')
    if a.repeat<1 or a.timeout<=0 or (a.limit is not None and a.limit<1):raise ValueError('invalid repeat or timeout')
    planned=sum(len(c['turns']) for c in selected)*a.repeat
    if a.dry_run:
        print(json.dumps(dict(cases=len(selected),turns=planned,repeat=a.repeat)));return
    if a.mode == 'live':
        max_cases = getattr(a, 'max_live_cases', 5)
        max_turns = getattr(a, 'max_live_turns', 8)

        if max_cases < 1 or max_turns < 1:
            raise ValueError('invalid live evaluation budget')

        planned_cases = len(selected) * a.repeat

        if planned_cases > max_cases or planned > max_turns:
            raise ValueError(
                f'Live evaluation budget exceeded: '
                f'planned_cases={planned_cases}, '
                f'max_live_cases={max_cases}, '
                f'planned_turns={planned}, '
                f'max_live_turns={max_turns}'
            )
    rid=a.resume or a.run_id or uuid4().hex
    if not re.fullmatch(r'[a-zA-Z0-9_-]+',rid):raise ValueError('invalid run ID')
    directory=RUNS/rid
    directory.mkdir(parents=True,exist_ok=bool(a.resume))
    async with AsyncExitStack() as stack:
        lock=stack.enter_context((directory/'run.lock').open('a'))
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if a.mode=='live':
            from dotenv import load_dotenv
            load_dotenv(ROOT/'.env',override=False)
        fixtures={v:digest(ROOT/'data/videos'/v) for c in selected for v in c['fixtures']}
        declared=json.loads((ROOT/'evaluation/datasets/manifest.json').read_text())
        if Path(a.dataset).name in declared['datasets']:
            if any(declared['fixtures'].get(k)!=v for k,v in fixtures.items()):
                raise ValueError('benchmark fixture hash mismatch')
        sources=hashlib.sha256()
        for folder in ('evaluation','agent','models','clients','tools','config','observability','retrieval','mcp_servers'):
            for file in sorted((ROOT/folder).glob('*.py')):
                sources.update(file.name.encode()+file.read_bytes())
        versions={}
        for pkg in ['mcp','langgraph','ultralytics','torch','transformers','opencv-python']:
            try: versions[pkg]=version(pkg)
            except PackageNotFoundError:versions[pkg]=None
        manifest=dict(run_id=rid,dataset_hash=digest(a.dataset),dataset_version=Path(a.dataset).stem,
                      agent_config=cfg,judge_provider=a.judge,mode=a.mode,git_commit=commit_hash(),
                      selection=[c['case_id'] for c in selected],repeat_count=a.repeat,timeout=a.timeout,
                      source_hash=sources.hexdigest(),tool_versions=versions,fixture_hashes=fixtures,model_name=os.getenv('LLM_MODEL','qwen-plus'),
                      model_parameters=dict(temperature=.1,max_retries=2,timeout=60),source=a.source)
        mp=directory/'manifest.json'
        rows=[]
        if a.resume:
            old=json.loads(mp.read_text())
            if any(old[k]!=v for k,v in manifest.items()):raise ValueError('resume manifest mismatch')
            if (directory/'case_results.jsonl').exists():
                rows=list(map(json.loads,(directory/'case_results.jsonl').read_text().splitlines()))
        else:
            write(mp,dict(manifest,start_time=datetime.now(timezone.utc).isoformat()))
        live=None
        startup_failure=None
        if a.mode=='live' and any(not c.get('pending_validation') and not any(row['case_id']==c['case_id'] and row['repeat']==r for row in rows) for c in selected for r in range(1,a.repeat+1)):
            from evaluation.live import backend
            try:
                live=await asyncio.wait_for(stack.enter_async_context(backend(directory,cfg)),a.timeout)
            except TimeoutError:
                startup_failure='timeout'
            except Exception:
                startup_failure='infrastructure_error'
        for rep in range(1,a.repeat+1):
            for c in selected:
                cid=c['case_id']
                if any(r['case_id']==cid and r['repeat']==rep for r in rows):continue
                def factory(label):
                    if live:
                        fn=live()
                        async def invoke(query,i):return await fn(query)
                        return invoke
                    thread=uuid4().hex
                    async def replay(query,i):
                        if a.mode=='mock':
                            return dict(query=query,answer='mock',calls=[],events=[],thread_id=thread,status='completed')
                        path=Path(a.source)/f'{cid}.{rep}.{i}.json'
                        data=json.loads(path.read_text())
                        return data if 'calls' in data else adapt(data)
                    return replay
                marker=directory/f'.started-{cid}-{rep}'
                if c.get('pending_validation'):turns=[]
                elif startup_failure:turns=[failure(startup_failure)]
                elif a.mode=='live' and marker.exists():
                    turns=[json.loads(f.read_text()) for f in sorted((directory/'progress').glob(f'{cid}.{rep}.*.end.json'))]
                    turns.append(failure('interrupted_attempt'))
                else:
                    marker.touch()
                    turns=await execute(c,rep,directory,factory,a.timeout,judge)
                rows.append(summarize(c,rep,turns))
                save(directory,rows,[len(item['turns']) for item in selected]*a.repeat)
        print(directory)


def cli():
    p=argparse.ArgumentParser()
    p.add_argument('--dataset',default=str(ROOT/'evaluation/datasets/smoke.jsonl'))
    p.add_argument('--config',default=str(ROOT/'evaluation/configs/baseline.json'))
    p.add_argument('--mode',choices=['offline','mock','live'],default='offline')
    p.add_argument('--judge',help='optional trusted local async provider module:function')
    p.add_argument('--source',help='offline trace directory: case.repeat.turn.json')
    p.add_argument('--dry-run',action='store_true')
    for k in ('run-id','resume','category'):p.add_argument('--'+k)
    p.add_argument('--case',action='append')
    p.add_argument('--repeat',type=int,default=1)
    p.add_argument('--limit',type=int)
    p.add_argument('--timeout',type=float,default=120)
    p.add_argument(
        '--max-live-cases',
        type=int,
        default=5,
        help='Maximum number of planned live case attempts'
    )

    p.add_argument(
        '--max-live-turns',
        type=int,
        default=8,
        help='Maximum number of planned live turns'
    )
    a=p.parse_args()
    if a.mode=='offline' and not a.source and not a.dry_run:p.error('--source required for offline mode')
    asyncio.run(main(a))
