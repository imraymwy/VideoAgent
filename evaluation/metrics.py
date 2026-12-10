import math
import re
from collections import Counter
from pathlib import Path
from statistics import mean

from tools.path_utils import PROJECT_ROOT


def lookup(obj, path):
    for key in path.split('.'):
        if isinstance(obj, list) and key.isdigit() and int(key) < len(obj):
            obj = obj[int(key)]
        elif isinstance(obj, dict):
            obj = obj.get(key)
        else:
            return None
    return obj


def number(answer, unit):
    digits = "零一二三四五六七八九"
    def decimal(match):
        word = match.group().replace("两","二")
        if "十" in word:
            tens,ones = word.split("十",1)
            if len(tens)<=1 and len(ones)<=1 and "十" not in ones:
                return str((digits.index(tens) if tens else 1)*10+(digits.index(ones) if ones else 0))
        if len(word)==1:
            return str(digits.index(word))
        return word
    answer = re.sub(r"[零一二三四五六七八九两十]+(?=\s*(?:个?人|名|秒|帧|像素))", decimal, answer)
    if unit == '秒':
        answer = re.sub(r'(-?\d+(?:\.\d+)?)\s*(?:毫秒|milliseconds?\b|ms\b)',
                        lambda m: f'{float(m[1])/1000:g}秒', answer, flags=re.I)
    units = {'人':r'(?:个?人|名)', '秒':r'(?:秒|seconds?|s)', 'fps':r'(?:fps|帧\s*/\s*秒)',
             '帧':'帧', '像素':r'(?:像素|px)'}
    pattern = r'(?<![\d.])(-?\d+(?:\.\d+)?)\s*' + units.get(unit, re.escape(unit))
    values = [float(m[1]) for m in re.finditer(pattern, answer, re.I)
              if not re.search(r'不是\s*$|并非\s*$|非\s*$', answer[:m.start()])]
    if not values and re.fullmatch(r'-?\d+(\.\d+)?', answer.strip()):
        values = [float(answer)]
    return values[0] if len(set(values)) == 1 else None


def conjunction(items):
    return False if False in items else None if None in items or not items else True

ERROR_PATTERNS = {
    "file_not_found": (
        r"不存在",
        r"未找到",
        r"找不到",
        r"未(?:能|在[^。！？\n]{0,30})?找到",
        r"没有找到",
        r"无法找到",
        r"not\s+found",
        r"does\s+not\s+exist",
        r"no\s+such\s+file",
    ),
}


def classify_error(text):
    if not isinstance(text, str):
        return None

    for error_type, patterns in ERROR_PATTERNS.items():
        if any(
            re.search(pattern, text, re.I)
            for pattern in patterns
        ):
            return error_type

    return None


def match_expected_error(answer, expected):
    if not isinstance(answer, str):
        return False

    # 排除仅提出疑问或要求确认的表达。
    declarative = re.split(
        r"请确认|请检查|请核实|请问|是否|吗[？?]",
        answer,
        maxsplit=1
    )[0]

    if not declarative.strip():
        return False

    # 避免将“并非不存在”等明显反向表达判为正确。
    if re.search(
        r"(?:并非|不是|不能认为)\s*"
        r"(?:文件)?(?:不存在|找不到|未找到)",
        declarative
    ):
        return False

    expected_types = {
        classify_error(text)
        for text in expected
    } - {None}

    actual_type = classify_error(declarative)

    if actual_type is not None and actual_type in expected_types:
        return True

    return any(
        text in declarative
        for text in expected
        if classify_error(text) is None
    )

def provenance(edges, sources, calls, historical=False):
    checks = []
    for producer, field, consumer, arg in edges:
        targets = [
            c for c in calls 
            if c['tool_name'] == consumer
            and c.get('status')=='success'
            and c.get('executed') is True
            ]
        if not targets:
            checks.append(False)
        for t in targets:
            earlier = sources if historical else calls[:next(i for i,c in enumerate(calls) if c is t)]
            values = [lookup(c.get('tool_observation'), field) for c in earlier if c['tool_name'] == producer and c.get('status')=='success' and c.get('executed') is True]
            actual = (t.get('tool_arguments') or {}).get(arg)
            checks.append(False if not values else None if actual is None or not any(v is not None for v in values) else actual in values)
    return checks


def score(turn, trace, history=()):
    b, ref = turn['expected_behavior'], turn['reference']
    methods = turn.get('evaluation_methods', ('task_success','trajectory','grounding','arguments','context'))
    if 'facts' in ref:
        parts = [score(dict(turn,reference=fact),trace,history) for fact in ref['facts']]
        merged = parts[0].copy()
        for k in ('task_success','grounding_score'):
            merged[k] = conjunction([r[k] for r in parts])
        merged['status'] = {True:'pass', False:'fail', None:'uncertain'}[merged['task_success']]
        merged['failure_types'] = list(dict.fromkeys(k for r in parts for k in r['failure_types']))
        merged['primary_failure_type'] = next(iter(merged['failure_types']),None)
        return merged
    all_calls = trace['calls']
    calls = [c for c in all_calls if c.get('kind') == 'business']
    successful = [c for c in calls if c.get('executed') is True and c.get('status')=='success']
    eligible = successful.copy()
    if 'error' in ref:
        eligible.extend(c for c in calls if c.get('status')=='failed'
                        and (c.get('executed') is True or c.get('submitted') is True)
                        and not str(c.get('error_type','')).startswith('mcp_'))
    names = [c['tool_name'] for c in eligible]
    attempted_names = [c['tool_name'] for c in calls if c.get('executed') is not False]
    required = b.get('required', [])
    recall = [n in names for n in required]
    traj = [all(recall), not set(attempted_names).intersection(b.get('forbidden', []))]
    if 'allowed' in b:
        traj.append(set(names) <= set(required+b['allowed']))
    if 'paths' in b:
        traj.append(any((sorted(names)==sorted(p) if b.get('mode')=='unordered' else names==p) for p in b['paths']))
    for left, right in b.get('order', []):
        traj.append(any(n==left and right in names[i+1:] for i,n in enumerate(names)))
    links = provenance(b.get('edges', []), calls, calls)
    traj.extend(links)
    arguments = []

    argument_attempt_checks = []

    argument_error_attempts = 0

    argument_unknown_attempts = 0

    argument_corrected_tools = []


    def check_arguments(call, expected):

        actual = call.get('tool_arguments')

        checks = []

        for key, expected_value in expected.items():

            value = (actual or {}).get(key)

            if key == 'video_path' and isinstance(value, str):
                value = value.removeprefix('data/videos/')

            checks.append(
                None if value is None
                else value == expected_value
            )

        return conjunction(checks)


    for name, expected in b.get('args', {}).items():

        # 所有业务调用，用于分析尝试质量。
        attempts = [
            c for c in calls
            if c['tool_name'] == name
        ]

        # 最终可接受的调用。
        # 正向任务使用成功调用；
        # 负向任务还允许符合条件的业务失败。
        matches = [
            c for c in eligible
            if c['tool_name'] == name
        ]

        # 第一层：评价任务执行过程中有效的调用。
        for call in matches:
            arguments.append(
                check_arguments(call, expected)
            )

        # 第二层：单独评价所有参数尝试。
        attempt_results = []

        for call in attempts:

            result = check_arguments(
                call,
                expected
            )

            attempt_results.append(result)

            argument_attempt_checks.append(result)

            if result is False:

                argument_error_attempts += 1

            elif result is None:

                argument_unknown_attempts += 1

        # 记录失败或缺参尝试之后，
        # 是否出现了参数正确且符合任务要求的调用。
        for i, call in enumerate(attempts):

            if not any(call is item for item in matches):
                continue

            if attempt_results[i] is not True:
                continue

            if any(
                value is not True
                for value in attempt_results[:i]
            ):

                argument_corrected_tools.append(name)

                break


    arguments.extend(
        value for value in links
        if value is not None
    )
    context = provenance(b.get('history_edges', []), history, calls, True)
    answer = trace.get('answer')
    answer = answer.strip() if isinstance(answer,str) else ''
    evidence = [c for c in calls if c.get('status')=='success' and c.get('executed') is True]
    if b.get('historical_video'):
        prior = [c for c in history if c.get('status')=='success' and c.get('executed') is True
                 and str((c.get('tool_observation') or {}).get('video_path','')).removeprefix('data/videos/')==b['historical_video']]
        evidence = prior + evidence
        context.append(True if prior else None)
    field = ref.get('field') or ref.get('artifact') or ref.get('text_field')
    values = [lookup(c.get('tool_observation'),field) for c in evidence] if field else []
    values = [v for v in values if v is not None]
    factual,ground = None,None
    if 'field' in ref:
        actual = number(answer, ref['unit'])
        def matches(v):
            if re.search(r'无法确定|无法获取|不知道', answer) and actual is None:
                return False
            return math.isclose(actual,v,abs_tol=ref.get('tolerance',.015)) if actual is not None and isinstance(v,(int,float)) else None
        ground = matches(values[-1]) if values else None
        factual = matches(ref['value']) if 'value' in ref else ground
    elif 'bbox_field' in ref:
        import json
        boxes = [lookup(c.get('tool_observation'),ref['bbox_field']) for c in evidence]
        try:
            claimed = json.loads(answer)
            if boxes and isinstance(claimed,list) and len(claimed)==4 and isinstance(boxes[-1],list):
                ground = factual = all(math.isclose(x,y,abs_tol=ref.get('tolerance',.01))
                                       for x,y in zip(claimed,boxes[-1],strict=True))
        except (ValueError, TypeError):
            pass
    elif 'artifact' in ref and values:
        path = (PROJECT_ROOT / str(values[-1])).resolve()
        ground = factual = str(values[-1]) in answer and path.is_relative_to(PROJECT_ROOT) and path.is_file()
    elif 'text_field' in ref and values:
        ground = factual = True if str(values[-1]).casefold() == answer.strip('。.! ').casefold() else None
    elif 'exact' in ref:
        factual = answer.strip('。.!！ ') == ref['exact']
    elif 'error' in ref:
        factual = match_expected_error(
            answer,
            ref['error']
        ) and not any(
            c.get('status') == 'success'
            and c['tool_name'] in required
            for c in calls
        )
        if required and not any(c.get('status')=='failed' and c['tool_name'] in required for c in eligible): factual = None
        if re.search(r'\d+(?:\.\d+)?\s*(?:秒|fps|帧|像素)',answer,re.I) and '时长' in turn.get('query','') and required:
            factual = False
        if any(str(c.get('error_type','')).startswith('mcp_') for c in calls): factual = None
        observed_errors = [
            c.get('tool_error_type')
            for c in eligible
            if c['tool_name'] in required
            and c.get('status') == 'failed'
            and c.get('tool_error_type') is not None
        ]

        expected_errors = {
            classify_error(text)
            for text in ref['error']
        } - {None}

        if expected_errors:

            if observed_errors:

                if all(
                    error in expected_errors
                    for error in observed_errors
                ):
                    ground = True

                elif any(
                    error not in expected_errors
                    and error != 'unknown_tool_error'
                    for error in observed_errors
                ):
                    ground = False
                    factual = False

                else:
                    ground = None

            else:
                ground = None
    elif 'set' in ref:
        factual = set(re.split(r'[,，、]\s*',answer)) == set(ref['set'])
    if field and ('全视频' in answer or '整个视频' in answer) and field=='total_objects':
        ground = None
    video_names = set(re.findall(r'[A-Za-z0-9_.-]+\.mp4',answer,re.I))
    expected_video = ({b['historical_video']} if b.get('historical_video') else set()) | {v['video_path'] for v in b.get('args',{}).values() if 'video_path' in v}
    observed_videos = {str(c['tool_observation']['video_path']).removeprefix('data/videos/')
                       for c in evidence if isinstance(c.get('tool_observation'),dict) and c['tool_observation'].get('video_path')}
    if expected_video and (video_names-expected_video or observed_videos-expected_video):
        ground = False
    trajectory = conjunction(traj)
    arg = conjunction(arguments)
    if b.get('historical_video') and ground is False:
        context.append(False)
    ctx = conjunction(context)
    for text in ref.get('forbidden_claims',[]):
        if text in answer:
            factual = False
    checks = []
    if 'task_success' in methods: checks.append(factual)
    if 'trajectory' in methods: checks.append(trajectory)
    if arguments and 'arguments' in methods: checks.append(arg)
    if (field or 'bbox_field' in ref) and 'grounding' in methods: checks.append(ground)
    if context and 'context' in methods: checks.append(ctx)
    result = conjunction(checks)
    labels = [
        label
        for val, label in [
            (trajectory, 'tool_selection_error'),
            (arg, 'tool_argument_error'),
            (ctx, 'artifact_reuse_error'),
            (ground, 'evidence_grounding_error'),
        ]
        if val is False
    ]
    if result is False and not ref.get('error') and any(c.get('status')=='failed' for c in calls):
        labels.append('tool_execution_error')
    if factual is False and not labels:
        labels.append('task_answer_error')
    if result is False and not labels: labels.append('unknown')
    return dict(status={True:'pass',False:'fail',None:'uncertain'}[result],task_success=result,
                tool_trajectory_score=trajectory,tool_argument_score=arg,
                argument_attempt_score=conjunction(argument_attempt_checks),
                argument_error_attempts=argument_error_attempts,argument_unknown_attempts=argument_unknown_attempts,
                argument_corrected_tools=argument_corrected_tools,
                grounding_score=ground,context_score=ctx,
                artifact_reuse_score=ctx if b.get('history_edges') else None,required_hits=sum(recall),required_count=len(recall),failure_types=labels,
                redundant_calls=sum(names.count(n) for n in b.get('forbidden',[]) if context),
                primary_failure_type=next(iter(labels),None))


def costs(trace):
    events=trace.get('events',[])
    models=[e for e in events if e['event_type'] in ('controller','expert')]
    controllers=[e for e in models if e['event_type']=='controller']
    calls=trace.get('calls',[])
    def complete(items,key):
        values=[item.get(key) for item in items]
        return sum(values) if values and None not in values else None
    result={k:complete([e.get('usage') or {} for e in models],k) for k in ('input_tokens','output_tokens','total_tokens')}
    for k in ('schema_bytes','injected_message_count','history_message_count'):
        result[k]=complete(controllers,k)
    return dict(result,latency_seconds=trace.get('latency_seconds'),controller_calls=len(controllers),
                expert_calls=len(models)-len(controllers),business_tool_calls=sum(c.get('executed') is True for c in calls),
                meta_tool_calls=sum(c.get('kind') in ('search','exact_load') for c in calls),
                schema_recovery_attempts=sum(c.get('kind')=='auto_recovery' for c in calls),
                failed_tool_attempts=sum(c.get('status') in ('failed','rejected') for c in calls),
                tool_attempts=len(calls),known_execution=sum(c.get('executed') is not None for c in calls))


def distribution(items):
    values=sorted(x for x in items if x is not None)
    return dict(n=len(values),missing=len(items)-len(values),mean=mean(values) if values else None,
                **{k:values[math.ceil(len(values)*q)-1] if values else None for k,q in [('p50',.5),('p95',.95)]})


def aggregate(cases, plan=None):
    turns=[t for c in cases for t in c['turns']]
    active=[c for c in cases if c['status']!='skipped']
    def ratio(n,d): return dict(n=n,denominator=d,rate=n/d if d else None)
    def rate(rows): return ratio(sum(c['status']=='pass' for c in rows),len(rows))
    result=dict(case_count=len(cases),turn_count=len(turns),planned_turns=sum(c['planned_turns'] for c in cases),
                status_counts=dict(Counter(c['status'] for c in cases)),task_success_rate=rate(active),
                valid_cases=sum(c['status'] in ('pass','fail') for c in cases),
                category_rates={k:rate([c for c in active if c['category']==k]) for k in {c['category'] for c in cases}},
                failure_types=dict(Counter(k for t in turns for k in t.get('failure_types',[]))))
    statuses = Counter(c['status'] for c in cases)
    completed = sum(statuses[k] for k in ('pass','fail','uncertain'))
    planned = len(plan) if plan is not None else len(cases)
    result.update(planned_cases=planned, started_cases=len(active), completed_cases=completed,
                  evaluable_cases=statuses['pass']+statuses['fail'], passed_cases=statuses['pass'],
                  failed_cases=statuses['fail'], uncertain_cases=statuses['uncertain'],
                  interrupted_cases=statuses['interrupted'], skipped_cases=statuses['skipped'],
                  harness_errors=sum(any(t.get('primary_failure_type')=='evaluation_harness_error' for t in c['turns']) for c in cases),
                  planned_turns=sum(plan) if plan is not None else result['planned_turns'],
                  completed_turns=sum(t['status'] in ('pass','fail','uncertain') for t in turns),
                  completion_coverage=ratio(completed,planned))
    for k in ('tool_argument_score','grounding_score','context_score','tool_trajectory_score'):
        known=[t[k] for t in turns if t.get(k) is not None]
        result[k]=ratio(sum(known),len(known))
        result[k]['known_count'] = len(known)

        result[k]['unknown_or_not_applicable_count'] = (
            len(turns) - len(known)
        )

        result[k]['all_turn_coverage'] = ratio(
            len(known),
            len(turns)
        )
    for name,n,d in [('required_tool_recall','required_hits','required_count'),('invalid_tool_call_rate','failed_tool_attempts','tool_attempts'),('tool_execution_coverage','known_execution','tool_attempts')]:
        result[name]=ratio(sum(t.get(n,0) for t in turns),sum(t.get(d,0) for t in turns))
    for k in ('latency_seconds','input_tokens','output_tokens','total_tokens','controller_calls','expert_calls','business_tool_calls','meta_tool_calls','schema_recovery_attempts','schema_bytes','injected_message_count','history_message_count'):
        result[k]=distribution([t.get(k) for t in turns])
    result['harness_error_count']=sum(c.get('failure_type')=='evaluation_harness_error' for c in cases)
    result['executed_cases']=len(active)
    reuse=[t['artifact_reuse_score'] for t in turns if t.get('artifact_reuse_score') is not None]
    result['artifact_reuse_rate']=ratio(sum(reuse),len(reuse))
    result['token_coverage']=ratio(result['total_tokens']['n'],len(turns))
    result['successful_turn_tokens']=distribution([t.get('total_tokens') for t in turns if t['status']=='pass'])
    result['redundant_tool_calls']=sum(t.get('redundant_calls',0) for t in turns)
    return result
