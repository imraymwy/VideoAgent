import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from evaluation.dataset import load
from evaluation.trace_adapter import adapt, sanitize
from evaluation.metrics import score, number, costs, aggregate
from evaluation.runner import execute, summarize, save, write, classify, ROOT
from evaluation.compare import compare


def tool(name,args=None,obs=None):
    return dict(tool_name=name,kind='business',status='success',executed=True,tool_arguments=args,tool_observation=obs)


def trace(*calls,answer='10秒'):
    return dict(calls=list(calls),answer=answer,events=[],query='q',status='completed')


def turn(**b):
    return dict(query='q',reference={'field':'duration_seconds','value':10,'unit':'秒'},expected_behavior=b)


class Rules(unittest.TestCase):
    def test_dataset(self):
        cases=load(ROOT/'evaluation/datasets/smoke.jsonl')
        self.assertEqual(len(cases),10)
        self.assertTrue(any(len(c['turns'])>1 for c in cases))
    def test_invalid_dataset(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'invalid'
            p.write_text('{}')
            with self.assertRaises(ValueError):load(p)
    def test_trajectory_and_args(self):
        e=tool('info',{'video_path':'traffic.mp4'},{'duration_seconds':10})
        for rules,label in [(dict(required=['read']),'tool_selection_error'),(dict(forbidden=['info']),'tool_selection_error'),
                            (dict(args={'info':{'video_path':'test.mp4'}}),'tool_argument_error')]:
            r=score(turn(**rules),trace(e))
            self.assertIn(label,r['failure_types'])
            self.assertTrue(r['grounding_score'])
    def test_alternatives_and_order(self):
        calls=trace(tool('a'),tool('b'))
        for rules,ok in [(dict(paths=[['b'],['a','b']]),True),(dict(order=[['b','a']]),False),
                         (dict(paths=[['b','a']],mode='unordered'),True)]:
            self.assertEqual(score(turn(**rules),calls)['tool_trajectory_score'],ok)
    def test_provenance(self):
        a,b=tool('frame',{},dict(path='x')),tool('detect',dict(image='y'))
        edges=[['frame','path','detect','image']]
        self.assertFalse(score(turn(edges=edges),trace(a,b))['tool_argument_score'])
        self.assertFalse(score(turn(history_edges=edges),trace(b),[a])['context_score'])
        b['tool_arguments']['image']='x'
        self.assertTrue(score(turn(history_edges=edges),trace(b),[a])['context_score'])
        self.assertFalse(score(turn(forbidden=['frame'],history_edges=edges),trace(a,b),[a])['task_success'])
    def test_ground(self):
        self.assertEqual(number('不是18个人，而是20个人','人'),20)
        self.assertIsNone(score(turn(),trace())['grounding_score'])
        t=trace(tool('a',{},dict(duration_seconds=10)),answer='20秒')
        self.assertFalse(score(turn(),t)['grounding_score'])
        t['answer']='traffic.mp4 为10秒'
        self.assertFalse(score(turn(args={'a':{'video_path':'test.mp4'}}),t)['grounding_score'])
    def test_failure(self):
        t=dict(query='q',reference={'error':['不存在']},expected_behavior={'required':['info']})
        self.assertTrue(score(t,trace(dict(tool('info'),status='failed'),answer='文件不存在'))['task_success'])
        self.assertEqual(classify({'error_type':'MCPInfrastructureError'}),'infrastructure_error')
    def test_coverage(self):
        self.assertIsNone(costs(trace())['total_tokens'])
        rows=[summarize(dict(case_id='c',category='a',turns=[1]),1,[dict(status=s)]) for s in ['pass','uncertain','error']]
        self.assertEqual(aggregate(rows)['task_success_rate']['rate'],1/3)
    def test_adapter(self):
        path=next((ROOT/'outputs/traces').glob('*/task_*.json'),None)
        if path is None:
            self.skipTest('no historical trace available in this checkout')
        raw=json.loads(path.read_text())
        t=adapt(raw)
        self.assertEqual(t['task_id'],raw['task_id'])
        self.assertTrue(all(c['tool_arguments'] is None for c in t['calls']))
        with self.assertRaises(ValueError):adapt({})
        self.assertNotIn('token-value',str(sanitize({'Authorization':'token-value'})))
    def test_comparison_regression(self):
        case=dict(case_id='c',category='video',turns=[1])
        with tempfile.TemporaryDirectory() as tmp:
            a,b=Path(tmp)/'a',Path(tmp)/'b'
            for directory,status in [(a,'pass'),(b,'fail')]:
                write(directory/'manifest.json',dict(agent_config={},dataset_hash='v1'))
                save(directory,[summarize(case,1,[dict(status=status)])])
            self.assertEqual(compare(a,b)['regressed_cases'],[('c',1)])
            write(b/'manifest.json',dict(agent_config={},dataset_hash='v2'))
            self.assertFalse(compare(a,b)['comparable'])

    def test_multiple_facts_and_negation(self):
        e=tool('info',{},dict(duration_seconds=10,fps=25))
        t=turn()
        t['reference']={'facts':[t['reference'],{'field':'fps','unit':'fps','value':25}]}
        self.assertTrue(score(t,trace(e,answer='十秒，25fps'))['task_success'])
        self.assertFalse(score(t,trace(e,answer='十秒，30fps'))['task_success'])

    def test_call_join(self):
        raw=dict(events=[dict(event_type='tool',tool_call_id='x')])
        msgs=[SimpleNamespace(tool_calls=[dict(id='x',args={'timestamp':2})]),SimpleNamespace(tool_call_id='x',content='{"count":2}')]
        c=adapt(raw,msgs)['calls'][0]
        self.assertEqual(c['tool_observation'],{'count':2})
        self.assertEqual(c['tool_arguments'],{'timestamp':2})


class Runner(unittest.IsolatedAsyncioTestCase):
    async def test_isolation_and_offline(self):
        c=dict(case_id='c',category='cat',reference={},expected_behavior={},turns=[dict(turn(),session=x) for x in ['a','a','b']])
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            def factory(label):
                tid=object()
                async def invoke(q,i):return dict(trace(),thread_id=str(id(tid)))
                return invoke
            turns=await execute(c,1,p,factory,1)
            self.assertEqual(turns[0]['thread_id'],turns[1]['thread_id'])
            self.assertNotEqual(turns[0]['thread_id'],turns[2]['thread_id'])
            self.assertEqual(json.loads((p/turns[0]['trace_reference']).read_text())['query'],'q')
            save(p,[summarize(c,1,turns)])
            write(p/'manifest.json',dict(agent_config={}))
            self.assertEqual(len(compare(p,p)['unchanged_cases']),1)
    async def test_timeout_and_harness(self):
        c=dict(case_id='c',reference={},expected_behavior={},turns=[turn()])
        with tempfile.TemporaryDirectory() as d:
            for fn,label in [(lambda q,i:asyncio.sleep(.2),'timeout'),(lambda q,i:1/0,'evaluation_harness_error')]:
                r=await execute(c,1,Path(d),lambda _:fn,.01)
                self.assertEqual(r[0]['primary_failure_type'],label)
