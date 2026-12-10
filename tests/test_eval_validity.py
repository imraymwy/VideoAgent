import unittest
from evaluation.metrics import score, costs, aggregate
from evaluation.runner import summarize
from tests.test_eval_framework import tool, trace, turn


class Audit(unittest.TestCase):
    def test_duration(self):
        for answer,want in [('10秒','pass'),('10.0 seconds','pass'),('10000毫秒','pass'),('不是10秒，而是20秒','fail'),
                            ('共10帧，时长5秒','fail'),('可能10秒或20秒','uncertain'),('无法确定视频时长','fail')]:
            with self.subTest(answer=answer):
                self.assertEqual(score(turn(),trace(tool('info',{},dict(duration_seconds=10)),answer=answer))['status'],want)

    def test_execution(self):
        for extra in [dict(executed=False),dict(executed=None),dict(status='failed'),dict(kind='auto_recovery')]:
            self.assertFalse(score(turn(required=['info']),trace(dict(tool('info'),**extra)))['tool_trajectory_score'])
        retried=dict(tool('info'),mcp_recovery={'retried':True})
        self.assertEqual(costs(trace(retried))['business_tool_calls'],1)
        self.assertFalse(score(turn(paths=[['info']]),trace(retried,tool('info')))['tool_trajectory_score'])

    def test_arguments(self):
        expected=dict(video_path='traffic.mp4',timestamp_seconds=1,target_class='person',limit=1,offset=0)
        for k,bad in [('video_path','test.mp4'),('timestamp_seconds',.5),('target_class','car'),('offset',2),('limit',5)]:
            r=score(turn(args={'a':expected}),trace(tool('a',dict(expected,**{k:bad}))))
            self.assertFalse(r['tool_argument_score'])

    def test_cross_video(self):
        e=tool('info',dict(video_path='test.mp4'),dict(video_path='data/videos/traffic.mp4',duration_seconds=10))
        self.assertFalse(score(turn(args={'info':{'video_path':'test.mp4'}}),trace(e))['grounding_score'])

    def test_relative_grounding(self):
        r=score(turn(),trace(tool('info',{},dict(duration_seconds=20)),answer='20秒'))
        self.assertTrue(r['grounding_score'])
        self.assertFalse(r['task_success'])
        t=dict(query='数量',expected_behavior={},reference={'field':'total_objects','unit':'人'})
        self.assertIsNone(score(t,trace(tool('detect',{},dict(total_objects=3)),answer='整个视频有3人'))['grounding_score'])

    def test_denominators(self):
        c=dict(case_id='a',turns=[1,2],category='x')
        rows=[summarize(c,1,[dict(status='pass')]),summarize(c,2,[]),
              summarize(c,3,[dict(status='error',primary_failure_type='evaluation_harness_error')])]
        m=aggregate(rows,[2,2,2,2])
        self.assertEqual([m[k] for k in ('planned_cases','started_cases','completed_cases','interrupted_cases',
                                         'harness_errors','skipped_cases','planned_turns','completed_turns')],[4,2,0,1,1,1,8,1])
        self.assertIsNone(m['grounding_score']['rate'])
