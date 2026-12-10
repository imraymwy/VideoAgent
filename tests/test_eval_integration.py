"""Network-free controller, real graph, MCP stdio child, and original video fixture."""
import tempfile
import os
import unittest
from pathlib import Path
from unittest.mock import patch

from langchain_core.messages import AIMessage, ToolMessage
from evaluation.live import backend
from evaluation.runner import ROOT
from evaluation.dataset import load
from evaluation.metrics import score


class LocalController:
    model_name='test-double'
    def bind_tools(self, tools):
        return self

    async def ainvoke(self, messages):
        if not isinstance(messages[-1],ToolMessage):
            return AIMessage(content='',tool_calls=[dict(id='read-metadata',name='get_video_info',args={'video_path':'test.mp4'})])
        from agent.state_manager import parse_tool_result
        data=parse_tool_result(messages[-1].content)
        return AIMessage(content=f"{data['duration_seconds']}秒")


class Integration(unittest.IsolatedAsyncioTestCase):
    async def test_local_pipeline(self):
        case=next(c for c in load(ROOT/'evaluation/datasets/smoke.jsonl') if c['case_id']=='metadata_test')
        with tempfile.TemporaryDirectory(dir=ROOT/'evaluation') as tmp, patch.dict(os.environ), patch(
                'agent.dynamic_tool_agent.create_llm',return_value=LocalController()):
            async with backend(Path(tmp),dict(binding='full',context='structured',catalog=True,auto_recovery=True,top_k=2)) as new:
                trace=await new()(case['turns'][0]['query'])
                self.assertEqual(trace['status'],'completed')
                self.assertTrue(trace['calls'][0]['submitted'])
                self.assertEqual(trace['calls'][0]['tool_observation']['duration_seconds'],10)
                self.assertTrue(score(case['turns'][0],trace)['task_success'])
