"""Only this backend imports the Agent and opens a network-capable MCP session."""
import os
from contextlib import asynccontextmanager
from uuid import uuid4

from agent.dynamic_tool_agent import DynamicToolAgent
from agent.context_builder import ContextBuilder
from langchain_core.messages import SystemMessage, HumanMessage
from clients.mcp_connection_manager import MCPConnectionManager
from observability.resource_tracker import ResourceTracker
from evaluation.trace_adapter import adapt, sanitize


class FullHistory(ContextBuilder):
    def build(self, state, system_prompt):
        self.history_turns = len(state['messages'])
        return [SystemMessage(content=system_prompt), *self.select_messages(state['messages'])]


class Capture(ResourceTracker):
    def write_json(self, path, data):
        if 'events' in data:
            self.raw = data


@asynccontextmanager
async def backend(directory, config):
    os.environ.update(VIDEOAGENT_OUTPUT_DIR=str(directory/'artifacts'),
                      TOOL_BINDING_MODE='dynamic' if config['binding']=='dynamic' else 'static',
                      ENABLE_TOOL_CATALOG=str(config['catalog']),
                      ENABLE_AUTO_SCHEMA_RECOVERY=str(config['auto_recovery']),
                      TOOL_TOP_K=str(config['top_k']))
    manager = MCPConnectionManager()
    tools = await manager.start()
    try:
        def session():
            dispatched = set()
            class Dispatch:
                async def invoke(self, call):
                    dispatched.add(call['id'])
                    return await manager.invoke(call)
            tracker = Capture(directory/'traces')
            agent = DynamicToolAgent(tools,thread_id=uuid4().hex,mcp_manager=Dispatch(),tracker=tracker)
            if config['context']=='full':
                agent.context_builder = FullHistory()
            async def run(query):
                tracker.raw = None
                dispatched.clear()
                try:
                    await agent.run(query)
                except Exception:
                    if not tracker.raw:
                        raise
                messages=(await agent.get_state()).get('messages',[])
                start=max((i for i,m in enumerate(messages) if isinstance(m,HumanMessage)),default=0)
                trace = adapt(tracker.raw,messages[start:])
                for call in trace['calls']:
                    call['submitted'] = call.get('tool_call_id') in dispatched
                return trace
            return run
        yield session
    finally:
        await manager.close()
