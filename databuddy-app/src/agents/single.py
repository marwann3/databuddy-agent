"""Baseline: ONE agent that owns every tool (DataBuddy v1 grown to 10 tools)."""
from src.agents import prompts as P
from src.agents.factory import get_llm, make_tools
from src.agents.runner import Team, Trace
from src.retrieval.knowledge import search_knowledge_base
from src.tools import data_tools, ticket_tools


def build_single(llm=None) -> Team:
    from llama_index.core.agent.workflow import AgentWorkflow, FunctionAgent

    llm = llm or get_llm()
    functions = data_tools.ALL_DATA_TOOLS + ticket_tools.TICKET_TOOLS + [search_knowledge_base]
    agent = FunctionAgent(name="databuddy", description="Single agent with all tools",
                          system_prompt=P.single_prompt(), tools=make_tools(functions), llm=llm)
    workflow = AgentWorkflow(agents=[agent], root_agent="databuddy", timeout=600)
    return Team("single", workflow, Trace())
