"""Swarm pattern (peers): no coordinator. Agents hand off to each other with the built-in `handoff` tool.

`AgentWorkflow` stores the active agent in the Context, so with the same Context the next user
message starts at the agent that spoke last (this is `active_agent` from the swarm lab).
"""
from src.agents import prompts as P
from src.agents.factory import build_specialists, get_llm
from src.agents.runner import Team, Trace


def build_swarm(llm=None, root: str = P.ANALYST) -> Team:
    from llama_index.core.agent.workflow import AgentWorkflow

    llm = llm or get_llm()
    agents = list(build_specialists(llm, swarm=True).values())
    workflow = AgentWorkflow(agents=agents, root_agent=root, timeout=600)
    return Team("swarm", workflow, Trace())
