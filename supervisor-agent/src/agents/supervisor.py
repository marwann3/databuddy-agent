"""Supervisor pattern (hub and spoke): the coordinator owns no data tools, only 'ask_<specialist>' tools.

Each specialist is wrapped as a tool (the 'agents as tools' pattern from the supervisor lab).
The user talks only to the supervisor, workers never talk to each other, workers report back.
The supervisor keeps the conversation memory; specialists are stateless, so the supervisor
must write complete requests for them.
"""
from src.agents import prompts as P
from src.agents.factory import build_specialists, get_llm
from src.agents.runner import Team, Trace, run_workflow

TOOL_NAMES = {
    P.ANALYST: ("ask_data_analyst",
                "Ask the data analyst for numbers from the sales data (totals, rankings, comparisons, trends, counts). "
                "Write the request in English and include metric, groups and exact values."),
    P.KNOWLEDGE: ("ask_knowledge_expert",
                  "Ask the knowledge expert about definitions, KPI formulas, business rules, fiscal calendar, "
                  "data limits or ticket policy. Write the request in English."),
    P.VIZ: ("ask_viz_expert",
            "Ask the visualization expert to create a chart. Say the chart kind, the grouping column and the metric."),
    P.TICKETS: ("ask_ticket_desk",
                "Ask the ticket desk to create a ticket (give title, description and priority), check a ticket "
                "status by id, or list tickets."),
}


def _delegate_tool(agent, trace: Trace):
    from llama_index.core.agent.workflow import AgentWorkflow
    from llama_index.core.tools import FunctionTool

    tool_name, description = TOOL_NAMES[agent.name]
    inner = AgentWorkflow(agents=[agent], root_agent=agent.name, timeout=600)

    async def delegate(request: str) -> str:
        return await run_workflow(inner, request, ctx=None, trace=trace, agent_label=agent.name)

    return FunctionTool.from_defaults(async_fn=delegate, name=tool_name, description=description)


def build_supervisor(llm=None) -> Team:
    from llama_index.core.agent.workflow import AgentWorkflow, FunctionAgent

    llm = llm or get_llm()
    trace = Trace()
    specialists = build_specialists(llm, swarm=False)
    tools = [_delegate_tool(agent, trace) for agent in specialists.values()]
    supervisor = FunctionAgent(name="supervisor", description="Coordinator that delegates to specialists",
                               system_prompt=P.supervisor_prompt(), tools=tools, llm=llm)
    workflow = AgentWorkflow(agents=[supervisor], root_agent="supervisor", timeout=600)
    return Team("supervisor", workflow, trace)
