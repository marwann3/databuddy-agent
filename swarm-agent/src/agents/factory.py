"""Building blocks shared by the three systems: the LLM and the four specialist agents."""
from src import config
from src.agents import prompts as P
from src.retrieval.knowledge import search_knowledge_base
from src.tools import data_tools, ticket_tools


def get_llm(model: str = None, temperature: float = 0.1, max_tokens: int = 4096):
    """Groq through its OpenAI-compatible API. Native function calling -> FunctionAgent."""
    from llama_index.llms.openai_like import OpenAILike

    model = model or config.get_model_name()
    extra = {}
    if "gpt-oss" in model:
        extra["additional_kwargs"] = {"reasoning_effort": "low"}  # faster, fewer reasoning tokens
    return OpenAILike(
        model=model,
        api_base=config.GROQ_API_BASE,
        api_key=config.ensure_api_key(),
        is_chat_model=True,
        is_function_calling_model=True,
        context_window=131072,
        temperature=temperature,
        max_tokens=max_tokens,  # reasoning tokens count against this limit
        max_retries=6,          # the OpenAI client backs off on HTTP 429 (free tier rate limits)
        timeout=120.0,
        **extra,
    )


def make_tools(functions):
    from llama_index.core.tools import FunctionTool

    return [FunctionTool.from_defaults(fn) for fn in functions]


DESCRIPTIONS = {
    P.ANALYST: "Answers questions with numbers from the sales data: totals, rankings, comparisons, trends, filters.",
    P.KNOWLEDGE: "Explains definitions, KPI formulas, business rules, fiscal calendar, data limits and the ticket process from the knowledge base.",
    P.VIZ: "Creates bar, line and pie charts of the sales data and saves them as PNG files.",
    P.TICKETS: "Creates data request tickets, checks ticket status and lists tickets.",
}


def build_specialists(llm, swarm: bool = False) -> dict:
    """Create the four specialists. With swarm=True each gets handoff rules and can_handoff_to."""
    from llama_index.core.agent.workflow import FunctionAgent

    specs = {
        P.ANALYST: (P.analyst_prompt(), data_tools.ANALYST_TOOLS, [P.KNOWLEDGE, P.VIZ, P.TICKETS]),
        P.KNOWLEDGE: (P.knowledge_prompt(), [search_knowledge_base], [P.ANALYST, P.TICKETS]),
        P.VIZ: (P.viz_prompt(), data_tools.VIZ_TOOLS, [P.ANALYST]),
        P.TICKETS: (P.ticket_prompt(), ticket_tools.TICKET_TOOLS, [P.ANALYST, P.KNOWLEDGE]),
    }
    agents = {}
    for name, (prompt, functions, handoffs) in specs.items():
        kwargs = {}
        if swarm:
            prompt = prompt + P.SWARM_COMMON + P.SWARM_EXTRA[name]
            kwargs["can_handoff_to"] = handoffs  # minimal exits help prevent ping-pong loops
        agents[name] = FunctionAgent(name=name, description=DESCRIPTIONS[name], system_prompt=prompt,
                                     tools=make_tools(functions), llm=llm, **kwargs)
    return agents
