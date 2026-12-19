"""Run helpers: stream workflow events and record a Trace (who did what, how many LLM calls)."""
import time
from dataclasses import dataclass, field


@dataclass
class Trace:
    """Collects what happened during one question."""
    llm_calls: int = 0
    tool_calls: list = field(default_factory=list)  # (agent, tool_name, kwargs)
    handoffs: list = field(default_factory=list)    # (from_agent, to_agent)
    agents: list = field(default_factory=list)      # agents that spoke, in order
    current_agent: str = ""

    def reset(self) -> None:
        self.llm_calls = 0
        self.tool_calls, self.handoffs, self.agents = [], [], []
        self.current_agent = ""

    def record(self, ev, agent: str = None) -> None:
        """Record one workflow event. `agent` forces the attribution (used for specialists
        that run inside a supervisor tool call)."""
        from llama_index.core.agent.workflow import AgentInput, AgentOutput, ToolCall

        who = agent or getattr(ev, "current_agent_name", None) or self.current_agent
        if isinstance(ev, AgentInput):
            if not agent and who:
                self.current_agent = who
        elif isinstance(ev, AgentOutput):
            self.llm_calls += 1
            if not agent and who:
                self.current_agent = who
            if not self.agents or self.agents[-1] != who:
                self.agents.append(who)
        elif isinstance(ev, ToolCall):
            if ev.tool_name == "handoff":
                self.handoffs.append((who, (ev.tool_kwargs or {}).get("to_agent")))
            else:
                self.tool_calls.append((who, ev.tool_name, ev.tool_kwargs))


async def run_workflow(workflow, message: str, ctx=None, trace: Trace = None, agent_label: str = None,
                       history=None) -> str:
    """Run a workflow, stream its events into the trace, and return the final text.

    `history` is a list of ChatMessage with the earlier turns. It is passed explicitly because the
    memory stored inside the Context was not reliable across runs. The Context is still passed so a
    swarm remembers which agent is active.
    """
    kwargs = {"user_msg": message}
    if ctx is not None:
        kwargs["ctx"] = ctx
    if history:
        kwargs["chat_history"] = list(history)
    handler = workflow.run(**kwargs)
    async for ev in handler.stream_events():
        if trace is not None:
            trace.record(ev, agent=agent_label)
    result = await handler
    return str(result).strip()


@dataclass
class Result:
    answer: str
    seconds: float
    llm_calls: int
    tools: list          # tool names used (handoffs excluded)
    agents: list         # agents that produced an LLM turn
    handoffs: list
    tool_calls: list
    error: str = ""

    def summary(self) -> str:
        delegations = [t for t in self.tools if t.startswith("ask_")]
        parts = [f"{self.seconds:.1f}s", f"{self.llm_calls} LLM calls"]
        if self.tools:
            parts.append("tools: " + ", ".join(self.tools))
        if self.handoffs:
            parts.append("handoffs: " + ", ".join(f"{a}->{b}" for a, b in self.handoffs))
        if delegations:
            parts.append(f"{len(delegations)} delegation(s)")
        if self.error:
            parts.append("ERROR")
        return " | ".join(parts)


class Team:
    """One runnable system (single agent, supervisor team or swarm) with conversation memory."""

    def __init__(self, name: str, workflow, trace: Trace):
        from llama_index.core.workflow import Context

        self.name, self.workflow, self.trace = name, workflow, trace
        self._Context = Context
        self.ctx = Context(workflow)
        self.history = []     # earlier turns as ChatMessage objects

    def new_conversation(self) -> None:
        """Forget the conversation (and, for a swarm, who the active agent is)."""
        self.ctx = self._Context(self.workflow)
        self.history = []

    async def ask(self, question: str) -> Result:
        self.trace.reset()
        start, error, answer = time.perf_counter(), "", ""
        try:
            answer = await run_workflow(self.workflow, question, self.ctx, self.trace, history=self.history)
            from llama_index.core.llms import ChatMessage

            self.history.append(ChatMessage(role="user", content=question))
            self.history.append(ChatMessage(role="assistant", content=answer))
        except Exception as e:  # rate limits, loops (max iterations), network...
            error = f"{type(e).__name__}: {e}"
            answer = f"[stopped because of an error] {error}"
        t = self.trace
        return Result(answer=answer, seconds=time.perf_counter() - start, llm_calls=t.llm_calls,
                      tools=[c[1] for c in t.tool_calls], agents=list(t.agents),
                      handoffs=list(t.handoffs), tool_calls=list(t.tool_calls), error=error)
