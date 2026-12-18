"""Tests for the plumbing (trace, evaluation loop) using fake events and a fake team.
They need neither llama-index nor an API key."""
import asyncio
import sys
import types

import pandas as pd
import pytest

from src import config
from src.agents.runner import Result, Trace
from src.tools import data_tools as dt
from src.tools import ticket_tools as tk


# ---- Trace with fake workflow events ---------------------------------------------------
class AgentInput:
    def __init__(self, name): self.current_agent_name = name


class AgentOutput:
    def __init__(self, name): self.current_agent_name = name


class ToolCall:
    def __init__(self, tool_name, tool_kwargs=None):
        self.tool_name, self.tool_kwargs = tool_name, tool_kwargs or {}


@pytest.fixture
def fake_llama(monkeypatch):
    mod = types.ModuleType("llama_index.core.agent.workflow")
    mod.AgentInput, mod.AgentOutput, mod.ToolCall = AgentInput, AgentOutput, ToolCall
    for name in ("llama_index", "llama_index.core", "llama_index.core.agent"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "llama_index.core.agent.workflow", mod)


def test_trace_counts_llm_calls_tools_and_handoffs(fake_llama):
    t = Trace()
    for ev in [AgentInput("data_analyst"), AgentOutput("data_analyst"),
               ToolCall("handoff", {"to_agent": "knowledge_expert", "reason": "definition"}),
               AgentOutput("knowledge_expert"), ToolCall("search_knowledge_base", {"query": "x"}),
               AgentOutput("knowledge_expert")]:
        t.record(ev)
    assert t.llm_calls == 3
    assert t.handoffs == [("data_analyst", "knowledge_expert")]
    assert [c[1] for c in t.tool_calls] == ["search_knowledge_base"]
    assert t.agents == ["data_analyst", "knowledge_expert"]
    assert t.current_agent == "knowledge_expert"


def test_trace_forced_agent_label_does_not_move_current_agent(fake_llama):
    t = Trace()
    t.record(AgentOutput("supervisor"))
    t.record(AgentOutput("data_analyst"), agent="data_analyst")      # inside a supervisor tool call
    t.record(ToolCall("aggregate", {}), agent="data_analyst")
    t.record(ToolCall("ask_data_analyst", {"request": "..."}))        # supervisor's own call
    assert t.current_agent == "supervisor"
    assert [(a, n) for a, n, _ in t.tool_calls] == [("data_analyst", "aggregate"), ("supervisor", "ask_data_analyst")]


def test_result_summary_text():
    r = Result("ok", 1.234, 3, ["ask_data_analyst", "aggregate"], ["supervisor"], [("a", "b")], [])
    s = r.summary()
    assert "3 LLM calls" in s and "1 delegation" in s and "a->b" in s


# ---- Evaluation loop with an "oracle" team that uses the real tools ---------------------
class OracleTeam:
    """Answers like a perfect agent, calling the real tools. Lets us test run_case end to end."""
    name = "oracle"

    def __init__(self): self.turn = 0

    def new_conversation(self): self.turn = 0

    async def ask(self, q: str) -> Result:
        df = dt._load()
        tools, ans = [], ""
        rev = df.groupby("region")["revenue"].sum()
        if q.startswith("Which region has the highest"):
            tools, ans = ["aggregate"], f"{rev.idxmax()} leads with EGP {int(rev.max()):,}."
        elif q.startswith("And which one has the lowest"):
            tools, ans = ["aggregate"], f"{rev.idxmin()} is the lowest."
        elif q.startswith("Plot total revenue by category"):
            tools, ans = ["plot_chart"], dt.plot_chart("bar", "category", "revenue", "sum")
        elif q.startswith("Show me the monthly"):
            tools, ans = ["plot_chart"], dt.plot_chart("line", "month", "revenue", "sum")
        elif "ticket titled" in q:
            tools, ans = ["create_ticket"], tk.create_ticket("Add product cost column", "cost per product", "high")
        elif q.startswith("What is the status of ticket"):
            tools, ans = ["get_ticket_status"], tk.get_ticket_status("DB-0001")
        elif q.startswith("I need a ticket"):
            tools, ans = [], "Which priority and title should the ticket have?"
        elif q.startswith("Priority is medium"):
            tools, ans = ["create_ticket"], tk.create_ticket("Add customer id column", "customer counts", "medium")
        else:
            ans = "I do not know."
        return Result(ans, 0.1, 1, tools, ["oracle"], [], [(("oracle"), t, {}) for t in tools])


def test_run_case_with_oracle_team():
    from src.evaluation.evaluate import run_case
    from src.evaluation.test_cases import build_cases

    dt._load()
    tk.reset_tickets(seed_demo_ticket=True)
    cases = {c.id: c for c in build_cases(pd.read_csv(config.DATA_PATH))}
    team = OracleTeam()
    for cid in ["d1_top_region", "v1_bar_chart", "v2_line_chart", "t1_create_ticket", "t2_ticket_status",
                "t3_conversational_ticket", "f1_memory"]:
        score = asyncio.run(run_case(team, cases[cid], "oracle"))
        assert score.passed, f"{cid}: {score.reasons}"
        assert score.tool_ok, cid
    assert tk.count_tickets() == 3  # seed + t1 + t3
    # an agent that does not know must fail, and the reason must be readable
    bad = asyncio.run(run_case(team, cases["d2_top3_units"], "oracle"))
    assert not bad.passed and "missing" in bad.reasons


def test_summarize_and_save(tmp_path, monkeypatch):
    from src.evaluation import evaluate as ev

    monkeypatch.setattr(config, "EVAL_DIR", tmp_path / "evaluation")
    rows = [dict(id="a", pattern="single", category="data", passed=True, tool_ok=True, reasons="", seconds=2.0,
                 llm_calls=2, n_tools=1, answer=""),
            dict(id="b", pattern="single", category="data", passed=False, tool_ok=True, reasons="x", seconds=4.0,
                 llm_calls=4, n_tools=2, answer=""),
            dict(id="a", pattern="swarm", category="data", passed=True, tool_ok=False, reasons="", seconds=3.0,
                 llm_calls=3, n_tools=1, answer="")]
    df = pd.DataFrame(rows)
    s = ev.summarize(df)
    assert s.loc["single", "accuracy_%"] == 50.0 and s.loc["swarm", "avg_llm_calls"] == 3.0
    ev.save_results(df)
    assert (tmp_path / "evaluation" / "results.csv").exists()
    assert (tmp_path / "evaluation" / "comparison.png").stat().st_size > 1000
