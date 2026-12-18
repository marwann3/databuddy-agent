"""Evaluation harness: run the same questions through single / supervisor / swarm and compare.

Scoring is deterministic (no LLM judge): the answer must contain the ground-truth values,
the right tool must be used, files and tickets must really exist.
"""
import asyncio
import re
from dataclasses import asdict, dataclass

import pandas as pd

from src import config
from src.evaluation.test_cases import QUICK_IDS, RETRIEVAL_CASES, build_cases


def normalize(text: str) -> str:
    """Lower-case and remove thousands separators: 1,250,000 / 1 250 000 / 1\u202f250\u202f000 -> 1250000."""
    text = (text or "").lower()
    return re.sub(r"(?<=\d)[,\u202f\u00a0\u2009 ](?=\d{3}(?!\d))", "", text)


def _match(norm: str, pattern: str) -> bool:
    """A plain string is a case-insensitive substring; 're:<regex>' is a regular expression."""
    if pattern.startswith("re:"):
        return re.search(pattern[3:], norm, flags=re.IGNORECASE) is not None
    return pattern.lower() in norm


def _present(norm: str, item) -> bool:
    """`item` is one pattern or a list of alternatives (any of them is enough)."""
    return any(_match(norm, opt) for opt in (item if isinstance(item, list) else [item]))


@dataclass
class CaseScore:
    id: str
    pattern: str
    category: str
    passed: bool
    tool_ok: bool
    reasons: str
    seconds: float
    llm_calls: int
    n_tools: int
    answer: str


def score_case(case, answer: str, tools: list, ticket_delta: int, ticket_delta_first_turn: int,
               file_exists, error: str = "") -> tuple:
    """Return (passed, tool_ok, reasons). Pure function, easy to unit test."""
    reasons = []
    norm = normalize(answer)
    if error:
        reasons.append(f"error: {error[:80]}")
    for item in case.contains_all:
        if not _present(norm, item):
            reasons.append(f"missing {item if not isinstance(item, list) else item[:2]}")
    for bad in case.contains_none:
        if _match(norm, bad):
            reasons.append(f"should not contain '{bad}'")
    if case.file and not file_exists:
        reasons.append(f"file not created: {case.file}")
    if case.ticket_delta is not None and ticket_delta != case.ticket_delta:
        reasons.append(f"tickets created {ticket_delta}, expected {case.ticket_delta}")
    if case.ask_first and ticket_delta_first_turn != 0:
        reasons.append("created the ticket without asking for the missing details")
    tool_ok = all(t in tools for t in case.tools_all) and (not case.tools_any or any(t in tools for t in case.tools_any))
    return (not reasons), tool_ok, "; ".join(reasons)


async def run_case(team, case, pattern: str) -> CaseScore:
    from src.tools.ticket_tools import count_tickets

    if case.file:
        (config.ROOT / case.file).unlink(missing_ok=True)
    team.new_conversation()
    before, results, first_delta = count_tickets(), [], 0
    for i, question in enumerate(case.turns):
        results.append(await team.ask(question))
        if i == 0:
            first_delta = count_tickets() - before
    delta = count_tickets() - before
    last = results[-1]
    tools = [t for r in results for t in r.tools]
    error = next((r.error for r in results if r.error), "")
    file_ok = (config.ROOT / case.file).exists() if case.file else None
    passed, tool_ok, reasons = score_case(case, last.answer, tools, delta, first_delta, file_ok, error)
    return CaseScore(case.id, pattern, case.category, passed, tool_ok, reasons,
                     round(sum(r.seconds for r in results), 1), sum(r.llm_calls for r in results),
                     len(tools), last.answer.replace("\n", " ")[:300])


async def run_evaluation(modes=("single", "supervisor", "swarm"), quick: bool = True,
                         pause: float = 2.0, verbose: bool = True) -> pd.DataFrame:
    """Run the cases for each mode. `pause` seconds between questions helps the free tier rate limit."""
    from src.agents.teams import build_team
    from src.tools import data_tools, ticket_tools

    df = pd.read_csv(config.DATA_PATH)
    cases = [c for c in build_cases(df) if not quick or c.id in QUICK_IDS]
    rows = []
    for mode in modes:
        team = build_team(mode)
        ticket_tools.reset_tickets(seed_demo_ticket=True)  # DB-0001 exists, new tickets start at DB-0002
        data_tools.reload_data()
        for case in cases:
            score = await run_case(team, case, mode)
            rows.append(asdict(score))
            if verbose:
                mark = "PASS" if score.passed else "FAIL"
                print(f"[{mode:10}] {mark} {case.id:26} {score.seconds:5.1f}s {score.llm_calls:2} LLM calls  {score.reasons}")
            await asyncio.sleep(pause)
    return pd.DataFrame(rows)


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    """One row per pattern: accuracy, tool accuracy, latency and cost proxies."""
    g = results.groupby("pattern", sort=False)
    return pd.DataFrame({
        "cases": g.size(),
        "accuracy_%": (g["passed"].mean() * 100).round(1),
        "tool_accuracy_%": (g["tool_ok"].mean() * 100).round(1),
        "avg_seconds": g["seconds"].mean().round(1),
        "avg_llm_calls": g["llm_calls"].mean().round(1),
        "avg_tool_calls": g["n_tools"].mean().round(1),
    })


def save_results(results: pd.DataFrame) -> None:
    """Write evaluation/results.csv and a comparison chart."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    config.EVAL_DIR.mkdir(exist_ok=True)
    results.to_csv(config.EVAL_DIR / "results.csv", index=False)
    s = summarize(results)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, col, title in zip(axes, ["accuracy_%", "avg_llm_calls", "avg_seconds"],
                              ["Accuracy (%)", "LLM calls per case", "Seconds per case"]):
        s[col].plot(kind="bar", ax=ax, color=["#4c78a8", "#f58518", "#54a24b"][: len(s)])
        ax.set_title(title)
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=0)
    fig.tight_layout()
    fig.savefig(config.EVAL_DIR / "comparison.png", dpi=120)
    plt.close(fig)


def evaluate_retrieval(k: int = 3) -> pd.DataFrame:
    """RAG quality without any LLM: hit@k per query (needs only the embedding model)."""
    from src.retrieval.knowledge import retrieve_sources

    rows = []
    for query, expected in RETRIEVAL_CASES:
        got = retrieve_sources(query, k)
        rows.append({"query": query, "expected": expected, "retrieved": got, "hit": expected in got})
    out = pd.DataFrame(rows)
    out.attrs["hit_rate"] = out["hit"].mean()
    return out
