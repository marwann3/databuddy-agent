"""Generate databuddy_multi_agent.ipynb from the repo files.

Every module becomes a `%%writefile` cell, so the notebook and the GitHub repo always contain
exactly the same code (single source of truth). Run: python scripts/build_notebook.py
"""
import json
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
cells = []


def md(text: str) -> None:
    cells.append({"cell_type": "markdown", "id": uuid.uuid4().hex[:8], "metadata": {},
                  "source": text.strip("\n").splitlines(keepends=True)})


def code(text: str) -> None:
    cells.append({"cell_type": "code", "id": uuid.uuid4().hex[:8], "metadata": {},
                  "execution_count": None, "outputs": [],
                  "source": text.strip("\n").splitlines(keepends=True)})


def writefile(rel: str) -> None:
    body = (ROOT / rel).read_text(encoding="utf-8").rstrip("\n")
    code(f"%%writefile {rel}\n{body}")


# ----------------------------------------------------------------------------------------
md("""
# DataBuddy Team: a multi-agent data analyst with LlamaIndex

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/marwann3/databuddy-agent/blob/main/databuddy-app/databuddy_multi_agent.ipynb)

DataBuddy v1 was **one agent with five data tools**. This notebook grows it into a **team**: the same use case
(business users asking questions about a sales CSV), now with **RAG**, **ticket management**, a **supervisor** version,
a **swarm** version and an **evaluation** that compares them with the single agent.

```
 Single agent                Supervisor (hub and spoke)            Swarm (peers)
 user -> 1 agent             user -> supervisor                    user -> active agent
         10 tools                     | ask_...                            | handoff (no boss)
                              analyst, knowledge, viz, ticket      analyst <-> knowledge <-> viz <-> ticket
                              (always report back)                  (the active agent is remembered)
```

**What is new compared with v1**

| Part | v1 | v2 (this notebook) |
|---|---|---|
| Agents | 1 | 4 specialists + 3 ways to organise them |
| Knowledge | none | RAG over a data dictionary and business glossary (Chroma) |
| Actions | read the data | also create and check data request tickets |
| Memory | `Context` | `Context` + conversational ticket creation + active agent in the swarm |
| Quality | by eye | automatic evaluation: retrieval hit rate and single vs supervisor vs swarm |

**Run in Google Colab:** add your free Groq key under **Secrets** (key icon on the left) as `GROQ_API_KEY`, enable *Notebook access*, then **Runtime -> Run all**.
The key is read from Secrets and is never written in the notebook.
""")

md("""
## 1. Use case

**Problem:** business users have sales data in a CSV but cannot write pandas or SQL. They ask in plain language:
*"Which region earns the most?"*, *"Plot revenue by category"*, and now also *"What is our official definition of top performer?"*
or *"Open a ticket so the data team adds a cost column"*.

**Why a team and not one agent?** One agent with 10 tools and one long prompt picks the wrong tool more often, mixes rules from different jobs and is hard to test.
Specialists with a small toolset and a focused prompt are easier to get right, test and replace.
The price is more LLM calls, so we **measure** both accuracy and cost in section 7.

| Specialist | Tools | Job |
|---|---|---|
| `data_analyst` | `describe_dataset`, `column_summary`, `aggregate`, `filter_rows`, `compare_groups` | numbers from the CSV |
| `knowledge_expert` | `search_knowledge_base` (RAG) | definitions, KPI formulas, business rules, data limits |
| `viz_expert` | `describe_dataset`, `plot_chart` | charts |
| `ticket_desk` | `create_ticket`, `get_ticket_status`, `list_tickets` | data requests when the data cannot answer |
""")

md("""
## 2. LLM and provider

| Choice | Value |
|---|---|
| Model | `openai/gpt-oss-120b` (open-weight, OpenAI) |
| Provider | Groq free tier (OpenAI-compatible API) |
| Agent loop | Native function calling (`FunctionAgent`) |
| Temperature | 0.1, `reasoning_effort="low"` |

**Why this model:** v1 used `llama-3.3-70b-versatile`, but Groq **shut it down for free and developer keys on 16 August 2026** and recommends `openai/gpt-oss-120b` (or `qwen/qwen3.6-27b`) as the replacement.
`gpt-oss-120b` supports tool calling, so the design does not change. To try another model set `os.environ["GROQ_MODEL"]` before running the agent cells.

**Free tier note:** a team makes several LLM calls per question. If you see HTTP 429 (rate limit) the client retries automatically; the evaluation also waits a little between questions.
""")

code("""
%pip install -q "llama-index-core>=0.14.25,<0.15" llama-index-llms-openai-like \\
    "llama-index-embeddings-huggingface>=0.8,<0.9" "llama-index-vector-stores-chroma>=0.6,<0.7" \\
    chromadb pandas numpy matplotlib python-dotenv
""")

md("""
### Setup: Groq API key
Get a free key at console.groq.com/keys and store it in Colab **Secrets** as `GROQ_API_KEY`. Outside Colab the cell falls back to an environment variable or a hidden prompt.
""")

code("""
import os, getpass

try:
    from google.colab import userdata
    os.environ["GROQ_API_KEY"] = userdata.get("GROQ_API_KEY")
except Exception:
    if not os.getenv("GROQ_API_KEY"):
        os.environ["GROQ_API_KEY"] = getpass.getpass("Groq API key: ")

print("GROQ_API_KEY set:", bool(os.getenv("GROQ_API_KEY")))
""")

md("""
## 3. Project structure

The cells below create the project **as files** with `%%writefile`, so this notebook and the GitHub repository contain exactly the same code.

```
databuddy-multi-agent/
├── knowledge_base/raw/      8 business documents (data dictionary, KPIs, rules, ...)
├── evaluation/              results.csv and comparison.png after the evaluation
├── src/
│   ├── config.py            paths, model name, API key loading
│   ├── data/                synthetic sales dataset (240 rows)
│   ├── tools/               data_tools.py, ticket_tools.py
│   ├── ingestion/           documents -> chunks -> embeddings -> Chroma
│   ├── retrieval/           search_knowledge_base tool
│   ├── agents/              prompts, specialists, single, supervisor, swarm, runner
│   └── evaluation/          test cases with ground truth, scoring, comparison
├── main.py                  command line chat and evaluation
├── requirements.txt
└── README.md
```
""")

code("""
import os

for d in ["knowledge_base/raw", "evaluation", "data", "outputs", "tickets",
          "src/data", "src/tools", "src/ingestion", "src/retrieval", "src/agents", "src/evaluation"]:
    os.makedirs(d, exist_ok=True)
for pkg in ["src", "src/data", "src/tools", "src/ingestion", "src/retrieval", "src/agents", "src/evaluation"]:
    open(f"{pkg}/__init__.py", "a").close()
print("folders ready")
""")

md("""
## 4. Data and tools

**Configuration.** Paths, the model name and the key loader live in one place.
""")
writefile("src/config.py")

md("""
**Dataset.** The same 240-row synthetic sales table as v1 (generated, nothing to upload).
""")
writefile("src/data/sample_data.py")

md("""
**Data tools.** Same rules as v1: few focused tools, docstrings written for the model, tools never crash (errors list the valid options), no arbitrary code.
New in v2:
- `compare_groups`: two groups side by side (for example Cairo vs Delta) with the difference.
- Derived columns `month` and `quarter`, so trends need no extra tool: `aggregate(group_by='month', order='group')`.
- `aggregate(order=...)` for lowest-first and chronological order, and text filters ignore upper/lower case.
- `schema_brief()` puts the column names and allowed values into the prompts, which saves a `describe_dataset` call.
""")
writefile("src/tools/data_tools.py")

md("""
**Ticket tools.** When the data cannot answer (for example profit needs cost data) the team can open a **data request ticket**.
Tickets live in a small JSON file. `update_ticket_status` is a helper for the demo and is **not** given to any agent.
""")
writefile("src/tools/ticket_tools.py")

md("""
### Quick test of the tools (no LLM needed)
""")
code("""
import importlib, sys
importlib.invalidate_caches()
for name in [m for m in sys.modules if m == "src" or m.startswith("src.")]:
    del sys.modules[name]          # fresh imports if you re-run the writefile cells

from src.tools import data_tools as dt, ticket_tools as tk

print(dt.aggregate("region", "revenue", "sum")); print()
print(dt.compare_groups("region", "Cairo", "Delta", "revenue")); print()
print(dt.aggregate("regionn", "revenue")); print()       # wrong name on purpose: the error lists valid columns
print(dt.aggregate("month", "revenue", "sum", order="group", top_n=3)); print()
tk.reset_tickets()
print(tk.create_ticket("Add cost column", "Finance needs unit cost per product", "high"))
print(tk.get_ticket_status("DB-0001"))
tk.reset_tickets()
""")

md("""
## 5. Knowledge base and RAG

Eight short documents hold what the CSV cannot say by itself: column meanings, KPI formulas (what *top performer* means), the fiscal calendar (starts 1 July),
the product catalog, **what the data cannot answer**, reporting guidelines and the ticket process.
RAG pipeline: **load -> chunk -> embed -> store (Chroma) -> retrieve**.
""")

kb_files = sorted((ROOT / "knowledge_base" / "raw").glob("*.md"))
kb = {f.name: f.read_text(encoding="utf-8").strip() for f in kb_files}
assert not any('"""' in t for t in kb.values())
kb_src = "KB = {\n" + "".join(f'    "{name}": """\n{text}\n""",\n' for name, text in kb.items()) + "}\n\n"
kb_src += ('import os\nfor name, text in KB.items():\n'
           '    with open(os.path.join("knowledge_base", "raw", name), "w", encoding="utf-8") as f:\n'
           '        f.write(text.strip() + "\\n")\n'
           'print(len(KB), "knowledge base documents written")')
code(kb_src)

md("""
**Ingestion.** Markdown files are chunked with `SentenceSplitter`, embedded with `BAAI/bge-small-en-v1.5` (runs locally, no key) and stored in a persistent Chroma collection.
The first run embeds the documents, later runs only reconnect. Pass `rebuild=True` after editing the documents.
""")
writefile("src/ingestion/ingest.py")

md("""
**Retrieval.** `search_knowledge_base` is a plain function tool that returns the top 3 passages **with their source file**.
We use a retriever tool instead of a query engine tool on purpose: it makes no extra LLM call (cheaper on the free tier) and the agent writes the answer itself, citing the file.
""")
writefile("src/retrieval/knowledge.py")

code("""
from src.retrieval.knowledge import search_knowledge_base

print(search_knowledge_base("When does the fiscal year start?"))
""")

md("""
## 6. Agents

### 6.1 Prompts
Every specialist has a focused prompt. The dataset schema is injected, so nobody guesses column names. The swarm adds **handoff rules** with minimal exits to prevent ping-pong loops.
The supervisor prompt says the specialists have **no memory**, so it must write complete requests.
""")
writefile("src/agents/prompts.py")

md("""
### 6.2 Runner and trace
`Trace` listens to the workflow events (`AgentOutput`, `ToolCall`) and records **which agent spoke, which tools ran, how many LLM calls were made and which handoffs happened**.
`Team` wraps a workflow with its conversation `Context` (memory) and returns a `Result`.
""")
writefile("src/agents/runner.py")

md("""
### 6.3 LLM and the four specialists
`FunctionAgent` is used because Groq supports native function calling. With `swarm=True` each specialist gets `can_handoff_to`.
""")
writefile("src/agents/factory.py")

md("""
### 6.4 System 1: single agent (baseline)
One agent that owns all 10 tools. This is what we compare against.
""")
writefile("src/agents/single.py")

md("""
### 6.5 System 2: supervisor (hub and spoke)
The supervisor owns **no data tools**, only `ask_<specialist>` tools. Each specialist is wrapped as a tool (*agents as tools*): the user talks only to the supervisor,
specialists never talk to each other, and they always report back. The supervisor keeps the conversation memory, so it also runs the **conversational ticket flow**:
it asks for the missing title, description or priority before calling `ask_ticket_desk`.
""")
writefile("src/agents/supervisor.py")

md("""
### 6.6 System 3: swarm (peers)
No coordinator. Each specialist has the built-in `handoff` tool for its teammates. `AgentWorkflow` stores the **active agent** in the `Context`:
with the same context, the next message starts at the agent that spoke last (no router LLM needed).
""")
writefile("src/agents/swarm.py")
writefile("src/agents/teams.py")

code("""
import importlib, sys
importlib.invalidate_caches()
from src.agents.teams import build_team
from src.tools import ticket_tools as tk, data_tools as dt


def show(question, result):
    print("USER:", question)
    print("ANSWER:", result.answer)
    print(f"[{result.summary()}]")
    for agent, tool, kwargs in result.tool_calls:
        print(f"   {agent:17} -> {tool}({kwargs})")
    print()

print("ready")
""")

md("""
## 7. Try the three systems

If a call fails because the model is gone, set `os.environ["GROQ_MODEL"]` (see section 2) and re-run. HTTP 429 means the free tier rate limit: wait a minute.

### 7.1 Single agent
""")
code("""
single = build_team("single")
for q in ["Which region has the highest total revenue?", "When does our fiscal year start?"]:
    show(q, await single.ask(q))
""")

md("""
### 7.2 Supervisor: a question that needs two specialists
*Top performer by the official definition* needs the **knowledge expert** (the definition: highest total revenue, not units) and the **data analyst** (the numbers).
Read the trace: the `ask_...` calls are delegations, the indented tool calls belong to the specialists.
""")
code("""
supervisor = build_team("supervisor")
q = "Which region is our top performer by the official definition, and how much more revenue does it make than Delta?"
show(q, await supervisor.ask(q))
""")

md("""
### 7.3 Swarm: the active agent is remembered
Watch `agents` and `handoffs` in the summary line. The second message starts at the agent that spoke last, with no router LLM in between.
""")
code("""
swarm = build_team("swarm")
for q in ["Which region is our top performer by the official definition?",
          "Plot revenue by region as a pie chart.",
          "Thanks! And which region has the lowest revenue?"]:
    r = await swarm.ask(q)
    show(q, r)
    print("   agents that spoke:", " -> ".join(r.agents), "| active agent now:", swarm.trace.current_agent, "\\n")
""")

md("""
### 7.4 Conversational ticket creation (supervisor)
The data cannot answer a profit question. The team should say why, offer a ticket, **ask for the missing details**, and only then create it.
Answers vary a little between runs.
""")
code("""
tk.reset_tickets(seed_demo_ticket=True)       # DB-0001 already exists (in progress)
support = build_team("supervisor")
for q in ["What is the profit margin of laptops?",
          "Yes, please open a ticket for that.",
          "Medium priority, and call it: Add unit cost per product."]:
    show(q, await support.ask(q))

print(tk.list_tickets())
tk.update_ticket_status("DB-0002", "in_progress")          # pretend the data team started
show("What is the status of ticket DB-0002?", await support.ask("What is the status of ticket DB-0002?"))
""")

code("""
from IPython.display import Image, display
import glob
for path in sorted(glob.glob("outputs/*.png")):
    print(path); display(Image(path))
""")

md("""
## 8. Evaluation: single vs supervisor vs swarm

**Retrieval quality (no LLM):** for 10 questions, is the right document among the top 3 passages?

**End-to-end quality:** the same questions go through all three systems. Ground truth is computed from the CSV with pandas, so nothing is hard-coded.
A case **passes** when the answer contains the expected values, forbidden claims are absent (for example no invented profit margin), files and tickets really exist, and a conversational ticket is **not** created before the details are known.
We also record the **right tool used** rate, seconds and LLM calls per case.
""")
writefile("src/evaluation/test_cases.py")
writefile("src/evaluation/evaluate.py")

code("""
import importlib, sys
importlib.invalidate_caches()
from src.evaluation.evaluate import evaluate_retrieval

hits = evaluate_retrieval(k=3)
print(f"Retrieval hit@3: {hits.attrs['hit_rate']:.0%}")
hits
""")

md("""
Run the evaluation. `QUICK = True` uses 9 representative cases (about 5 to 10 minutes on the free tier); set it to `False` for all 17 cases.
""")
code("""
from src.evaluation.evaluate import run_evaluation, summarize, save_results

QUICK = True
results = await run_evaluation(["single", "supervisor", "swarm"], quick=QUICK, pause=3.0)
save_results(results)
summarize(results)
""")

code("""
from IPython.display import Image, display
display(Image("evaluation/comparison.png"))
results[~results["passed"]][["pattern", "id", "reasons"]]      # what failed and why
""")

md("""
### How to read the results
- **accuracy_%**: share of cases that fully passed. **tool_accuracy_%**: the right tool was called.
- **avg_llm_calls** and **avg_seconds** are the cost of the design. The supervisor adds at least one coordinator call per delegation; the swarm skips the coordinator.
- Look at the **failed cases** table: multi-step and ticket cases are where a team should beat a single agent, simple lookups are where the single agent is already enough.
- Small differences are noise. Each case runs once and LLM answers vary, so re-run before drawing conclusions.

| | Single agent | Supervisor | Swarm |
|---|---|---|---|
| Best for | simple, few tools | pipelines that need one place for policy, ordering and a final answer | ongoing conversations with a specialist |
| Cost | fewest calls | most calls (coordinator between every step) | in between |
| Risk | wrong tool as tools grow | the coordinator rewrites answers | handoff loops (ping-pong) |
""")

md("""
## 9. Summary

| Step | What was done |
|---|---|
| 1. Use case | Data analyst team for a sales CSV: numbers, definitions (RAG), charts and data request tickets |
| 2. LLM and provider | `openai/gpt-oss-120b` on Groq free tier (replaces the retired Llama 3.3 70B) |
| 3. Tools | 6 data tools, 3 ticket tools, 1 knowledge search tool, split across 4 specialists |
| 4. System prompts | One focused prompt per specialist, swarm handoff rules, supervisor delegation and ticket conversation rules |
| 5. Implementation | LlamaIndex `FunctionAgent` + `AgentWorkflow` (single, supervisor as agents-as-tools, swarm with `can_handoff_to`), Chroma RAG, `Context` memory |
| 6. Evaluation | Retrieval hit@3 and deterministic end-to-end comparison of the three systems |
""")

nb = {
    "cells": cells,
    "metadata": {
        "colab": {"provenance": [], "toc_visible": True},
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
out = ROOT / "databuddy_multi_agent.ipynb"
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print(f"wrote {out.name}: {len(cells)} cells")
