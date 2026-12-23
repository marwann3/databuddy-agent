# DataBuddy App: a Multi-Agent Data Analyst (LlamaIndex + Streamlit)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/marwann3/databuddy-agent/blob/main/databuddy-app/databuddy_multi_agent.ipynb)

A team of agents that answers questions about a sales CSV by **calling tools instead of guessing numbers**. It combines the three stages of the repository (LlamaIndex agent, supervisor, swarm) into one project with **RAG**, **ticket management** and three ways to organise the agents: **single agent**, **supervisor** and **swarm**, compared with an automatic **evaluation**. Built with **LlamaIndex** `AgentWorkflow`, **Chroma** and an open-weight LLM (`gpt-oss-120b`) served by the **Groq** free tier.

## Key Features

- **Multi-Agent Systems:** four specialists (data analyst, knowledge expert, visualization expert, ticket desk) collaborate.
- **Supervisor Pattern:** one coordinator delegates to specialists exposed as tools and writes the final answer.
- **Swarm Pattern:** peers hand off to each other directly and the active agent is remembered across turns.
- **RAG:** a knowledge base (data dictionary, KPI definitions, fiscal calendar, data limits) retrieved from Chroma.
- **Ticket Management:** creates data request tickets in a conversation and checks their status.
- **Streamlit app:** chat UI with a live view of tools, handoffs and tickets.
- **Evaluation:** retrieval hit rate and a deterministic single vs supervisor vs swarm comparison.

## 1. Use case

**Problem:** business users have sales data in a CSV but cannot write pandas or SQL. They ask in plain language: *"Which region earns the most?"*, *"Plot revenue by category"*, *"What is our official definition of top performer?"*, *"Open a ticket so the data team adds a cost column."*

**Why a team?**
- One agent with many tools and one long prompt picks the wrong tool more often and mixes the rules of different jobs.
- Specialists with a small toolset and a focused prompt are easier to get right, test and replace.
- The price is more LLM calls, so the project **measures** accuracy and cost for all three designs.
- A plain LLM would hallucinate numbers and a fixed script only answers the questions it was coded for.

## 2. LLM and provider

| Choice | Value |
|---|---|
| Model | `openai/gpt-oss-120b` |
| Provider | Groq (free tier, OpenAI-compatible API) |
| Agent loop | Native function calling (`FunctionAgent`) |
| Temperature | 0.1, `reasoning_effort="low"` |

**Why:** DataBuddy v1 used `llama-3.3-70b-versatile`, but Groq shut it down for free and developer keys on 16 August 2026 and recommends `openai/gpt-oss-120b` (or `qwen/qwen3.6-27b`) instead. gpt-oss-120b is open-weight and supports tool calling, so the design did not change. Set `GROQ_MODEL` to try another model from Groq's model list. On the free tier you may see HTTP 429 (rate limit): the client retries, and the evaluation pauses between questions.

## 3. Agents and tools

| Agent | Tools | Job |
|---|---|---|
| `data_analyst` | `describe_dataset`, `column_summary`, `aggregate`, `filter_rows`, `compare_groups` | numbers from the CSV |
| `knowledge_expert` | `search_knowledge_base` | definitions, KPIs, rules, data limits (RAG) |
| `viz_expert` | `describe_dataset`, `plot_chart` | bar, line and pie charts |
| `ticket_desk` | `create_ticket`, `get_ticket_status`, `list_tickets` | data requests |

**Design decisions**
- **Few, focused tools** per agent, so the model picks the right one easily.
- **Docstrings are written for the model.** LlamaIndex uses the function name, type hints and docstring as the tool schema.
- **Tools never crash.** On bad input they return an error that lists the valid options, so the agent can correct itself.
- **No arbitrary code execution.** The agent cannot run free-form Python.
- **Schema in the prompt.** Column names and allowed values are injected, which removes guessing and saves a tool call.
- **Derived columns** `month` and `quarter` make trends possible with the same `aggregate` tool.

## 4. The three systems

```
 Single agent             Supervisor (hub and spoke)              Swarm (peers)
 user -> 1 agent          user -> supervisor                      user -> active agent
         10 tools                  | ask_<specialist> tools               | handoff tool (no boss)
                           analyst, knowledge, viz, tickets       analyst <-> knowledge <-> viz <-> tickets
                           (always report back)                   (active agent kept in the Context)
```

| | Single agent | Supervisor | Swarm |
|---|---|---|---|
| Who decides the next step | the agent | the coordinator | each agent |
| Who answers the user | the agent | the supervisor | the agent that finished the job |
| Memory | `Context` | `Context` held by the supervisor (specialists are stateless) | `Context` incl. the active agent |
| Typical risk | wrong tool as tools grow | extra LLM call per step, answers get rewritten | handoff loops (ping-pong) |

- **Supervisor:** each specialist is wrapped as a tool (`ask_data_analyst`, ...). The supervisor must write complete requests because the specialists cannot see the conversation. It also runs the **conversational ticket flow**: it asks for the missing title, description or priority before creating a ticket.
- **Swarm:** `can_handoff_to` gives each agent minimal exits, and the prompts say *hand off at most once per teammate*. `AgentWorkflow` keeps the active agent in the `Context`, so the next message starts where the last one ended.

## 5. RAG

`knowledge_base/raw/` has 8 short documents: data dictionary, KPI definitions (what *top performer* means), business rules (fiscal year starts 1 July), product catalog, **data limits** (what the CSV cannot answer), reporting guidelines, ticket process and glossary.

Pipeline: **load** (`SimpleDirectoryReader`) -> **chunk** (`SentenceSplitter`) -> **embed** (`BAAI/bge-small-en-v1.5`, local) -> **store** (persistent Chroma) -> **retrieve** (`search_knowledge_base`, top 3 passages with their source file). A retriever tool is used instead of a query engine tool: no extra LLM call, and the agent cites the source file.

## 6. Ticket management

When the data cannot answer (for example profit needs cost data) the team explains why and offers a **data request ticket**. Ticket ids look like `DB-0001`, statuses are `open`, `in_progress`, `resolved`, priorities `low`, `medium`, `high` with target times of 10, 5 and 2 working days. Tickets are stored in `tickets/tickets.json`.

## 7. System prompts

One focused prompt per specialist (see `src/agents/prompts.py`). Main ideas: never invent numbers, use exact column names, retry on tool errors, say clearly when the data cannot answer, answer short with the direct answer first. The swarm adds handoff rules, the supervisor adds delegation and ticket-conversation rules.

## 8. Evaluation

```bash
python main.py --eval --quick      # 9 cases x 3 systems (about 5 to 10 minutes on the free tier)
python main.py --eval              # all 17 cases
```

- **Retrieval hit@3:** for 10 questions, is the right document among the top 3 passages? (no LLM needed)
- **End-to-end:** ground truth is computed from the CSV with pandas. A case passes when the answer contains the expected values, forbidden claims are absent (no invented profit margin), files and tickets really exist, and a conversational ticket is not created before the details are known.
- **Metrics per system:** accuracy, right-tool rate, seconds and LLM calls per case. Output: `evaluation/results.csv` and `evaluation/comparison.png`.

| System | Accuracy | Tool accuracy | Avg LLM calls | Avg seconds |
|---|---|---|---|---|
| Single | 100% (9/9) | 100% | 2.3 | 8.4 |
| Supervisor | 100% (9/9) | 100% | 4.6 | 22.4 |
| Swarm | 77.8% (7/9) | 100% | 3.1 | 14.7 |

Quick set (9 cases), `openai/gpt-oss-120b` on Groq, one run per system (22 and 23 December 2026). Retrieval hit@3 was 100% on 10 questions.

![Comparison of the three systems](evaluation/comparison.png)

**What failed (swarm)**
- `g1_no_profit_data`: asked for a ticket priority without first saying that the data has no cost or profit information.
- `f1_memory`: answered that Upper Egypt has the lowest revenue. The lowest is Delta (1,767,650), so the model misreported the result although the right tool was used.

**Takeaway:** on this small task the single agent was as accurate as the supervisor with half the LLM calls. LLM answers vary between runs and nine cases is a small sample, so these numbers are not a general ranking of the patterns. Seconds include waiting caused by the free tier, so compare LLM calls first.

## Run it in Google Colab

1. Click the **Open in Colab** badge (or upload `databuddy_multi_agent.ipynb`).
2. Get a free API key at [console.groq.com/keys](https://console.groq.com/keys), then in Colab: key icon on the left (**Secrets**), new secret named `GROQ_API_KEY`, turn on *Notebook access*.
3. **Runtime -> Run all.** The notebook writes the whole project as files with `%%writefile`, so it needs no upload.

The key is read from Colab Secrets and is never stored in the notebook.

## Run the Streamlit app

```bash
pip install -r requirements.txt
streamlit run app.py
```
Paste your Groq key in the sidebar (or set `GROQ_API_KEY`). Pick **supervisor**, **swarm** or **single**, click an example or type a question. Each answer has a *How the team worked* panel (LLM calls, tools, handoffs), charts are shown inline and the sidebar lists the tickets. The first question builds the knowledge base index, so it takes longer.

## Run it locally (command line)

```bash
pip install -r requirements.txt
cp .env.example .env          # add your GROQ_API_KEY
python main.py --ingest       # build the knowledge base index (first run downloads the embedding model)
python main.py --mode supervisor
pytest -q                     # offline tests, no API key needed
```

## Example questions

- Which region has the highest total revenue? *(analyst)*
- Compare total revenue of Cairo and Delta. *(analyst)*
- When does our fiscal year start? *(knowledge)*
- Which region is our top performer by the official definition, and how much more does it make than Delta? *(knowledge + analyst)*
- Show me the monthly revenue trend as a line chart. *(viz)*
- What is the profit margin of laptops? *(data cannot answer, offers a ticket)*
- Open a ticket for the data team: we need customer counts per region. *(asks for the priority, then creates it)*
- What is the status of ticket DB-0001? *(ticket desk)*

## Project structure

```
├── knowledge_base/raw/      8 business documents
├── evaluation/              results.csv and comparison.png (generated)
├── src/
│   ├── config.py            paths, model name, API key loading
│   ├── data/                synthetic sales dataset (240 rows, generated)
│   ├── tools/               data_tools.py, ticket_tools.py
│   ├── ingestion/           documents -> chunks -> embeddings -> Chroma
│   ├── retrieval/           search_knowledge_base
│   ├── agents/              prompts, specialists, single, supervisor, swarm, runner
│   └── evaluation/          test cases with ground truth, scoring, comparison
├── tests/                   offline tests (tools, tickets, scoring, trace)
├── scripts/build_notebook.py   regenerates the notebook from the files above
├── app.py                   Streamlit chat app
├── databuddy_multi_agent.ipynb
├── main.py
├── requirements.txt
└── README.md
```

`databuddy_multi_agent.ipynb` is generated from the files in `src/`. Edit the files, then run `python scripts/build_notebook.py` so both stay identical.

## Troubleshooting

- **Model not found:** set `GROQ_MODEL` to a current Groq model that supports tool calling.
- **HTTP 429:** free tier rate limit, wait a minute or raise `--pause`.
- **"Failed to call a function" or a stopped run:** the model produced an invalid tool call. Re-run the question; the result shows the error.
- **Changed a knowledge base document:** run `python main.py --ingest` (or `get_index(rebuild=True)`).
- **Never commit keys.** Use Colab Secrets or `.env` (already in `.gitignore`).
