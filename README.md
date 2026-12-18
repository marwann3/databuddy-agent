# DataBuddy: Agentic Data Analyst (LlamaIndex)

A data analyst agent for a sales CSV: it answers with **tools instead of guesses**, grounds definitions in a **knowledge base (RAG)**, remembers the conversation, draws charts and manages **data request tickets**. The same use case is built in three stages and finished as a Streamlit app.

## Stages
| Folder | What it covers | Notebook |
|---|---|---|
| [`llamaindex-agent`](llamaindex-agent) | Use case, LLM and provider, tool design, system prompt, implementation with LlamaIndex (RAG, tools, MCP, memory, agentic RAG, workflows) | `llamaindex_agent.ipynb` |
| [`supervisor-agent`](supervisor-agent) | A coordinator delegating to four specialists (agents as tools) | `supervisor_agent.ipynb` |
| [`swarm-agent`](swarm-agent) | Four peer agents handing off to each other, no coordinator | `swarm_agent.ipynb` |
| [`databuddy-app`](databuddy-app) | The complete project: supervisor, swarm and single agent, evaluation suite, CLI and Streamlit app | `databuddy_multi_agent.ipynb`, `app.py` |

Each folder is standalone: its own README, `src/`, knowledge base, `requirements.txt` and Colab notebook.

## Key Features
- **Tool-using agent:** aggregate, compare, filter, summarize and plot the data, never inventing numbers
- **RAG knowledge base:** definitions, KPIs, business rules and data limits in Chroma
- **Memory:** follow-up questions through the LlamaIndex `Context`
- **Ticket management:** conversational creation, status lookup, listing
- **Multi-agent:** supervisor and swarm patterns
- **Evaluation:** deterministic checks against ground truth computed with pandas
- **Streamlit UI**

## Tech Stack
Python, LlamaIndex (`AgentWorkflow`, `FunctionAgent`), Groq (`openai/gpt-oss-120b`), ChromaDB, `BAAI/bge-small-en-v1.5` embeddings, pandas, matplotlib, Streamlit.

## Quick start (Google Colab)
1. Get a free key at [console.groq.com/keys](https://console.groq.com/keys).
2. In Colab add it under **Secrets** as `GROQ_API_KEY` and enable *Notebook access*.
3. Open a notebook from a stage folder and run **Runtime -> Run all**.

Never commit API keys. Use `.env.example` as a template for local runs.
