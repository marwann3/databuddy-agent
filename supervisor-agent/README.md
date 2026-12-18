# DataBuddy Supervisor Agent

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/marwann3/databuddy-agent/blob/main/supervisor-agent/supervisor_agent.ipynb)

**Use case:** a data analyst assistant for a sales CSV: numbers from the data, definitions from a knowledge base (RAG), charts and data request tickets.

**Goal:** A coordinator that delegates to four specialists exposed as tools (hub and spoke) and writes the final answer.

## Concepts
- Supervisor pattern: the user talks only to the supervisor
- Specialists as tools (agents as tools)
- Specialists report back and have no memory, so requests must be complete
- Reading the trace: delegations vs the specialists' own tool calls
- Conversational ticket creation held by the supervisor

## LLM and provider
`openai/gpt-oss-120b` on the Groq free tier (OpenAI-compatible API, native function calling, temperature 0.1). Groq retired `llama-3.3-70b-versatile` for free keys on 16 August 2026 and recommends this model. Override with `GROQ_MODEL`.

## Run in Google Colab
1. Open `supervisor_agent.ipynb` (badge above).
2. Add `GROQ_API_KEY` under Colab **Secrets** and enable *Notebook access*.
3. **Runtime -> Run all.** The key is never stored in the notebook.

## Structure
```
supervisor-agent/
├── supervisor_agent.ipynb
├── knowledge_base/raw/     8 business documents
├── src/
│   ├── config.py
│   ├── data/               synthetic sales data (240 rows)
│   ├── tools/              data and ticket tools
│   ├── ingestion/          documents -> chunks -> embeddings -> Chroma
│   ├── retrieval/          search_knowledge_base
│   └── agents/             prompts, runner, factory, supervisor.py
├── requirements.txt
└── README.md
```
