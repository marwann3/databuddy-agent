# DataBuddy Swarm Agent

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/marwann3/databuddy-agent/blob/main/swarm-agent/swarm_agent.ipynb)

**Use case:** a data analyst assistant for a sales CSV: numbers from the data, definitions from a knowledge base (RAG), charts and data request tickets.

**Goal:** Four peer agents that hand off to each other with no coordinator; the active agent is remembered between turns.

## Concepts
- Swarm pattern: peers, no boss
- `can_handoff_to` gives each agent minimal exits
- The active agent is stored in the `Context`
- Handoff loops (ping-pong) and how the prompts prevent them
- Fewer LLM calls than a supervisor

## LLM and provider
`openai/gpt-oss-120b` on the Groq free tier (OpenAI-compatible API, native function calling, temperature 0.1). Groq retired `llama-3.3-70b-versatile` for free keys on 16 August 2026 and recommends this model. Override with `GROQ_MODEL`.

## Run in Google Colab
1. Open `swarm_agent.ipynb` (badge above).
2. Add `GROQ_API_KEY` under Colab **Secrets** and enable *Notebook access*.
3. **Runtime -> Run all.** The key is never stored in the notebook.

## Structure
```
swarm-agent/
├── swarm_agent.ipynb
├── knowledge_base/raw/     8 business documents
├── src/
│   ├── config.py
│   ├── data/               synthetic sales data (240 rows)
│   ├── tools/              data and ticket tools
│   ├── ingestion/          documents -> chunks -> embeddings -> Chroma
│   ├── retrieval/          search_knowledge_base
│   └── agents/             prompts, runner, factory, swarm.py
├── requirements.txt
└── README.md
```
