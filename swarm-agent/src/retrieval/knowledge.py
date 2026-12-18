"""Retrieval: the knowledge base search tool used by the knowledge agent."""
from src.ingestion.ingest import build_index

_index = None


def get_index(rebuild: bool = False):
    global _index
    if _index is None or rebuild:
        _index = build_index(rebuild=rebuild)
    return _index


def retrieve(query: str, k: int = 3):
    """Return the top-k retrieved nodes (with similarity scores)."""
    return get_index().as_retriever(similarity_top_k=k).retrieve(query)


def retrieve_sources(query: str, k: int = 3) -> list:
    """File names of the top-k passages. Used to measure retrieval quality without any LLM."""
    return [n.node.metadata.get("file_name", "unknown") for n in retrieve(query, k)]


def search_knowledge_base(query: str) -> str:
    """Search the company knowledge base: data dictionary, KPI definitions, business rules,
    fiscal calendar, product catalog, data limits, reporting guidelines, ticket process and glossary.
    Use it for definitions and rules, NOT for numbers from the data.
    Write the query in English. Returns the most relevant passages with their source file."""
    from llama_index.core.schema import MetadataMode

    nodes = retrieve(query, k=3)
    if not nodes:
        return "No relevant passage found in the knowledge base."
    parts = []
    for n in nodes:
        source = n.node.metadata.get("file_name", "unknown")
        score = f"{n.score:.2f}" if n.score is not None else "n/a"
        text = n.node.get_content(metadata_mode=MetadataMode.NONE).strip()
        parts.append(f"[source: {source} | score: {score}]\n{text}")
    return "\n\n".join(parts)
