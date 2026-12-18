"""Ingestion: knowledge base markdown files -> chunks -> embeddings -> Chroma vector store."""
from src import config


def get_embed_model():
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding

    return HuggingFaceEmbedding(model_name=config.EMBED_MODEL)


def load_documents():
    """Read every .md file in knowledge_base/raw. Only the file name is kept as metadata."""
    from llama_index.core import SimpleDirectoryReader

    docs = SimpleDirectoryReader(str(config.KB_DIR), required_exts=[".md"]).load_data()
    for d in docs:
        d.metadata = {"file_name": d.metadata.get("file_name", "unknown")}
        d.excluded_embed_metadata_keys = ["file_name"]  # keep the file name out of the vectors
        d.excluded_llm_metadata_keys = []
    return docs


def build_index(rebuild: bool = False):
    """Create the vector index, or reuse the one already stored in Chroma.

    The first run embeds the documents and stores them on disk. Later runs just reconnect.
    Pass rebuild=True after you change the knowledge base files."""
    import chromadb
    from llama_index.core import StorageContext, VectorStoreIndex
    from llama_index.core.node_parser import SentenceSplitter
    from llama_index.vector_stores.chroma import ChromaVectorStore

    embed_model = get_embed_model()
    client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
    if rebuild:
        try:
            client.delete_collection(config.CHROMA_COLLECTION)
        except Exception:
            pass
    collection = client.get_or_create_collection(config.CHROMA_COLLECTION)
    vector_store = ChromaVectorStore(chroma_collection=collection)

    if collection.count() > 0:  # already ingested
        return VectorStoreIndex.from_vector_store(vector_store, embed_model=embed_model)

    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    return VectorStoreIndex.from_documents(
        load_documents(),
        storage_context=storage_context,
        embed_model=embed_model,
        transformations=[SentenceSplitter(chunk_size=300, chunk_overlap=30)],
    )
