from langchain_chroma import Chroma

from src.common.llm import get_embeddings
from src.common.paths import CHROMA_DIR

COLLECTION_NAME = "chatbot_saude"


def get_vector_store() -> Chroma:
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=get_embeddings(),
        persist_directory=str(CHROMA_DIR),
    )


def get_retriever(k: int = 5):
    if not CHROMA_DIR.exists():
        raise RuntimeError("Banco vetorial não encontrado. Rode antes: python -m src.rag.indexing")
    return get_vector_store().as_retriever(search_kwargs={"k": k})
