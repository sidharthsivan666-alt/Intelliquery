"""
==========================================================================
IntelliQuery - Embedding Generation & Vector Storage Module
==========================================================================

This module implements two critical components of the RAG pipeline:

1. EMBEDDING GENERATION MODULE:
   - Converts text chunks into high-dimensional semantic vector embeddings
     using HuggingFace Sentence Transformers.
   - Model: 'all-MiniLM-L6-v2' — a lightweight yet powerful transformer
     model that maps text to a 384-dimensional dense vector space.
   - These embeddings capture the semantic meaning of text, enabling
     similarity-based retrieval rather than keyword matching.

2. VECTOR STORAGE MODULE (FAISS):
   - Stores the generated embeddings in a FAISS (Facebook AI Similarity
     Search) vector database for efficient similarity search.
   - FAISS uses optimized algorithms (L2 distance / Inner Product) for
     Approximate Nearest Neighbor (ANN) search, enabling sub-linear
     time retrieval even on large document collections.
   - Supports persistence: the vector index can be saved to and loaded
     from disk, avoiding re-computation of embeddings.

==========================================================================
"""

import os
from typing import List, Optional

from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


# =========================================================================
# CONFIGURATION
# =========================================================================
# The embedding model used for Transformer-based Semantic Embedding.
# 'all-MiniLM-L6-v2' is a distilled sentence transformer that provides
# an excellent balance of speed and accuracy for semantic search tasks.
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

# Default directory to persist the FAISS vector index on disk
DEFAULT_PERSIST_DIR = os.path.join(os.path.dirname(__file__), "data", "faiss_index")


# =========================================================================
# MODULE 3: EMBEDDING GENERATION
# =========================================================================
def get_embedding_model() -> HuggingFaceEmbeddings:
    """
    Initialize and return the HuggingFace Sentence Transformer embedding model.

    This function creates an instance of the embedding model that transforms
    natural language text into dense vector representations in a
    384-dimensional semantic vector space.

    The model runs entirely locally — no API calls or paid services required.

    Returns:
        HuggingFaceEmbeddings: A LangChain-compatible embedding model instance.
    """
    print(f"[IntelliQuery] Loading embedding model: {EMBEDDING_MODEL_NAME}")

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME,
        model_kwargs={"device": "cpu"},  # Use CPU for compatibility
        encode_kwargs={"normalize_embeddings": True}  # Normalize for cosine similarity
    )

    print("[IntelliQuery] Embedding model loaded successfully.")
    return embeddings


# =========================================================================
# MODULE 4: VECTOR STORAGE - CREATE FAISS INDEX
# =========================================================================
def create_vector_store(
    chunks: List[Document],
    persist_directory: str = DEFAULT_PERSIST_DIR
) -> FAISS:
    """
    Create a FAISS vector store from document chunks.

    This function implements the Vector Storage Pipeline:
    1. Generates semantic embeddings for each text chunk using the
       HuggingFace transformer model.
    2. Builds a FAISS index from these embeddings for efficient
       Approximate Nearest Neighbor (ANN) search.
    3. Persists the index to disk for future use.

    Args:
        chunks: List of LangChain Document objects (text chunks).
        persist_directory: Path to save the FAISS index on disk.

    Returns:
        FAISS: A LangChain FAISS vector store instance ready for retrieval.
    """
    # Step 1: Initialize the embedding model
    embeddings = get_embedding_model()

    # Step 2: Create the FAISS vector store from documents
    # This internally computes embeddings for all chunks and builds the index
    print(f"[IntelliQuery] Creating FAISS vector index from {len(chunks)} chunks...")
    vector_store = FAISS.from_documents(
        documents=chunks,
        embedding=embeddings
    )

    # Step 3: Persist the vector index to disk
    vector_store.save_local(persist_directory)
    print(f"[IntelliQuery] FAISS index saved to: {persist_directory}")

    return vector_store


# =========================================================================
# MODULE 4: VECTOR STORAGE - LOAD EXISTING FAISS INDEX
# =========================================================================
def load_vector_store(
    persist_directory: str = DEFAULT_PERSIST_DIR
) -> Optional[FAISS]:
    """
    Load an existing FAISS vector store from disk.

    This function attempts to load a previously persisted FAISS index,
    avoiding the need to re-compute embeddings for already-processed
    documents.

    Args:
        persist_directory: Path to the saved FAISS index.

    Returns:
        FAISS or None: The loaded vector store, or None if no index exists.
    """
    if not os.path.exists(persist_directory):
        print("[IntelliQuery] No existing FAISS index found.")
        return None

    try:
        embeddings = get_embedding_model()
        vector_store = FAISS.load_local(
            persist_directory,
            embeddings,
            allow_dangerous_deserialization=True  # Required for loading pickle files
        )
        print(f"[IntelliQuery] FAISS index loaded from: {persist_directory}")
        return vector_store

    except Exception as e:
        print(f"[IntelliQuery] Error loading FAISS index: {e}")
        return None


# =========================================================================
# MODULE 4: VECTOR STORAGE - ADD DOCUMENTS TO EXISTING INDEX
# =========================================================================
def add_to_vector_store(
    chunks: List[Document],
    persist_directory: str = DEFAULT_PERSIST_DIR
) -> FAISS:
    """
    Add new document chunks to an existing FAISS vector store.

    This function supports the Multi-Document Knowledge Base feature:
    - If an existing index is found, new chunks are merged into it.
    - If no index exists, a new one is created from scratch.

    This enables incremental knowledge base construction without
    reprocessing previously indexed documents.

    Args:
        chunks: New document chunks to add.
        persist_directory: Path to the FAISS index on disk.

    Returns:
        FAISS: The updated vector store with all documents indexed.
    """
    existing_store = load_vector_store(persist_directory)

    if existing_store is not None:
        # Merge new chunks into the existing index
        embeddings = get_embedding_model()
        new_store = FAISS.from_documents(documents=chunks, embedding=embeddings)
        existing_store.merge_from(new_store)
        existing_store.save_local(persist_directory)
        print(f"[IntelliQuery] Added {len(chunks)} new chunks to existing index.")
        return existing_store
    else:
        # No existing index — create a fresh one
        return create_vector_store(chunks, persist_directory)


# =========================================================================
# MODULE 4: VECTOR STORAGE - CLEAR DATABASE
# =========================================================================
def get_chunk_count(persist_directory: str = DEFAULT_PERSIST_DIR) -> int:
    """
    Return the number of vectors (chunks) currently stored in the FAISS index.

    This queries the FAISS index directly for an accurate count,
    rather than relying on session-based counters.

    Args:
        persist_directory: Path to the saved FAISS index.

    Returns:
        int: The number of indexed chunks, or 0 if no index exists.
    """
    vs = load_vector_store(persist_directory)
    if vs is not None:
        try:
            return vs.index.ntotal
        except Exception:
            return 0
    return 0


def clear_vector_store(persist_directory: str = DEFAULT_PERSIST_DIR) -> bool:
    """
    Clear the FAISS vector store by removing all persisted index files.

    This implements the 'Clear Database' feature, allowing users to
    reset the knowledge base and start fresh.

    Args:
        persist_directory: Path to the FAISS index directory.

    Returns:
        bool: True if the index was successfully cleared, False otherwise.
    """
    import shutil

    if os.path.exists(persist_directory):
        shutil.rmtree(persist_directory)
        print("[IntelliQuery] FAISS vector store cleared successfully.")
        return True
    else:
        print("[IntelliQuery] No vector store found to clear.")
        return False
