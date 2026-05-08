"""
==========================================================================
IntelliQuery - RAG Pipeline & Retrieval Engine Module
==========================================================================

This module implements the core Retrieval-Augmented Generation (RAG)
pipeline, which is the central intelligence component of IntelliQuery:

1. RETRIEVAL ENGINE (Module 5):
   - Implements semantic similarity search over the FAISS vector database.
   - Retrieves the top-k most relevant document chunks based on the
     cosine similarity between the query embedding and stored embeddings.
   - Uses Maximum Marginal Relevance (MMR) for diverse retrieval results.

2. RAG PIPELINE (Module 6):
   - Constructs a RetrievalQA chain using LangChain.
   - Connects the FAISS retriever with the Ollama LLM (gpt-oss:120b-cloud).
   - Implements a custom prompt template for Context-Aware Response
     Generation, ensuring the LLM grounds its answers in the retrieved
     document context.
   - Supports conversational memory for multi-turn interactions.

ARCHITECTURE:
   User Query → Embedding → FAISS Similarity Search → Top-K Chunks →
   Prompt Construction → Ollama LLM → Contextual Answer

==========================================================================
"""

from typing import List, Dict, Any, Optional, Generator
import requests

from langchain_community.llms import Ollama
from langchain_classic.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate
from langchain_classic.callbacks.manager import CallbackManager
from langchain_classic.callbacks.streaming_stdout import StreamingStdOutCallbackHandler
from langchain_classic.callbacks.base import BaseCallbackHandler
from langchain_community.vectorstores import FAISS

from vector_store import load_vector_store, DEFAULT_PERSIST_DIR
from cache_db import get_cached_response, store_cached_response, log_query
import time


# =========================================================================
# CONFIGURATION
# =========================================================================
# Ollama LLM Configuration
# The model 'gpt-oss:120b-cloud' runs via the Ollama inference engine.
OLLAMA_MODEL = "gpt-oss:120b-cloud"
OLLAMA_BASE_URL = "http://localhost:11434"

# Retrieval Configuration
# top_k controls how many relevant chunks are retrieved from the vector
# database for context augmentation. A value of 4 provides sufficient
# context without overwhelming the LLM's context window.
TOP_K_RESULTS = 4


# =========================================================================
# CUSTOM RAG PROMPT TEMPLATE
# =========================================================================
# This prompt template implements Context-Aware Response Generation.
# It instructs the LLM to:
# 1. Use ONLY the provided context to answer questions
# 2. Acknowledge when information is insufficient
# 3. Provide clear, well-structured responses

RAG_PROMPT_TEMPLATE = """You are IntelliQuery, an intelligent knowledge assistant.
Use the following pieces of retrieved context to answer the user's question.
If you don't know the answer based on the context, say that you don't have enough information to answer.
Always try to provide a helpful, detailed, and accurate response based on the context.
When referencing specific information from the context, include inline citations
in the format [Source: filename, Page N] so the user can verify your answer.
Use the chat history below for conversational context when relevant.

Context:
{context}

Chat History:
{chat_history}

Question: {question}

Answer (include inline citations like [Source: filename, Page N] when referencing information): """


# =========================================================================
# DOCUMENT PROMPT — formats each retrieved chunk in the context
# =========================================================================
DOCUMENT_PROMPT = PromptTemplate(
    template="[Source: {source}, Page {page}]\n{page_content}",
    input_variables=["page_content", "source", "page"],
)


# =========================================================================
# OLLAMA CONNECTION HEALTH CHECK
# =========================================================================
def check_ollama_connection() -> Dict[str, Any]:
    """
    Check connectivity to the Ollama inference server.

    Pings the Ollama API endpoint and returns status information.

    Returns:
        Dict with keys:
            - 'connected': bool
            - 'message': str describing the status
            - 'models': list of available models (if connected)
    """
    try:
        resp = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5)
        if resp.status_code == 200:
            data = resp.json()
            model_names = [m.get("name", "") for m in data.get("models", [])]
            model_available = any(OLLAMA_MODEL in n for n in model_names)
            return {
                "connected": True,
                "model_available": model_available,
                "message": "Ollama server is running." if model_available
                           else f"Ollama is running but model '{OLLAMA_MODEL}' not found.",
                "models": model_names,
            }
        return {
            "connected": False,
            "model_available": False,
            "message": f"Ollama returned HTTP {resp.status_code}.",
            "models": [],
        }
    except requests.ConnectionError:
        return {
            "connected": False,
            "model_available": False,
            "message": (
                "Cannot connect to Ollama. Make sure the Ollama server is "
                f"running at {OLLAMA_BASE_URL}."
            ),
            "models": [],
        }
    except Exception as e:
        return {
            "connected": False,
            "model_available": False,
            "message": f"Ollama health-check error: {e}",
            "models": [],
        }


# =========================================================================
# TOKEN ESTIMATION UTILITY
# =========================================================================
def estimate_tokens(text: str) -> int:
    """
    Estimate the number of tokens in a text string.

    Uses the simple heuristic of ~4 characters per token, which provides
    a reasonable approximation for English text with LLaMA-family models.

    Args:
        text: The input text.

    Returns:
        int: Estimated token count.
    """
    return max(1, len(text) // 4)


# =========================================================================
# STREAMING CALLBACK HANDLER FOR STREAMLIT
# =========================================================================
class StreamlitStreamHandler(BaseCallbackHandler):
    """Collects LLM tokens as they are generated for Streamlit streaming."""

    def __init__(self):
        self.tokens: List[str] = []

    def on_llm_new_token(self, token: str, **kwargs) -> None:
        self.tokens.append(token)


# =========================================================================
# CONVERSATION SUMMARIZATION
# =========================================================================
def summarize_chat_history(
    chat_history: List[Dict[str, str]],
    max_recent: int = 6,
) -> str:
    """
    Summarize long chat history to fit within the LLM context window.

    Strategy (extractive / sliding-window):
    - If history has <= max_recent messages -> return full transcript.
    - Otherwise, older messages are truncated to their first 100 characters
      and the most recent max_recent messages are kept in full.

    This avoids an extra LLM call while still preserving conversational
    context for multi-turn interactions.

    Args:
        chat_history: List of {"role": ..., "content": ...} dicts.
        max_recent: Number of recent messages to keep verbatim.

    Returns:
        A formatted string suitable for the {chat_history} prompt variable.
    """
    if not chat_history:
        return "No previous conversation."

    if len(chat_history) <= max_recent:
        lines = []
        for msg in chat_history:
            role = "User" if msg["role"] == "user" else "Assistant"
            lines.append(f"{role}: {msg['content']}")
        return "\n".join(lines)

    # --- Older messages: extractive summary ---
    old_msgs = chat_history[:-max_recent]
    recent_msgs = chat_history[-max_recent:]

    summary_lines = ["[Summary of earlier conversation:]"]
    for msg in old_msgs:
        role = "User" if msg["role"] == "user" else "Assistant"
        truncated = msg["content"][:100].replace("\n", " ")
        if len(msg["content"]) > 100:
            truncated += "..."
        summary_lines.append(f"  - {role}: {truncated}")

    recent_lines = ["\n[Recent conversation:]"]
    for msg in recent_msgs:
        role = "User" if msg["role"] == "user" else "Assistant"
        recent_lines.append(f"{role}: {msg['content']}")

    return "\n".join(summary_lines + recent_lines)


# =========================================================================
# MODULE 6: RAG PIPELINE - LLM INITIALIZATION
# =========================================================================
def get_llm(
    model_name: str = OLLAMA_MODEL,
    temperature: float = 0.3,
    streaming: bool = False,
) -> Ollama:
    """
    Initialize the Ollama Large Language Model (LLM).

    Supports dynamic model selection from available Ollama models.

    Args:
        model_name: Name of the Ollama model to use.
        temperature: Sampling temperature (0.0 = deterministic, 1.0 = creative).
        streaming: Whether to enable token-by-token streaming.

    Returns:
        Ollama: A LangChain-compatible LLM instance connected to Ollama.
    """
    print(f"[IntelliQuery] Initializing Ollama LLM: {model_name}")

    llm = Ollama(
        model=model_name,
        base_url=OLLAMA_BASE_URL,
        temperature=temperature,
        top_p=0.9,              # Nucleus sampling for controlled generation
        num_ctx=4096,           # Context window size
        # streaming=streaming,
    )

    print("[IntelliQuery] Ollama LLM initialized successfully.")
    return llm


# =========================================================================
# MODULE 5: RETRIEVAL ENGINE - CREATE RETRIEVER
# =========================================================================
def get_retriever(
    vector_store: FAISS,
    top_k: int = TOP_K_RESULTS
):
    """
    Create a retriever from the FAISS vector store.

    The retriever implements the Semantic Similarity Search component
    of the Retrieval Engine. Given a user query, it:
    1. Converts the query to a vector embedding
    2. Performs ANN search in the FAISS index
    3. Returns the top-k most semantically similar document chunks

    Args:
        vector_store: The FAISS vector store containing indexed documents.
        top_k: Number of top relevant chunks to retrieve.

    Returns:
        A LangChain retriever object configured for similarity search.
    """
    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": top_k}
    )

    print(f"[IntelliQuery] Retriever configured (top_k={top_k})")
    return retriever


# =========================================================================
# MODULE 6: RAG PIPELINE - BUILD RETRIEVAL QA CHAIN
# =========================================================================
def build_rag_chain(
    vector_store: FAISS,
    top_k: int = TOP_K_RESULTS,
    chat_history_text: str = "No previous conversation.",
    temperature: float = 0.3,
    model_name: str = OLLAMA_MODEL,
) -> RetrievalQA:
    """
    Build the complete Retrieval-Augmented Generation (RAG) chain.

    This function assembles the full Intelligent Information Processing
    Pipeline by connecting:
    1. The FAISS-based Retrieval Engine (similarity search)
    2. The custom RAG prompt template (context-aware prompting)
    3. The Ollama LLM (response generation)

    The resulting chain implements the following workflow:
        Query -> Retriever -> Context Augmentation -> LLM -> Answer

    Args:
        vector_store: The FAISS vector store with indexed documents.
        top_k: Number of chunks to retrieve for context.
        chat_history_text: Formatted string of previous conversation turns.
        temperature: LLM sampling temperature.
        model_name: Ollama model to use for generation.

    Returns:
        RetrievalQA: A LangChain RetrievalQA chain ready for querying.
    """
    # Step 1: Initialize the LLM
    llm = get_llm(model_name=model_name, temperature=temperature)

    # Step 2: Create the retriever from the vector store
    retriever = get_retriever(vector_store, top_k)

    # Step 3: Create the prompt template with chat history baked in.
    # We use partial_variables so that RetrievalQA only needs to fill
    # {context} and {question} at runtime — chat_history is pre-filled.
    prompt = PromptTemplate(
        template=RAG_PROMPT_TEMPLATE,
        input_variables=["context", "question"],
        partial_variables={"chat_history": chat_history_text}
    )

    # Step 4: Build the RetrievalQA chain
    # chain_type="stuff" means all retrieved documents are "stuffed" into
    # the prompt at once (suitable for moderate-length contexts)
    rag_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,  # Return source chunks for reference
        chain_type_kwargs={
            "prompt": prompt,
            "document_prompt": DOCUMENT_PROMPT,
        }
    )

    print("[IntelliQuery] RAG pipeline assembled successfully.")
    return rag_chain


# =========================================================================
# MODULE 6: RAG PIPELINE - QUERY EXECUTION
# =========================================================================
def query_rag(
    question: str,
    chat_history: Optional[List[Dict[str, str]]] = None,
    persist_directory: str = DEFAULT_PERSIST_DIR,
    top_k: int = TOP_K_RESULTS,
    temperature: float = 0.3,
    model_name: str = OLLAMA_MODEL,
) -> Dict[str, Any]:
    """
    Execute a query through the complete RAG pipeline.

    This is the main entry point for the Contextual Knowledge Retrieval
    system. It orchestrates the full pipeline:
    1. Check Ollama connectivity
    2. Check response cache
    3. Load the FAISS vector store from disk
    4. Summarize chat history (sliding-window)
    5. Build the RAG chain (Retriever + LLM)
    6. Execute the query
    7. Cache the result and log query
    8. Return the answer along with source references

    Args:
        question: The user's natural language question.
        chat_history: List of previous chat messages.
        persist_directory: Path to the persisted FAISS index.
        top_k: Number of chunks to retrieve.
        temperature: LLM sampling temperature.
        model_name: Ollama model to use.

    Returns:
        Dict containing:
            - 'answer': The LLM-generated contextual response
            - 'source_documents': Retrieved chunks used as context
            - 'success': Boolean indicating if the query was successful
            - 'error': Error message if the query failed
            - 'prompt_tokens': Estimated prompt token count
            - 'answer_tokens': Estimated answer token count
            - 'cached': Whether the answer came from cache
    """
    try:
        start_time = time.time()

        # Step 0: Check Ollama connectivity
        health = check_ollama_connection()
        if not health["connected"]:
            return {
                "answer": "Warning: " + health["message"],
                "source_documents": [],
                "success": False,
                "error": health["message"],
                "prompt_tokens": 0,
                "answer_tokens": 0,
                "cached": False,
            }

        # Step 1: Check response cache
        cached = get_cached_response(question, model_name, temperature, top_k)
        if cached is not None:
            latency = (time.time() - start_time) * 1000
            log_query(
                question, cached["answer"], model_name, temperature, top_k,
                cached["prompt_tokens"], cached["answer_tokens"], True, latency,
            )
            print(f"[IntelliQuery] Cache HIT for: {question[:60]}")
            return {
                "answer": cached["answer"],
                "source_documents": [],
                "success": True,
                "error": None,
                "prompt_tokens": cached["prompt_tokens"],
                "answer_tokens": cached["answer_tokens"],
                "cached": True,
            }

        # Step 2: Load the vector store
        vector_store = load_vector_store(persist_directory)

        if vector_store is None:
            return {
                "answer": "No documents have been indexed yet. Please upload a document first.",
                "source_documents": [],
                "success": False,
                "error": "No vector store found",
                "prompt_tokens": 0,
                "answer_tokens": 0,
                "cached": False,
            }

        # Step 3: Summarize chat history (sliding-window for long convos)
        history_text = summarize_chat_history(chat_history or [])

        # Step 4: Build the RAG chain with chat history baked into the prompt
        rag_chain = build_rag_chain(
            vector_store,
            top_k=top_k,
            chat_history_text=history_text,
            temperature=temperature,
            model_name=model_name,
        )

        # Step 5: Execute the query through the pipeline
        print(f"[IntelliQuery] Processing query: {question[:80]}...")
        result = rag_chain.invoke({"query": question})

        # Step 6: Extract results
        answer = result.get("result", "No answer generated.")
        source_docs = result.get("source_documents", [])

        # Estimate token usage
        context_text = "\n".join(d.page_content for d in source_docs)
        prompt_text = RAG_PROMPT_TEMPLATE.format(
            context=context_text,
            chat_history=history_text,
            question=question,
        )
        prompt_tokens = estimate_tokens(prompt_text)
        answer_tokens = estimate_tokens(answer)

        latency = (time.time() - start_time) * 1000

        # Step 7: Store in cache and log
        store_cached_response(
            question, answer, model_name, temperature, top_k,
            prompt_tokens, answer_tokens,
        )
        log_query(
            question, answer, model_name, temperature, top_k,
            prompt_tokens, answer_tokens, False, latency,
        )

        print(f"[IntelliQuery] Answer generated. Sources: {len(source_docs)} chunks.")
        print(f"[IntelliQuery] Latency: {latency:.0f} ms")

        return {
            "answer": answer,
            "source_documents": source_docs,
            "success": True,
            "error": None,
            "prompt_tokens": prompt_tokens,
            "answer_tokens": answer_tokens,
            "cached": False,
        }

    except Exception as e:
        error_msg = str(e)
        print(f"[IntelliQuery] Error in RAG pipeline: {error_msg}")

        return {
            "answer": f"An error occurred while processing your question: {error_msg}",
            "source_documents": [],
            "success": False,
            "error": error_msg,
            "prompt_tokens": 0,
            "answer_tokens": 0,
            "cached": False,
        }


# =========================================================================
# MODULE 5: RETRIEVAL ENGINE - STANDALONE SIMILARITY SEARCH
# =========================================================================
def similarity_search(
    query: str,
    top_k: int = TOP_K_RESULTS,
    persist_directory: str = DEFAULT_PERSIST_DIR
) -> List:
    """
    Perform a standalone semantic similarity search without LLM generation.

    This function is useful for debugging and demonstrating the retrieval
    component of the RAG pipeline in isolation.

    Args:
        query: The search query.
        top_k: Number of similar chunks to retrieve.
        persist_directory: Path to the FAISS index.

    Returns:
        List of tuples: (Document, similarity_score) pairs.
    """
    vector_store = load_vector_store(persist_directory)

    if vector_store is None:
        return []

    results = vector_store.similarity_search_with_score(query, k=top_k)
    return results


# =========================================================================
# SEMANTIC SEARCH PREVIEW (No LLM — retrieval only)
# =========================================================================
def semantic_search_preview(
    query: str,
    top_k: int = TOP_K_RESULTS,
    persist_directory: str = DEFAULT_PERSIST_DIR,
) -> List[Dict[str, Any]]:
    """
    Return the top-k semantically similar chunks with scores for UI preview.

    Unlike similarity_search, this returns serializable dicts suitable for
    direct display in the Streamlit interface.

    Args:
        query: The search query.
        top_k: Number of results.
        persist_directory: Path to the FAISS index.

    Returns:
        List of dicts with keys: content, score, source, page.
    """
    raw = similarity_search(query, top_k, persist_directory)
    results = []
    for doc, score in raw:
        results.append({
            "content": doc.page_content,
            "score": round(float(score), 4),
            "source": doc.metadata.get("source", "Unknown"),
            "page": doc.metadata.get("page", None),
        })
    return results
