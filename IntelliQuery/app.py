"""
==========================================================================
IntelliQuery - Streamlit User Interface Module (Module 7)
==========================================================================

This module implements the User Interface layer of the IntelliQuery
AI-Powered Retrieval-Augmented Knowledge Assistant.

Features:
- Document Upload Interface (PDF / TXT)
- Chat-style Question-Answer Interface
- Conversational Memory (Chat History)
- Source Document Reference Display
- Knowledge Base Management (Clear Database)
- Adjustable RAG Parameters (Temperature, Top-K, Chunk Size)
- Semantic Search Preview
- Token Usage Display
- Download Chat as TXT / PDF
- Ollama Connection Health Check
- Progress Bar for Document Processing
- Architecture Visualization
- Multi-Model Support (switchable Ollama models)
- Response Caching (SQLite-backed)
- User Feedback Loop (thumbs up / down)
- Inline Citations with Page Numbers
- Conversation Summarization (sliding-window)

The UI is built using Streamlit, providing a responsive and interactive
web-based experience without requiring frontend development expertise.

==========================================================================
"""

import streamlit as st
import os
import sys
import io
import datetime

# Add the project directory to the Python path
sys.path.insert(0, os.path.dirname(__file__))

from document_loader import load_document, split_documents
from vector_store import (
    add_to_vector_store,
    load_vector_store,
    clear_vector_store,
    get_chunk_count,
)
from rag_pipeline import (
    query_rag,
    check_ollama_connection,
    semantic_search_preview,
    OLLAMA_MODEL,
)
from cache_db import (
    store_feedback,
    get_feedback_stats,
    clear_cache,
    get_cache_count,
)


# =========================================================================
# PAGE CONFIGURATION
# =========================================================================
st.set_page_config(
    page_title="IntelliQuery - AI Knowledge Assistant",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =========================================================================
# CUSTOM CSS STYLING  (Dark-mode compatible)
# =========================================================================
st.markdown("""
<style>
    /* Main header styling */
    .main-header {
        text-align: center;
        padding: 1rem 0;
        border-bottom: 2px solid #4CAF50;
        margin-bottom: 2rem;
    }
    .main-header h1 {
        color: #1E88E5;
        font-size: 2.2rem;
    }
    .main-header p {
        color: #B0BEC5;
        font-size: 1rem;
    }

    /* Chat message styling */
    .user-message {
        background-color: rgba(30, 136, 229, 0.12);
        padding: 1rem;
        border-radius: 10px;
        margin: 0.5rem 0;
        border-left: 4px solid #1E88E5;
        color: inherit;
    }
    .bot-message {
        background-color: rgba(76, 175, 80, 0.12);
        padding: 1rem;
        border-radius: 10px;
        margin: 0.5rem 0;
        border-left: 4px solid #4CAF50;
        color: inherit;
    }

    /* Source document styling */
    .source-box {
        background-color: rgba(255, 152, 0, 0.10);
        padding: 0.8rem;
        border-radius: 8px;
        margin: 0.3rem 0;
        border-left: 3px solid #FF9800;
        font-size: 0.85rem;
        color: inherit;
    }

    /* Sidebar styling */
    .sidebar-info {
        background-color: rgba(255, 255, 255, 0.08);
        padding: 1rem;
        border-radius: 8px;
        margin: 0.5rem 0;
        color: inherit;
    }

    /* Status indicator */
    .status-success {
        color: #4CAF50;
        font-weight: bold;
    }
    .status-error {
        color: #F44336;
        font-weight: bold;
    }

    /* Token badge */
    .token-badge {
        display: inline-block;
        background: rgba(57, 73, 171, 0.15);
        border-radius: 12px;
        padding: 2px 10px;
        font-size: 0.8rem;
        color: #7986CB;
        margin-right: 6px;
    }

    /* Cache badge */
    .cache-badge {
        display: inline-block;
        background: rgba(76, 175, 80, 0.18);
        border-radius: 12px;
        padding: 2px 10px;
        font-size: 0.78rem;
        color: #66BB6A;
        margin-right: 6px;
        font-weight: 600;
    }

    /* Semantic search preview */
    .preview-chunk {
        background-color: rgba(126, 87, 194, 0.12);
        padding: 0.6rem;
        border-radius: 6px;
        margin: 0.3rem 0;
        border-left: 3px solid #7E57C2;
        font-size: 0.82rem;
        color: inherit;
    }
</style>
""", unsafe_allow_html=True)


# =========================================================================
# SESSION STATE INITIALIZATION
# =========================================================================
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "documents_loaded" not in st.session_state:
    st.session_state.documents_loaded = False

if "total_chunks" not in st.session_state:
    st.session_state.total_chunks = 0

if "uploaded_files" not in st.session_state:
    st.session_state.uploaded_files = []

if "total_prompt_tokens" not in st.session_state:
    st.session_state.total_prompt_tokens = 0

if "total_answer_tokens" not in st.session_state:
    st.session_state.total_answer_tokens = 0

if "rated_messages" not in st.session_state:
    st.session_state.rated_messages = {}  # {msg_index: "up" | "down"}


# =========================================================================
# HELPER — GENERATE CHAT EXPORT
# =========================================================================
def _chat_to_text() -> str:
    """Convert chat history to a plain-text transcript."""
    lines = ["IntelliQuery — Chat Transcript", "=" * 40, ""]
    for msg in st.session_state.chat_history:
        role = "You" if msg["role"] == "user" else "IntelliQuery"
        lines.append(f"[{role}]")
        lines.append(msg["content"])
        lines.append("")
    lines.append(f"Exported: {datetime.datetime.now():%Y-%m-%d %H:%M:%S}")
    return "\n".join(lines)


def _sanitize_for_pdf(text: str) -> str:
    """Replace Unicode characters unsupported by Helvetica with ASCII equivalents."""
    replacements = {
        "\u2011": "-",   # non-breaking hyphen
        "\u2010": "-",   # hyphen
        "\u2012": "-",   # figure dash
        "\u2013": "-",   # en dash
        "\u2014": "-",   # em dash
        "\u2015": "-",   # horizontal bar
        "\u2018": "'",   # left single quote
        "\u2019": "'",   # right single quote
        "\u201C": '"',   # left double quote
        "\u201D": '"',   # right double quote
        "\u2026": "...", # ellipsis
        "\u2022": "*",   # bullet
        "\u00A0": " ",   # non-breaking space
        "\u200B": "",    # zero-width space
        "\u2248": "~",   # approximately
        "\u2264": "<=",  # less than or equal
        "\u2265": ">=",  # greater than or equal
    }
    for uni, ascii_char in replacements.items():
        text = text.replace(uni, ascii_char)
    # Strip any remaining non-latin1 characters as a safety net
    return text.encode("latin-1", errors="replace").decode("latin-1")


def _chat_to_pdf_bytes() -> bytes:
    """Convert chat history to a simple PDF using fpdf2."""
    try:
        from fpdf import FPDF
    except ImportError:
        return b""

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("Helvetica", size=16)
    pdf.cell(0, 10, "IntelliQuery - Chat Transcript", new_x="LMARGIN", new_y="NEXT", align="C")
    pdf.ln(5)
    pdf.set_font("Helvetica", size=10)
    for msg in st.session_state.chat_history:
        role = "You" if msg["role"] == "user" else "IntelliQuery"
        pdf.set_font("Helvetica", "B", 10)
        pdf.cell(0, 6, _sanitize_for_pdf(f"[{role}]"), new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 10)
        pdf.multi_cell(0, 5, _sanitize_for_pdf(msg["content"]))
        pdf.ln(3)
    pdf.set_font("Helvetica", "I", 8)
    pdf.cell(0, 6, f"Exported: {datetime.datetime.now():%Y-%m-%d %H:%M:%S}", new_x="LMARGIN", new_y="NEXT")
    return bytes(pdf.output())


# =========================================================================
# MAIN HEADER
# =========================================================================
st.markdown("""
<div class="main-header">
    <h1>🧠 IntelliQuery</h1>
    <p><b>AI-Powered Retrieval-Augmented Knowledge Assistant</b></p>
    <p>Upload documents • Ask questions • Get intelligent answers</p>
</div>
""", unsafe_allow_html=True)


# =========================================================================
# SIDEBAR
# =========================================================================
with st.sidebar:
    st.header("📄 Document Management")
    st.markdown("---")

    # ----- Ollama Connection Status -----
    st.subheader("🔌 Ollama Status")
    ollama_status = check_ollama_connection()
    if ollama_status["connected"]:
        st.success(ollama_status["message"])
    else:
        st.error(ollama_status["message"])
    st.markdown("---")

    # ----- Multi-Model Selector -----
    st.subheader("🤖 Model Selection")
    AVAILABLE_MODELS = [
        "llama3.2:latest",
        "qwen3-next:80b-cloud",
        "deepseek-v3.1:671b-cloud",
        "gpt-oss:120b-cloud",
        "gpt-oss:20b-cloud",
        
    ]
    # If Ollama reports live models, merge them in
    live_models = ollama_status.get("models", [])
    for m in live_models:
        if m not in AVAILABLE_MODELS:
            AVAILABLE_MODELS.append(m)

    default_idx = AVAILABLE_MODELS.index("gpt-oss:120b-cloud") if "gpt-oss:120b-cloud" in AVAILABLE_MODELS else 0
    selected_model = st.selectbox(
        "Choose LLM",
        options=AVAILABLE_MODELS,
        index=default_idx,
        help="Select which Ollama model to use for answer generation.",
    )
    st.markdown("---")

    # ----- Adjustable RAG Parameters -----
    st.subheader("🎛️ RAG Parameters")
    param_temperature = st.slider(
        "LLM Temperature",
        min_value=0.0,
        max_value=1.0,
        value=0.3,
        step=0.05,
        help="Lower = more factual, Higher = more creative.",
    )
    param_top_k = st.slider(
        "Top-K Chunks",
        min_value=1,
        max_value=10,
        value=4,
        step=1,
        help="Number of similar document chunks sent to the LLM.",
    )
    param_chunk_size = st.slider(
        "Chunk Size (chars)",
        min_value=200,
        max_value=3000,
        value=1000,
        step=100,
        help="Size of text chunks created during document processing.",
    )
    param_chunk_overlap = st.slider(
        "Chunk Overlap (chars)",
        min_value=0,
        max_value=500,
        value=200,
        step=50,
        help="Character overlap between consecutive chunks.",
    )
    st.markdown("---")

    # ----- Document Upload Section -----
    st.subheader("Upload Documents")
    uploaded_files = st.file_uploader(
        "Choose PDF or TXT files",
        type=["pdf", "txt"],
        accept_multiple_files=True,
        help="Upload one or more PDF/TXT documents to build the knowledge base.",
    )

    # ----- Process Upload Button -----
    if uploaded_files:
        if st.button("📥 Process & Index Documents", use_container_width=True):
            all_chunks = []
            progress = st.progress(0, text="Starting document processing...")
            total_files = len(uploaded_files)

            for idx, uploaded_file in enumerate(uploaded_files):
                try:
                    progress.progress(
                        (idx) / total_files,
                        text=f"📖 Loading: {uploaded_file.name}...",
                    )
                    documents = load_document(uploaded_file)

                    chunks = split_documents(
                        documents,
                        chunk_size=param_chunk_size,
                        chunk_overlap=param_chunk_overlap,
                    )
                    all_chunks.extend(chunks)

                    st.success(
                        f"✅ {uploaded_file.name}: "
                        f"{len(documents)} pages → {len(chunks)} chunks"
                    )

                    if uploaded_file.name not in st.session_state.uploaded_files:
                        st.session_state.uploaded_files.append(uploaded_file.name)

                except Exception as e:
                    st.error(f"❌ Error processing {uploaded_file.name}: {str(e)}")

            if all_chunks:
                progress.progress(0.85, text="🔄 Generating embeddings & indexing...")
                try:
                    add_to_vector_store(all_chunks)
                    st.session_state.documents_loaded = True
                    st.session_state.total_chunks = get_chunk_count()
                    progress.progress(1.0, text="✅ Indexing complete!")
                    st.success(
                        f"✅ Successfully indexed {len(all_chunks)} chunks "
                        f"into FAISS vector database!"
                    )
                except Exception as e:
                    st.error(f"❌ Error creating vector store: {str(e)}")
            else:
                progress.empty()

    st.markdown("---")

    # ----- Knowledge Base Status (chunk count from FAISS) -----
    st.subheader("📊 Knowledge Base Status")
    faiss_chunks = get_chunk_count()
    vs = load_vector_store()
    if vs is not None and faiss_chunks > 0:
        st.markdown(f"""
        <div class="sidebar-info">
            <b>Status:</b> <span class="status-success">Active</span><br>
            <b>Total Chunks:</b> {faiss_chunks}<br>
            <b>Files Indexed:</b> {len(st.session_state.uploaded_files)}<br>
        </div>
        """, unsafe_allow_html=True)

        if st.session_state.uploaded_files:
            st.markdown("**Indexed Documents:**")
            for fname in st.session_state.uploaded_files:
                st.markdown(f"  • {fname}")
    else:
        st.markdown("""
        <div class="sidebar-info">
            <b>Status:</b> <span class="status-error">No documents indexed</span><br>
            <p>Upload documents to get started.</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    # ----- Token Usage Display -----
    st.subheader("📈 Token Usage (Session)")
    col_t1, col_t2 = st.columns(2)
    col_t1.metric("Prompt Tokens", f"≈ {st.session_state.total_prompt_tokens}")
    col_t2.metric("Answer Tokens", f"≈ {st.session_state.total_answer_tokens}")
    st.markdown("---")

    # ----- Feedback Stats -----
    st.subheader("📊 Feedback Stats")
    fb_stats = get_feedback_stats()
    col_f1, col_f2 = st.columns(2)
    col_f1.metric("👍 Positive", fb_stats.get("positive", 0))
    col_f2.metric("👎 Negative", fb_stats.get("negative", 0))
    st.markdown("---")

    # ----- Download Chat -----
    st.subheader("💾 Export Chat")
    if st.session_state.chat_history:
        col_d1, col_d2 = st.columns(2)
        with col_d1:
            st.download_button(
                "📄 TXT",
                data=_chat_to_text(),
                file_name="intelliquery_chat.txt",
                mime="text/plain",
                use_container_width=True,
            )
        with col_d2:
            pdf_bytes = _chat_to_pdf_bytes()
            if pdf_bytes:
                st.download_button(
                    "📕 PDF",
                    data=pdf_bytes,
                    file_name="intelliquery_chat.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                )
            else:
                st.info("Install `fpdf2` for PDF export.")
    else:
        st.caption("No chat to export yet.")
    st.markdown("---")

    # ----- Settings (Clear KB + Clear Cache) -----
    st.subheader("⚙️ Settings")
    if st.button("🗑️ Clear Knowledge Base", use_container_width=True):
        if clear_vector_store():
            st.session_state.chat_history = []
            st.session_state.documents_loaded = False
            st.session_state.total_chunks = 0
            st.session_state.uploaded_files = []
            st.session_state.total_prompt_tokens = 0
            st.session_state.total_answer_tokens = 0
            st.session_state.rated_messages = {}
            st.success("✅ Knowledge base cleared successfully!")
            st.rerun()
        else:
            st.info("No knowledge base to clear.")

    cached_count = get_cache_count()
    if st.button(f"🧹 Clear Response Cache ({cached_count})", use_container_width=True):
        clear_cache()
        st.success("✅ Response cache cleared!")
        st.rerun()

    # ----- About Section -----
    st.markdown("---")
    st.subheader("ℹ️ About")
    st.markdown(f"""
    **IntelliQuery** is a Retrieval-Augmented
    Generation (RAG) system built with:
    - 🔗 LangChain Framework
    - 🗄️ FAISS Vector Database
    - 🤖 Ollama LLM ({selected_model})
    - 🔤 HuggingFace Embeddings
    - ⚡ SQLite Response Cache
    - 👍 User Feedback Loop

    *MCA Final Year Project*
    """)


# =========================================================================
# MAIN AREA — TABS
# =========================================================================
tab_chat, tab_search, tab_arch = st.tabs(
    ["💬 Chat", "🔍 Semantic Search Preview", "🏗️ Architecture"]
)


# =========================================================================
# TAB 1 — CHAT INTERFACE
# =========================================================================
with tab_chat:
    st.subheader("💬 Chat with Your Documents")

    # Show existing chat messages
    for i, message in enumerate(st.session_state.chat_history):
        if message["role"] == "user":
            with st.chat_message("user"):
                st.markdown(message["content"])
        else:
            with st.chat_message("assistant"):
                # Cache badge
                if message.get("cached", False):
                    st.markdown(
                        '<span class="cache-badge">⚡ Cached</span>',
                        unsafe_allow_html=True,
                    )

                st.markdown(message["content"])

                # Model badge
                model_used = message.get("model", "")
                if model_used:
                    st.caption(f"Model: {model_used}")

                # Token info
                pt = message.get("prompt_tokens", 0)
                at = message.get("answer_tokens", 0)
                if pt or at:
                    st.markdown(
                        f'<span class="token-badge">Prompt ≈{pt} tokens</span>'
                        f'<span class="token-badge">Answer ≈{at} tokens</span>',
                        unsafe_allow_html=True,
                    )

                # Show source documents if available
                if "sources" in message and message["sources"]:
                    with st.expander("📚 View Source References", expanded=False):
                        for j, source in enumerate(message["sources"]):
                            source_text = (
                                source.page_content[:300] + "..."
                                if len(source.page_content) > 300
                                else source.page_content
                            )
                            metadata = source.metadata
                            st.markdown(f"""
                            <div class="source-box">
                                <b>Source {j+1}</b>
                                ({metadata.get('source', 'Unknown')}
                                {f", Page {metadata['page']}" if 'page' in metadata else ''})<br>
                                {source_text}
                            </div>
                            """, unsafe_allow_html=True)

                # ----- Feedback Buttons -----
                msg_key = f"fb_{i}"
                prev_rating = st.session_state.rated_messages.get(i)
                col_up, col_down, _ = st.columns([1, 1, 8])
                with col_up:
                    up_label = "👍" if prev_rating != "up" else "👍 ✓"
                    if st.button(up_label, key=f"{msg_key}_up", disabled=(prev_rating is not None)):
                        store_feedback(
                            question="",
                            answer=message["content"][:200],
                            rating=1,
                            model=selected_model
                        )
                        st.session_state.rated_messages[i] = "up"
                        st.rerun()
                with col_down:
                    dn_label = "👎" if prev_rating != "down" else "👎 ✓"
                    if st.button(dn_label, key=f"{msg_key}_dn", disabled=(prev_rating is not None)):
                        store_feedback(
                            question="",
                            answer=message["content"][:200],
                            rating=-1,
                            model=selected_model
                        )
                        st.session_state.rated_messages[i] = "down"
                        st.rerun()

    # ----- Chat Input -----
    question = st.chat_input(
        "Ask a question about your documents...",
        disabled=False,
    )

    if question:
        # Display user message
        st.session_state.chat_history.append({
            "role": "user",
            "content": question,
        })
        with st.chat_message("user"):
            st.markdown(question)

        # Generate response through the RAG pipeline
        with st.chat_message("assistant"):
            with st.spinner("🔍 Searching knowledge base & generating response..."):
                # Build chat history for conversational memory
                history_for_rag = [
                    {"role": msg["role"], "content": msg["content"]}
                    for msg in st.session_state.chat_history[:-1]
                ]

                # Execute the RAG pipeline with selected model
                result = query_rag(
                    question,
                    chat_history=history_for_rag,
                    top_k=param_top_k,
                    temperature=param_temperature,
                    model_name=selected_model,
                )

                answer = result["answer"]
                sources = result.get("source_documents", [])
                p_tokens = result.get("prompt_tokens", 0)
                a_tokens = result.get("answer_tokens", 0)
                is_cached = result.get("cached", False)

                # Update session token counters
                st.session_state.total_prompt_tokens += p_tokens
                st.session_state.total_answer_tokens += a_tokens

                # Cache indicator
                if is_cached:
                    st.markdown(
                        '<span class="cache-badge">⚡ Cached</span>',
                        unsafe_allow_html=True,
                    )

                # Display the answer
                st.markdown(answer)

                # Model info
                st.caption(f"Model: {selected_model}")

                # Token usage badge
                if p_tokens or a_tokens:
                    st.markdown(
                        f'<span class="token-badge">Prompt ≈{p_tokens} tokens</span>'
                        f'<span class="token-badge">Answer ≈{a_tokens} tokens</span>',
                        unsafe_allow_html=True,
                    )

                # Display source references
                if sources:
                    with st.expander("📚 View Source References", expanded=False):
                        for j, source in enumerate(sources):
                            source_text = (
                                source.page_content[:300] + "..."
                                if len(source.page_content) > 300
                                else source.page_content
                            )
                            metadata = source.metadata
                            st.markdown(f"""
                            <div class="source-box">
                                <b>Source {j+1}</b>
                                ({metadata.get('source', 'Unknown')}
                                {f", Page {metadata['page']}" if 'page' in metadata else ''})<br>
                                {source_text}
                            </div>
                            """, unsafe_allow_html=True)

                # Save to chat history
                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources,
                    "prompt_tokens": p_tokens,
                    "answer_tokens": a_tokens,
                    "cached": is_cached,
                    "model": selected_model,
                })
                st.rerun()  # Refresh to show the new message and update token counts


# =========================================================================
# TAB 2 — SEMANTIC SEARCH PREVIEW
# =========================================================================
with tab_search:
    st.subheader("🔍 Semantic Search Preview")
    st.caption(
        "Test retrieval without calling the LLM — see which document chunks "
        "are most similar to your query."
    )

    search_query = st.text_input("Enter a search query:", key="sem_search_input")
    if st.button("Search", key="sem_search_btn") and search_query:
        with st.spinner("Searching FAISS index..."):
            previews = semantic_search_preview(
                search_query, top_k=param_top_k
            )
        if previews:
            for idx, p in enumerate(previews):
                page_info = f", Page {p['page']}" if p["page"] else ""
                st.markdown(f"""
                <div class="preview-chunk">
                    <b>#{idx+1}</b> — Score: <code>{p['score']}</code>
                    &nbsp; ({p['source']}{page_info})<br>
                    {p['content'][:400]}{'...' if len(p['content']) > 400 else ''}
                </div>
                """, unsafe_allow_html=True)
        else:
            st.info("No results. Make sure you have indexed documents first.")


# =========================================================================
# TAB 3 — ARCHITECTURE VISUALIZATION
# =========================================================================
with tab_arch:
    st.subheader("🏗️ System Architecture")
    st.caption("High-level architecture of the IntelliQuery RAG pipeline.")

    st.markdown("""
```
┌─────────────────────────────────────────────────────────────────────┐
│                     IntelliQuery Architecture                      │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│   ┌──────────────┐     ┌──────────────────┐     ┌──────────────┐   │
│   │  PDF / TXT   │────▶│  Text Chunking   │────▶│  Embedding   │   │
│   │  Upload      │     │  (Recursive      │     │  Generation  │   │
│   │  (Streamlit) │     │   Splitter)       │     │  (MiniLM)    │   │
│   └──────────────┘     └──────────────────┘     └──────┬───────┘   │
│                                                         │           │
│                                                         ▼           │
│                                                  ┌──────────────┐   │
│                                                  │  FAISS       │   │
│                                                  │  Vector DB   │   │
│                                                  └──────┬───────┘   │
│                                                         │           │
│   ┌──────────────┐     ┌──────────────────┐             │           │
│   │  User Query  │────▶│  Semantic        │◀────────────┘           │
│   │  (Chat UI)   │     │  Retrieval       │                         │
│   └──────────────┘     │  (Top-K ANN)     │                         │
│                         └────────┬─────────┘                         │
│                                  │                                   │
│            ┌─────────────────────┤                                   │
│            ▼                     ▼                                   │
│   ┌──────────────┐     ┌──────────────────┐                         │
│   │  SQLite      │     │  Prompt Template │                         │
│   │  Cache Check │     │  (Context +      │                         │
│   └──────┬───────┘     │   Chat History)  │                         │
│          │              └────────┬─────────┘                         │
│          │                       │                                   │
│          │ (hit)                 ▼                                   │
│          │              ┌──────────────────┐     ┌──────────────┐   │
│          │              │  Ollama LLM      │────▶│  Streamlit   │   │
│          └─────────────▶│  (Multi-Model)   │     │  Response +  │   │
│                         └──────────────────┘     │  Feedback    │   │
│                                                  └──────────────┘   │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

**Module Breakdown:**

| # | Module | Description | Technology |
|---|--------|-------------|------------|
| 1 | Data Ingestion | Upload & parse PDF/TXT files | PyPDF, Streamlit |
| 2 | Text Chunking | Split documents into semantic chunks | RecursiveCharacterTextSplitter |
| 3 | Embedding Generation | Convert text → 384-dim vectors | HuggingFace all-MiniLM-L6-v2 |
| 4 | Vector Storage | Store & retrieve embeddings | FAISS (Facebook AI) |
| 5 | Retrieval Engine | Semantic similarity search (ANN) | FAISS Retriever |
| 6 | RAG Pipeline | Context-augmented LLM generation | LangChain RetrievalQA |
| 7 | User Interface | Interactive chat & management UI | Streamlit |
| 8 | Response Cache | SQLite-backed answer caching | sqlite3 |
| 9 | Feedback Loop | User thumbs-up/down on answers | SQLite + Streamlit |
| 10 | Multi-Model | Switchable Ollama LLMs | Ollama API |
    """)


# =========================================================================
# FOOTER
# =========================================================================
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #90A4AE; font-size: 0.85rem;">
    <b>IntelliQuery</b> — AI-Powered Retrieval-Augmented Knowledge Assistant<br>
    Built with LangChain • FAISS • Ollama • Streamlit<br>
    MCA Final Year Project © 2026
</div>
""", unsafe_allow_html=True)
