# IntelliQuery: An AI-Powered Retrieval-Augmented Knowledge Assistant Using LangChain

**MCA Final Year Project — 2025-2026**

---

## 1. Introduction

The rapid growth of digital documents across academic, corporate, and research domains has created an unprecedented challenge: while information is abundant, extracting precise, relevant answers from large document collections remains a tedious and cognitively demanding task. Traditional search tools rely on keyword matching, which fundamentally fails to understand the semantic intent behind a user's question. On the other hand, modern Large Language Models (LLMs) like GPT and LLaMA possess remarkable natural language understanding abilities but are constrained by static training data — they cannot access private, domain-specific, or recently created documents.

Retrieval-Augmented Generation (RAG) has emerged as a powerful paradigm that bridges this gap. RAG systems combine the precision of information retrieval with the generative fluency of LLMs, enabling AI assistants to produce answers that are factually grounded in the user's own documents rather than relying on potentially outdated or hallucinated knowledge.

**IntelliQuery** is a full-stack, locally deployable, AI-powered Retrieval-Augmented Knowledge Assistant designed and developed as an MCA Final Year Project. It allows users to upload PDF and TXT documents, automatically indexes them using transformer-based semantic embeddings stored in a high-performance vector database, and provides intelligent, context-aware answers to natural language questions through a conversational chat interface. The entire system runs locally on the user's machine — no data leaves the user's device, ensuring complete privacy and data sovereignty.

---

## 2. About the Project

IntelliQuery is a modular, end-to-end Retrieval-Augmented Generation (RAG) system built using Python that transforms static document collections into an interactive, queryable knowledge base. The project comprises 10 interconnected modules spanning document ingestion, semantic indexing, intelligent retrieval, LLM-powered answer generation, response caching, user feedback collection, and an interactive web-based user interface.

### 2.1 Core RAG Pipeline

At its heart, IntelliQuery implements a six-stage RAG pipeline:

1. **Data Ingestion Module (Module 1):** Users upload PDF or TXT files through the Streamlit web interface. PDF files are parsed page-by-page using the PyPDF library, preserving page number metadata for citation tracking. TXT files are read as single documents. Each file is converted into LangChain `Document` objects carrying metadata including the source filename, page number, and file type. This metadata is carried through every subsequent stage and ultimately appears in the inline citations shown to the user.

2. **Text Chunking Module (Module 2):** Raw documents are typically too large to fit within an LLM's context window or to produce meaningful embeddings. IntelliQuery uses LangChain's `RecursiveCharacterTextSplitter` to divide documents into smaller, semantically coherent chunks. The splitter hierarchically attempts to break text at natural boundaries — first at double newlines (paragraphs), then single newlines, then sentences, and finally at word boundaries. The default chunk size is 1000 characters with a 200-character overlap between consecutive chunks to prevent loss of context at chunk boundaries. Both chunk size and overlap are user-configurable through sidebar sliders in the UI.

3. **Embedding Generation Module (Module 3):** Each text chunk is transformed into a 384-dimensional dense vector representation using the HuggingFace `all-MiniLM-L6-v2` Sentence Transformer model. This model maps semantically similar sentences to nearby points in the vector space, enabling meaning-based retrieval rather than simple keyword matching. The embedding model runs entirely on the CPU, requiring no GPU hardware.

4. **Vector Storage Module (Module 4):** The generated embeddings are stored in a FAISS (Facebook AI Similarity Search) vector database. FAISS, developed by Meta AI Research, provides highly optimized Approximate Nearest Neighbor (ANN) search algorithms that enable sub-linear time similarity lookups even across millions of vectors. The vector index is persisted to disk (in the `data/faiss_index/` directory) for reuse across sessions. The system supports incremental indexing — users can upload additional documents at any time, and new chunks are appended to the existing index without requiring a full rebuild.

5. **Retrieval Engine (Module 5):** When a user submits a question, the query text is converted into an embedding using the same `all-MiniLM-L6-v2` model. FAISS then performs a cosine similarity search to identify the top-k most semantically similar document chunks. The default top-k value is 4 but is adjustable through the UI. A standalone Semantic Search Preview feature allows users to inspect retrieval results without invoking the LLM, useful for debugging and understanding how the retrieval engine interprets queries.

6. **RAG Pipeline & LLM Integration (Module 6):** The retrieved document chunks are formatted with inline source labels (e.g., `[Source: document.pdf, Page 3]`) and injected into a carefully engineered prompt template along with the user's question and summarized conversation history. This augmented prompt is sent to the Ollama-served LLM, which generates a contextually grounded response. The LangChain `RetrievalQA` chain orchestrates the entire retriever-to-LLM flow. The prompt explicitly instructs the LLM to include inline citations in the format `[Source: filename, Page N]` so users can verify every claim against the original document.

### 2.2 Advanced Features

Beyond the core RAG pipeline, IntelliQuery implements several advanced capabilities:

7. **Multi-Model Support (Module 7):** The system supports five switchable Ollama LLM models — `qwen3-next:80b-cloud`, `deepseek-v3.1:671b-cloud`, `gpt-oss:120b-cloud`, `gpt-oss:20b-cloud`, and `llama3.2:latest`. Users can switch models from the sidebar dropdown at any time. If the Ollama server reports additional locally available models, they are automatically merged into the selection list. Different models offer different trade-offs between speed, accuracy, and reasoning depth.

8. **Response Caching (Module 8):** To avoid redundant LLM calls for repeated or similar questions, IntelliQuery implements a SQLite-backed response cache. Each query is hashed using SHA-256 based on the combination of question text, model name, temperature, and top-k value. On a cache hit, the cached answer is returned instantly without calling the LLM, dramatically reducing response latency and computational cost. The cache can be cleared from the UI at any time. Every query (cached or fresh) is also logged in a query audit table with latency, token usage, and cache-hit metadata for analytics.

9. **User Feedback Loop (Module 9):** Each assistant response displays thumbs-up (👍) and thumbs-down (👎) buttons. User feedback is stored in the SQLite database with the question, answer text, rating, and timestamp. Aggregate feedback statistics (total positive and negative ratings) are displayed in the sidebar. This feedback loop provides a foundation for future model fine-tuning, prompt optimization, and quality monitoring.

10. **Conversation Summarization:** For long multi-turn conversations, sending the entire chat history to the LLM would exceed the context window and degrade response quality. IntelliQuery implements a sliding-window extractive summarization strategy: the most recent 6 messages are preserved verbatim for immediate conversational context, while older messages are truncated to 100 characters each to retain topical continuity without consuming excessive tokens.

11. **Inline Citations with Page Numbers:** Every retrieved chunk is formatted with its source filename and page number before being passed to the LLM. The prompt template instructs the LLM to include inline citations (e.g., `[Source: report.pdf, Page 7]`) so users can trace every claim in the response back to the original document. For TXT files (which have no page structure), the page field is marked as "-".

12. **Conversational Memory:** The system maintains a persistent chat history within the Streamlit session. Each new query includes the summarized conversation context, enabling multi-turn follow-up questions such as "Can you elaborate on that?" or "What about the second point?" without the user needing to repeat prior context.

13. **Ollama Health Check:** Before processing any query, the system pings the Ollama API (`/api/tags` endpoint) to verify connectivity and enumerate available models. Connection status and available model count are displayed in the sidebar. If Ollama is unreachable, the user receives a clear error message rather than a cryptic exception.

14. **Token Usage Estimation & Display:** The system estimates prompt and answer token counts (using a word-based approximation of ~0.75 tokens per character) for every query. Per-message token badges are displayed inline, and cumulative session totals are shown in the sidebar, giving users visibility into resource consumption.

15. **Chat Export (TXT & PDF):** Users can export the entire conversation history as a plain-text `.txt` file or a formatted `.pdf` file. The PDF is generated using the `fpdf2` library with automatic Unicode-to-ASCII sanitization to handle special characters from LLM responses (em dashes, smart quotes, non-breaking hyphens, etc.).

16. **Semantic Search Preview:** A dedicated tab allows users to test the retrieval engine in isolation — entering a query shows the top-k most similar chunks along with their similarity scores, source filenames, and page numbers, without invoking the LLM. This is useful for understanding retrieval behavior, tuning parameters, and debugging.

17. **Adjustable RAG Parameters:** Four sidebar sliders give users real-time control over pipeline behavior:
    - **LLM Temperature** (0.0-1.0): Controls response creativity vs. factuality.
    - **Top-K Chunks** (1-10): Number of retrieved context chunks.
    - **Chunk Size** (200-3000 chars): Size of text segments during document processing.
    - **Chunk Overlap** (0-500 chars): Overlap between consecutive chunks.

18. **Progress Bar for Document Processing:** During document upload and indexing, a real-time progress bar displays the current processing stage (loading, chunking, embedding, indexing) with per-file status messages, providing clear feedback during potentially time-consuming operations.

19. **Architecture Visualization:** A dedicated tab displays the complete system architecture as an ASCII diagram along with a module breakdown table, serving as both documentation and a presentation aid.

20. **Dark-Mode Compatible UI:** All custom CSS styling uses `rgba()` semi-transparent backgrounds and inherited text colors, ensuring full readability in both Streamlit's light and dark themes.

---

## 3. Existing System

Existing approaches to document-based question answering fall into the following categories:

1. **Keyword-Based Search Engines:** Traditional search tools (e.g., Windows Search, grep, basic PDF viewers with Ctrl+F) rely on exact keyword matching. Users must know the precise terms used in the document, and results are returned as raw document locations without any synthesis or summarization.

2. **Cloud-Based AI Assistants:** Services like ChatGPT, Google Gemini, and Microsoft Copilot offer conversational question answering but operate on their pre-trained knowledge base. Users must manually copy-paste document content into the chat window, which is impractical for large documents and raises significant data privacy concerns as content is transmitted to third-party servers.

3. **Proprietary Enterprise Search Platforms:** Solutions like Elasticsearch, Coveo, and Microsoft SharePoint Syntex offer enterprise-grade document search. However, they require expensive licensing, complex infrastructure setup, dedicated IT administration, and are often overkill for individual researchers or small teams.

4. **Basic RAG Implementations:** Open-source RAG tutorials and prototypes (e.g., LangChain quickstart examples) demonstrate the fundamental concept but typically lack production features such as conversational memory, response caching, multi-model support, user feedback mechanisms, citation tracking, and a polished user interface.

---

## 4. Drawbacks of the Existing System

| #   | Drawback                                                                                                                                                                                                                                                                                                                                 | Impact                                                                     |
| --- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------- |
| 1   | **No Semantic Understanding:** Keyword-based systems cannot understand synonyms, paraphrases, or the semantic intent behind a query. Searching for "revenue growth" will not retrieve paragraphs discussing "increase in sales income."                                                                                                  | Users miss relevant information and get frustrated by irrelevant results.  |
| 2   | **Data Privacy Risks:** Cloud-based AI assistants (ChatGPT, Gemini) require uploading sensitive documents to third-party servers. Organizations handling confidential research, legal documents, medical records, or proprietary business data cannot use these services without violating data protection policies (GDPR, HIPAA, etc.). | Severe legal and compliance risks; unusable for sensitive domains.         |
| 3   | **No Contextual Grounding:** General-purpose LLMs generate answers from pre-trained knowledge, which may be outdated, inaccurate, or completely fabricated (hallucination). Without grounding in specific documents, the user has no way to verify the accuracy of the response.                                                         | Unreliable answers that cannot be traced to authoritative sources.         |
| 4   | **No Conversational Memory:** Traditional search systems treat each query independently. Users cannot ask follow-up questions like "Tell me more about the second point" or "How does this relate to what you said earlier?"                                                                                                             | Cumbersome interaction requiring repeated context specification.           |
| 5   | **High Cost and Infrastructure Overhead:** Enterprise search platforms require expensive licensing (often $10,000+/year), cloud infrastructure, and dedicated IT staff for deployment and maintenance.                                                                                                                                   | Inaccessible to individual researchers, students, and small organizations. |
| 6   | **No Citation or Traceability:** Most existing systems either return full documents (leaving the user to find the relevant section) or generate answers without any reference to the source material.                                                                                                                                    | Users cannot verify the accuracy of answers or locate original passages.   |
| 7   | **No Caching or Efficiency Optimization:** Existing basic RAG prototypes invoke the LLM for every query, even repeated ones, wasting computational resources and introducing unnecessary latency.                                                                                                                                        | Slow response times and excessive resource consumption.                    |
| 8   | **No User Feedback Mechanism:** Existing systems provide no way for users to rate the quality of responses, making it impossible to measure system effectiveness or identify areas for improvement.                                                                                                                                      | No pathway for quality monitoring or system evolution.                     |
| 9   | **Single Model Lock-In:** Most systems are hardcoded to use a single LLM. Users cannot experiment with different models to find the best trade-off between speed, cost, and quality for their specific use case.                                                                                                                         | Inflexibility and inability to leverage newer or specialized models.       |

---

## 5. Proposed System

**IntelliQuery** is proposed as a comprehensive, locally deployable, privacy-preserving AI-powered knowledge assistant that addresses every drawback of existing systems. The proposed system implements:

1. **Semantic Retrieval:** Unlike keyword-based search, IntelliQuery uses transformer-based semantic embeddings (HuggingFace `all-MiniLM-L6-v2`) to understand the meaning behind queries and documents. A query about "company earnings" will correctly retrieve content discussing "quarterly revenue" or "financial performance" even if those exact keywords are absent.

2. **Document-Grounded Generation:** All LLM responses are grounded in the user's uploaded documents through the RAG architecture. The LLM is explicitly instructed to use only the retrieved context and to acknowledge when information is insufficient, dramatically reducing hallucination.

3. **Inline Citation System:** Every response includes inline citations in the format `[Source: filename, Page N]`, enabling users to trace every claim back to the original document for verification.

4. **Complete Local Deployment:** The entire system — embedding model, vector database, LLM (via Ollama), caching database, and web interface — runs on the user's local machine. No data is transmitted to any external server, ensuring 100% data privacy and sovereignty.

5. **Multi-Model Flexibility:** Users can switch between five different Ollama models from the UI, enabling experimentation with different model sizes, architectures, and capabilities without any code changes.

6. **Intelligent Response Caching:** A SHA-256-hashed SQLite cache eliminates redundant LLM calls for repeated queries, reducing latency from seconds to milliseconds and conserving computational resources.

7. **Conversational Memory with Summarization:** A sliding-window summarization strategy maintains conversational context across multiple turns without overwhelming the LLM's context window.

8. **User Feedback Loop:** Thumbs-up/down ratings on every response, stored in a persistent database, provide a foundation for quality monitoring and future system optimization.

9. **Fully Adjustable Parameters:** Temperature, top-k, chunk size, and chunk overlap are all user-configurable in real-time through the sidebar UI, enabling fine-tuning for different document types and use cases.

10. **Professional Chat Export:** Complete conversation transcripts can be exported as TXT or PDF files for documentation, reporting, or sharing.

---

## 6. Advantages of the Proposed System over the Existing System

| #   | Advantage                                 | Description                                                                                                                                                                                                                                                                                                                                                                                                    |
| --- | ----------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1   | **Complete Data Privacy**                 | The entire system runs locally on the user's machine. Documents, queries, embeddings, and LLM responses never leave the device. This makes IntelliQuery suitable for handling confidential research data, legal documents, medical records, financial reports, and proprietary business information — domains where cloud-based solutions are prohibited by compliance regulations (GDPR, HIPAA, FERPA, etc.). |
| 2   | **Zero Data Leakage Risk**                | Unlike ChatGPT or Gemini which transmit data to third-party servers (where it may be used for model training or stored indefinitely), IntelliQuery's local-only architecture guarantees zero data leakage. There are no API keys, no cloud accounts, and no network transmission of sensitive content.                                                                                                         |
| 3   | **Semantic Understanding**                | Transformer-based embeddings understand meaning, not just keywords. IntelliQuery retrieves semantically relevant content even when the user's query uses different vocabulary than the document, significantly improving recall and precision over keyword-based systems.                                                                                                                                      |
| 4   | **Document-Grounded, Verifiable Answers** | Every response is anchored in the user's uploaded documents with inline citations. Users can verify every claim against the original source, eliminating the trust deficit inherent in general-purpose LLM responses.                                                                                                                                                                                          |
| 5   | **No Recurring Costs**                    | IntelliQuery uses entirely free, open-source components — no paid APIs, no subscription fees, no cloud compute charges. The only requirement is a local machine capable of running the Ollama LLM.                                                                                                                                                                                                             |
| 6   | **Multi-Model Flexibility**               | Users can switch between 5 different LLM models at runtime, choosing the optimal balance between response quality, speed, and resource consumption for their specific task.                                                                                                                                                                                                                                    |
| 7   | **Intelligent Caching**                   | SHA-256 response caching eliminates redundant LLM invocations. Repeated queries are answered in milliseconds instead of seconds, reducing computational cost and improving user experience.                                                                                                                                                                                                                    |
| 8   | **Conversational Context**                | Sliding-window conversation summarization enables natural multi-turn dialogues. Users can ask follow-up questions, request elaboration, or steer the conversation without manually restating prior context.                                                                                                                                                                                                    |
| 9   | **User Feedback for Quality Monitoring**  | The thumbs-up/down feedback mechanism provides quantitative data on response quality, enabling systematic identification of failure modes and tracking of system improvement over time.                                                                                                                                                                                                                        |
| 10  | **Full Auditability**                     | Every query is logged in the SQLite audit database with timestamp, model used, temperature, top-k value, token counts, latency, and cache-hit status, providing a complete audit trail for compliance and analysis.                                                                                                                                                                                            |
| 11  | **Offline Capability**                    | Once the Ollama model is downloaded, IntelliQuery operates without an internet connection, making it suitable for air-gapped environments, field deployments, and areas with limited connectivity.                                                                                                                                                                                                             |
| 12  | **Transparent and Open Source**           | The entire codebase is transparent and modifiable. Users can inspect, audit, and customize every component — unlike proprietary black-box solutions.                                                                                                                                                                                                                                                           |

---

## 7. Future Enhancements

1. **Multi-Format Document Support:** Extend document ingestion to support DOCX (Microsoft Word), XLSX (Excel), PPTX (PowerPoint), HTML web pages, Markdown files, and CSV datasets, making IntelliQuery a universal knowledge assistant.

2. **OCR Integration for Scanned Documents:** Integrate Optical Character Recognition (Tesseract OCR) to handle scanned PDF documents and images containing text, significantly expanding the range of processable documents.

3. **Advanced Retrieval Strategies:** Implement Hypothetical Document Embeddings (HyDE), where the LLM first generates a hypothetical answer and then retrieves documents similar to that answer, improving retrieval accuracy for complex questions.

4. **Multi-User Authentication:** Add user authentication and role-based access control (RBAC) so multiple users can maintain separate knowledge bases with different permission levels in a shared deployment.

5. **Fine-Tuning on Feedback Data:** Leverage the collected thumbs-up/down feedback to perform Reinforcement Learning from Human Feedback (RLHF) or prompt optimization, automatically improving response quality over time.

6. **Knowledge Graph Integration:** Build a knowledge graph from extracted entities and relationships within documents, enabling structured reasoning and more precise answers to complex, multi-hop questions.

7. **Automated Document Summarization:** Generate automatic summaries of uploaded documents upon ingestion, providing users with a quick overview before they begin querying.

8. **Voice Input and Output:** Integrate speech-to-text (Whisper) for voice-based queries and text-to-speech for spoken responses, enabling hands-free interaction for accessibility and convenience.

9. **GPU-Accelerated Embeddings and Retrieval:** Add support for CUDA-accelerated embedding generation and FAISS GPU indexing to dramatically improve processing speed for very large document collections (100,000+ pages).

10. **Cloud Deployment Option:** Package IntelliQuery as a Docker container with an optional cloud deployment mode (AWS/Azure/GCP) for organizations that want centralized access while maintaining control over their data.

11. **Evaluation Dashboard:** Build an automated evaluation module using RAGAS (RAG Assessment) metrics — Faithfulness, Answer Relevancy, Context Precision, and Context Recall — to quantitatively measure and track system performance.

12. **Multi-Language Support:** Extend embedding and retrieval to support documents in multiple languages (Hindi, Tamil, French, German, etc.) using multilingual Sentence Transformer models.

---

## 8. Technologies Used

| #   | Technology                            | Version  | Purpose                                                                         | Category         |
| --- | ------------------------------------- | -------- | ------------------------------------------------------------------------------- | ---------------- |
| 1   | **Python**                            | 3.9+     | Core programming language                                                       | Language         |
| 2   | **LangChain**                         | 1.2.10   | RAG pipeline orchestration, chain construction, prompt management               | AI Framework     |
| 3   | **LangChain Community**               | 0.0.10+  | Ollama LLM integration, FAISS vector store wrapper                              | AI Framework     |
| 4   | **FAISS (faiss-cpu)**                 | 1.13.2   | High-performance vector database with Approximate Nearest Neighbor (ANN) search | Vector Database  |
| 5   | **Ollama**                            | Latest   | Local LLM inference server supporting multiple models                           | LLM Runtime      |
| 6   | **HuggingFace Sentence Transformers** | 2.2.2+   | `all-MiniLM-L6-v2` model for 384-dimensional semantic embeddings                | Embeddings       |
| 7   | **Streamlit**                         | 1.54.0   | Interactive web-based user interface with chat, sliders, uploads                | Frontend         |
| 8   | **PyPDF**                             | 3.17.0+  | PDF document text extraction with page-level metadata                           | Document Parsing |
| 9   | **SQLite3**                           | Built-in | Response caching, user feedback storage, query audit logging                    | Database         |
| 10  | **fpdf2**                             | 2.8.6    | PDF generation for chat transcript export                                       | Export           |
| 11  | **Requests**                          | Built-in | HTTP client for Ollama health check API calls                                   | Networking       |

### Model Specifications

| Model                      | Type                           | Purpose                               |
| -------------------------- | ------------------------------ | ------------------------------------- |
| `all-MiniLM-L6-v2`         | Sentence Transformer (384-dim) | Document & query embedding generation |
| `gpt-oss:120b-cloud`       | Large Language Model (default) | Context-aware answer generation       |
| `deepseek-v3.1:671b-cloud` | Large Language Model           | High-capacity reasoning               |
| `qwen3-next:80b-cloud`     | Large Language Model           | Multilingual understanding            |
| `gpt-oss:20b-cloud`        | Large Language Model           | Fast, lightweight responses           |
| `llama3.2:latest`          | Large Language Model           | Open-source general purpose           |

### Architecture Pattern

- **Design Pattern:** Modular Pipeline Architecture (10 modules)
- **AI Pattern:** Retrieval-Augmented Generation (RAG)
- **Deployment:** Fully local, zero-cloud, privacy-preserving
- **Database:** Dual-database (FAISS for vectors, SQLite for structured data)
- **Interface:** Single-page reactive web application (Streamlit)

---

_IntelliQuery — MCA Final Year Project © 2026_
