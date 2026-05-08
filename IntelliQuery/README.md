# IntelliQuery: AI-Powered Retrieval-Augmented Knowledge Assistant

> **An Intelligent Document-Based Question Answering System Using LangChain, FAISS, and Ollama**

> **MCA Final Year Project — 2025-2026**

---

## Table of Contents

1. [Project Abstract](#1-project-abstract)
2. [Problem Statement](#2-problem-statement)
3. [Objectives](#3-objectives)
4. [System Architecture](#4-system-architecture)
5. [Tech Stack](#5-tech-stack)
6. [Project Structure](#6-project-structure)
7. [Setup Instructions](#7-setup-instructions)
8. [How to Run](#8-how-to-run)
9. [Module Descriptions](#9-module-descriptions)
10. [Future Scope](#10-future-scope)
11. [Viva Questions & Answers](#11-viva-questions--answers)
12. [PPT Slide Content](#12-ppt-slide-content)

---

## 1. Project Abstract

**IntelliQuery** is an AI-powered Retrieval-Augmented Knowledge Assistant designed to provide intelligent, context-aware answers to user queries based on uploaded documents. The system implements a Retrieval-Augmented Generation (RAG) architecture using the LangChain framework, FAISS vector database, and a large language model served through Ollama.

Users can upload PDF and TXT documents, which are automatically parsed, segmented into semantically meaningful chunks, and converted into high-dimensional vector embeddings using HuggingFace Sentence Transformers. These embeddings are stored in a FAISS (Facebook AI Similarity Search) vector database, enabling efficient semantic similarity search.

When a user poses a question, the system performs a vector similarity search to retrieve the most relevant document chunks. These chunks are then passed as context to the Ollama-served large language model (gpt-oss:120b-cloud), which generates a precise, contextually grounded response. This approach ensures that the LLM's responses are factually anchored in the uploaded documents rather than relying solely on pretrained knowledge.

The system features a Streamlit-based web interface that provides a chat-style interaction model, document management capabilities, source reference display, and conversational history. The modular pipeline architecture — comprising data ingestion, text chunking, embedding generation, vector storage, retrieval engine, and response generation modules — ensures maintainability, extensibility, and separation of concerns.

IntelliQuery demonstrates the practical application of transformer-based semantic embeddings, approximate nearest neighbor search, and retrieval-augmented generation in building intelligent information retrieval systems.

**(250 words)**

---

## 2. Problem Statement

In today's information-rich world, organizations and individuals accumulate vast quantities of documents — research papers, reports, manuals, and textbooks — yet extracting specific, actionable information from these documents remains a time-consuming and cognitively demanding task. Traditional keyword-based search systems often fail to understand the semantic intent behind user queries, returning irrelevant or incomplete results.

Furthermore, while Large Language Models (LLMs) possess impressive natural language understanding capabilities, they are limited by their training data cutoff and cannot access domain-specific or private document collections. This creates a critical gap between the knowledge embedded in organizational documents and the ability to efficiently retrieve and synthesize that knowledge.

**IntelliQuery addresses this problem** by implementing a Retrieval-Augmented Generation (RAG) system that bridges the gap between document repositories and intelligent question answering. The system enables users to upload their own documents, automatically indexes them using semantic vector embeddings, and provides accurate, context-aware answers grounded in the uploaded content.

---

## 3. Objectives

1. **Design and implement** a modular Retrieval-Augmented Generation (RAG) pipeline for document-based question answering.
2. **Develop** a Data Ingestion Module capable of parsing PDF and TXT documents.
3. **Implement** intelligent text chunking with contextual overlap for semantic coherence.
4. **Generate** transformer-based semantic vector embeddings using HuggingFace Sentence Transformers.
5. **Build** a FAISS vector database for efficient semantic similarity search.
6. **Integrate** an LLM (via Ollama) for context-aware response generation.
7. **Create** an intuitive Streamlit-based web interface with chat functionality.
8. **Support** multiple document uploads and incremental knowledge base construction.
9. **Display** source references for answer traceability and verification.
10. **Ensure** the system runs entirely locally without requiring paid API services.

---

## 4. System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    IntelliQuery Architecture                     │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  ┌──────────┐    ┌──────────────┐    ┌──────────────────────┐  │
│  │  User     │───▶│  Streamlit   │───▶│  Document Loader     │  │
│  │  Upload   │    │  Interface   │    │  (PDF / TXT Parser)  │  │
│  └──────────┘    └──────┬───────┘    └──────────┬───────────┘  │
│                         │                        │              │
│                         │                        ▼              │
│                         │            ┌──────────────────────┐  │
│                         │            │  Text Chunking       │  │
│                         │            │  (RecursiveCharSplit) │  │
│                         │            └──────────┬───────────┘  │
│                         │                        │              │
│                         │                        ▼              │
│                         │            ┌──────────────────────┐  │
│                         │            │  Embedding Generator  │  │
│                         │            │  (HuggingFace)        │  │
│                         │            └──────────┬───────────┘  │
│                         │                        │              │
│                         │                        ▼              │
│                         │            ┌──────────────────────┐  │
│                         │            │  FAISS Vector Store   │  │
│                         │            │  (Similarity Search)  │  │
│                         │            └──────────┬───────────┘  │
│                         │                        │              │
│  ┌──────────┐           │                        │              │
│  │  User     │──────────┘                        │              │
│  │  Query    │─────────────────────┐             │              │
│  └──────────┘                      │             │              │
│                                    ▼             ▼              │
│                         ┌──────────────────────────────────┐   │
│                         │     RAG Pipeline (LangChain)      │   │
│                         │  Query → Retriever → LLM → Answer │   │
│                         └──────────┬───────────────────────┘   │
│                                    │                            │
│                                    ▼                            │
│                         ┌──────────────────────┐               │
│                         │  Ollama LLM           │               │
│                         │  (gpt-oss:120b-cloud) │               │
│                         └──────────┬───────────┘               │
│                                    │                            │
│                                    ▼                            │
│                         ┌──────────────────────┐               │
│                         │  Contextual Answer    │               │
│                         │  + Source References   │               │
│                         └──────────────────────┘               │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

### Architecture Explanation

The IntelliQuery system follows a **Modular Pipeline Architecture** consisting of six interconnected modules:

1. **Data Ingestion Module**: Accepts PDF and TXT file uploads through the Streamlit interface. PDF files are parsed using PyPDF to extract text from each page. TXT files are read directly. Each document is wrapped in a LangChain `Document` object with metadata (source filename, page number, file type).

2. **Text Chunking Module**: Large documents are split into smaller, manageable chunks using LangChain's `RecursiveCharacterTextSplitter`. The splitter attempts to break text at natural boundaries (paragraphs → sentences → words) while maintaining a configurable chunk size (1000 characters) and overlap (200 characters) to preserve contextual continuity.

3. **Embedding Generation Module**: Each text chunk is transformed into a 384-dimensional dense vector representation using the HuggingFace `all-MiniLM-L6-v2` Sentence Transformer model. These semantic embeddings capture the meaning of the text, enabling similarity-based retrieval rather than simple keyword matching.

4. **Vector Storage Module**: The generated embeddings are stored in a FAISS (Facebook AI Similarity Search) vector database. FAISS uses optimized Approximate Nearest Neighbor (ANN) algorithms for sub-linear time similarity search. The index is persisted to disk for reuse across sessions.

5. **Retrieval Engine**: When a user submits a query, it is converted to an embedding using the same model. FAISS performs a similarity search to find the top-k (default: 4) most semantically similar document chunks.

6. **RAG Pipeline**: The retrieved chunks are inserted into a custom prompt template alongside the user's question. This augmented prompt is sent to the Ollama LLM (gpt-oss:120b-cloud), which generates a contextually grounded response. The LangChain `RetrievalQA` chain orchestrates this entire flow.

---

## 5. Tech Stack

| Component        | Technology                        | Purpose                    |
| ---------------- | --------------------------------- | -------------------------- |
| Backend Language | Python 3.9+                       | Core programming language  |
| AI Framework     | LangChain                         | RAG pipeline orchestration |
| Vector Database  | FAISS                             | Semantic similarity search |
| LLM              | Ollama (gpt-oss:120b-cloud)       | Response generation        |
| Embeddings       | HuggingFace Sentence Transformers | Text-to-vector conversion  |
| Frontend         | Streamlit                         | Web-based user interface   |
| PDF Parsing      | PyPDF                             | Document text extraction   |

---

## 6. Project Structure

```
IntelliQuery/
│
├── app.py                  # Streamlit web interface (Module 7)
├── rag_pipeline.py         # RAG chain & Retrieval Engine (Modules 5 & 6)
├── document_loader.py      # Data Ingestion & Text Chunking (Modules 1 & 2)
├── vector_store.py         # Embeddings & FAISS Vector Storage (Modules 3 & 4)
├── requirements.txt        # Python dependencies
├── README.md               # Project documentation (this file)
└── data/                   # Directory for FAISS index persistence
    └── faiss_index/        # Auto-generated FAISS index files
```

---

## 7. Setup Instructions

### Prerequisites

- **Python 3.9 or higher** installed on your system
- **Ollama** installed and running locally
- **Git** (optional, for version control)

### Step-by-Step Setup

#### Step 1: Install Ollama

Download and install Ollama from [https://ollama.com](https://ollama.com)

After installation, pull the required model:

```bash
ollama pull gpt-oss:120b-cloud
```

Verify Ollama is running:

```bash
ollama list
```

#### Step 2: Clone / Navigate to the Project

```bash
cd IntelliQuery
```

#### Step 3: Create a Virtual Environment (Recommended)

```bash
python -m venv venv

# On Windows:
venv\Scripts\activate

# On macOS/Linux:
source venv/bin/activate
```

#### Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

#### Step 5: Verify Installation

```bash
python -c "import langchain; import faiss; import streamlit; print('All dependencies installed successfully!')"
```

---

## 8. How to Run

### Start the Application

Make sure Ollama is running in the background, then:

```bash
streamlit run app.py
```

The application will open in your default web browser at `http://localhost:8501`.

### Using IntelliQuery

1. **Upload Documents**: Use the sidebar to upload one or more PDF/TXT files.
2. **Process Documents**: Click "Process & Index Documents" to run the ingestion pipeline.
3. **Ask Questions**: Type your question in the chat input at the bottom.
4. **View Answers**: The AI will generate a contextual answer based on your documents.
5. **Check Sources**: Expand "View Source References" to see which document chunks were used.
6. **Clear Database**: Use the sidebar button to reset the knowledge base.

---

## 9. Module Descriptions

### Module 1: Data Ingestion (`document_loader.py`)

Handles the intake of raw documents. Supports PDF files (parsed via PyPDF page-by-page) and TXT files (read as UTF-8 text). Each document is converted into LangChain `Document` objects with metadata tags for source tracking.

### Module 2: Text Chunking (`document_loader.py`)

Implements `RecursiveCharacterTextSplitter` to segment large documents into chunks of 1000 characters with 200-character overlap. The recursive strategy preserves natural language boundaries for better semantic coherence.

### Module 3: Embedding Generation (`vector_store.py`)

Uses the `all-MiniLM-L6-v2` HuggingFace Sentence Transformer to convert text chunks into 384-dimensional dense vector embeddings. The model runs locally on CPU, requiring no API keys or paid services.

### Module 4: Vector Storage (`vector_store.py`)

Manages the FAISS vector database — creating, loading, updating, and clearing the index. Supports incremental document addition and persistent storage on disk.

### Module 5: Retrieval Engine (`rag_pipeline.py`)

Implements semantic similarity search over the FAISS index. Converts user queries into embeddings and retrieves the top-k most relevant chunks using cosine similarity.

### Module 6: RAG Pipeline (`rag_pipeline.py`)

Orchestrates the complete Retrieval-Augmented Generation flow using LangChain's `RetrievalQA` chain. Connects the retriever to the Ollama LLM with a custom prompt template for context-aware answer generation.

### Module 7: User Interface (`app.py`)

Streamlit-based web application with document upload, chat-style Q&A, source reference display, knowledge base status monitoring, and database management features.

---

## 10. Future Scope

1. **Multi-Format Document Support**: Extend ingestion to support DOCX, PPTX, CSV, and HTML documents.
2. **Advanced Retrieval Strategies**: Implement Hybrid Search (combining semantic and keyword-based retrieval) and Maximum Marginal Relevance (MMR) for more diverse results.
3. **Conversational Memory with Summarization**: Add long-term memory using LangChain's ConversationSummaryMemory for extended multi-turn dialogues.
4. **User Authentication & Multi-Tenancy**: Implement user accounts with separate knowledge bases per user.
5. **Cloud Deployment**: Deploy on AWS/GCP/Azure with scalable vector database solutions like Pinecone or Weaviate.
6. **Fine-Tuned Domain Models**: Fine-tune embedding models on domain-specific corpora for improved retrieval accuracy.
7. **Real-Time Document Monitoring**: Implement file watchers to auto-ingest new documents added to a designated folder.
8. **API Endpoint**: Expose the RAG pipeline as a REST API using FastAPI for integration with other applications.
9. **Evaluation Framework**: Add RAGAS-based evaluation metrics (faithfulness, answer relevancy, context precision) for automated quality assessment.
10. **Multi-Language Support**: Extend the system to handle documents and queries in multiple languages using multilingual transformer models.

---

## 11. Viva Questions & Answers

### Q1: What is Retrieval-Augmented Generation (RAG)?

**A:** RAG is a technique that enhances Large Language Model responses by retrieving relevant information from an external knowledge base before generating the answer. Instead of relying solely on the LLM's pretrained knowledge, RAG augments the prompt with contextually relevant document chunks retrieved via semantic similarity search. This grounds the LLM's response in factual, up-to-date information from the user's own documents.

### Q2: Why is RAG preferred over fine-tuning an LLM?

**A:** RAG is preferred because: (1) it doesn't require expensive retraining of the model, (2) the knowledge base can be updated dynamically by simply adding new documents, (3) it provides source traceability — we can show which documents the answer came from, and (4) it reduces hallucination by grounding responses in actual document content. Fine-tuning is static and resource-intensive.

### Q3: What is FAISS and why is it used?

**A:** FAISS (Facebook AI Similarity Search) is an open-source library developed by Meta for efficient similarity search and clustering of dense vectors. It uses optimized algorithms for Approximate Nearest Neighbor (ANN) search, enabling sub-linear time retrieval even on millions of vectors. In IntelliQuery, FAISS stores document chunk embeddings and performs fast semantic similarity search when a user submits a query.

### Q4: Explain the role of embeddings in this system.

**A:** Embeddings are dense vector representations of text that capture semantic meaning. In IntelliQuery, we use the HuggingFace `all-MiniLM-L6-v2` model to convert text chunks into 384-dimensional vectors. These vectors map semantically similar text to nearby points in vector space, enabling the system to find relevant content based on meaning rather than exact keyword matching.

### Q5: What is the `RecursiveCharacterTextSplitter` and why is it used?

**A:** It is a LangChain utility that splits text into chunks by recursively trying different separators in order of priority: paragraph breaks, line breaks, spaces, and then characters. This approach ensures chunks are split at natural language boundaries, preserving semantic coherence. The chunk overlap (200 characters) ensures information at boundaries isn't lost.

### Q6: What model is used for embeddings and why?

**A:** We use `all-MiniLM-L6-v2`, a distilled Sentence Transformer model. It was chosen because: (1) it's lightweight (80MB) and fast, (2) it produces high-quality 384-dimensional embeddings, (3) it runs locally on CPU without requiring a GPU, and (4) it's freely available through HuggingFace, requiring no API keys or paid services.

### Q7: How does the RetrievalQA chain work?

**A:** The RetrievalQA chain in LangChain orchestrates the RAG workflow: (1) it takes the user's query, (2) passes it to the retriever which searches FAISS for the top-k relevant chunks, (3) constructs a prompt by combining the retrieved context with the question using a prompt template, and (4) sends this augmented prompt to the LLM for answer generation. The "stuff" chain type means all retrieved chunks are concatenated and inserted into a single prompt.

### Q8: What is Ollama and how is it used here?

**A:** Ollama is an open-source tool for running large language models locally. In IntelliQuery, it serves the `gpt-oss:120b-cloud` model via a local API endpoint (http://localhost:11434). LangChain communicates with Ollama using the `langchain_community.llms.Ollama` class, sending augmented prompts and receiving generated text responses.

### Q9: What is the difference between semantic search and keyword search?

**A:** Keyword search looks for exact word matches and misses synonyms or paraphrased content. Semantic search converts both the query and documents into vector embeddings that capture meaning, then finds the closest vectors using distance metrics like cosine similarity. For example, a query about "vehicle" would match documents about "car" through semantic search but not keyword search.

### Q10: How does the chunk overlap help in retrieval?

**A:** Chunk overlap (200 characters in our system) ensures that information spanning two adjacent chunks isn't lost during splitting. If an important sentence falls at the boundary between two chunks, the overlap ensures that both chunks contain the full sentence, improving the chances that the retriever finds it during similarity search.

### Q11: What is the purpose of the prompt template in the RAG pipeline?

**A:** The prompt template structures the input to the LLM by clearly separating the retrieved context from the user's question. It instructs the LLM to answer based only on the provided context, reducing hallucination. It also provides behavioral guidelines — like admitting when information is insufficient — ensuring reliable and grounded responses.

### Q12: Can this system handle multiple documents?

**A:** Yes. IntelliQuery supports incremental knowledge base construction. When new documents are uploaded, their chunks are embedded and merged into the existing FAISS index using the `merge_from()` operation. This allows users to build a comprehensive knowledge base across multiple documents without reprocessing previously indexed content.

### Q13: What are the limitations of this system?

**A:** Key limitations include: (1) it depends on the quality of the input documents — poorly formatted PDFs may yield bad results, (2) the chunk size is fixed and may not be optimal for all document types, (3) the system cannot process images or tables within PDFs, (4) response quality depends on the LLM's capabilities, and (5) very large document collections may require more advanced indexing strategies.

### Q14: How is data persistence handled?

**A:** The FAISS vector index is saved to disk in the `data/faiss_index/` directory using FAISS's `save_local()` method. When the application restarts, it loads the existing index using `load_local()`. The chat history is maintained in Streamlit's session state (in-memory, per session). The clear database feature removes all persisted files.

### Q15: What is the significance of the temperature parameter in the LLM?

**A:** Temperature controls the randomness of the LLM's output. A lower temperature (0.3 in our system) makes the model more deterministic and focused, producing more factual and consistent answers — ideal for a knowledge retrieval system. A higher temperature would make responses more creative but less reliable, which is undesirable for document-based Q&A.

---

## 12. PPT Slide Content

### Slide 1: Title Slide

- **IntelliQuery: AI-Powered Retrieval-Augmented Knowledge Assistant**
- Using LangChain, FAISS, and Ollama
- MCA Final Year Project — 2025-2026
- Presented by: [Your Name]
- Guide: [Guide Name]

### Slide 2: Problem Statement

- Organizations accumulate vast quantities of documents
- Manual information extraction is time-consuming and error-prone
- Traditional keyword search fails to understand semantic intent
- LLMs alone cannot access private/domain-specific documents
- **Need:** An intelligent system that bridges documents and question answering

### Slide 3: Proposed Solution — IntelliQuery

- AI-powered document Question Answering system
- Implements Retrieval-Augmented Generation (RAG) architecture
- Upload documents → Ask questions → Get intelligent answers
- Grounds LLM responses in actual document content
- Runs entirely locally — no paid API services required

### Slide 4: System Architecture

- **6 Core Modules**: Data Ingestion → Text Chunking → Embedding Generation → Vector Storage → Retrieval Engine → RAG Pipeline
- **Flow**: Upload → Parse → Chunk → Embed → Index → Query → Retrieve → Generate → Answer
- Modular pipeline design for maintainability
- [Include architecture diagram]

### Slide 5: Technology Stack

- **LangChain**: AI framework for RAG pipeline orchestration
- **FAISS**: Facebook AI Similarity Search — vector database
- **Ollama** (gpt-oss:120b-cloud): Large Language Model
- **HuggingFace** (all-MiniLM-L6-v2): Semantic embedding model
- **Streamlit**: Web-based user interface
- **PyPDF**: PDF document parsing

### Slide 6: Key Features

- PDF and TXT document upload support
- Transformer-based Semantic Vector Embeddings
- Approximate Nearest Neighbor (ANN) search via FAISS
- Context-Aware Response Generation
- Chat-style interactive interface
- Source reference display for answer traceability
- Incremental knowledge base construction

### Slide 7: RAG Pipeline Explained

- **Step 1**: User uploads document → parsed and chunked
- **Step 2**: Chunks converted to 384-dim vector embeddings
- **Step 3**: Embeddings stored in FAISS vector index
- **Step 4**: User asks question → converted to embedding
- **Step 5**: FAISS retrieves top-4 similar chunks
- **Step 6**: Chunks + question → LLM generates contextual answer

### Slide 8: Implementation Highlights

- RecursiveCharacterTextSplitter: Intelligent boundary-aware chunking
- HuggingFace all-MiniLM-L6-v2: Lightweight, local embedding model
- FAISS: Sub-linear time similarity search
- LangChain RetrievalQA: End-to-end pipeline orchestration
- Custom prompt template for grounded response generation

### Slide 9: Results & Demo

- Successfully processes PDF and TXT documents
- Generates accurate, context-aware answers
- Displays source references for verification
- Supports multiple document knowledge bases
- Average query response time: dependent on LLM speed
- [Include screenshots of the application]

### Slide 10: Future Scope & Conclusion

- **Future**: Multi-format support, cloud deployment, API endpoints, evaluation framework, multilingual support
- **Conclusion**: IntelliQuery successfully demonstrates the practical application of RAG, semantic embeddings, and vector search for intelligent document-based Q&A
- The modular architecture ensures easy extensibility
- The system runs entirely locally with open-source tools
- **Thank You — Questions?**

---

## License

This project is developed for academic purposes as part of the MCA Final Year curriculum.

---

_Built with ❤️ using LangChain, FAISS, Ollama, and Streamlit_
