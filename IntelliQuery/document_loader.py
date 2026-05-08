"""
==========================================================================
IntelliQuery - Data Ingestion & Text Chunking Module
==========================================================================

This module implements the Document Ingestion Pipeline, responsible for:

1. DATA INGESTION:
   - Accepts PDF and TXT file uploads from the user interface.
   - Uses PyPDF for Portable Document Format (PDF) parsing.
   - Uses native Python I/O for plain-text (TXT) file loading.

2. TEXT CHUNKING (Recursive Character-based Splitting):
   - Splits large documents into smaller, semantically meaningful chunks.
   - Uses LangChain's RecursiveCharacterTextSplitter for intelligent
     boundary-aware segmentation.
   - Configurable chunk_size and chunk_overlap parameters ensure that
     contextual continuity is maintained across chunk boundaries.

This modular design follows the principle of Separation of Concerns,
enabling independent testing and future extensibility.

==========================================================================
"""

import os
import tempfile
from typing import List

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document


# =========================================================================
# CONFIGURATION CONSTANTS
# =========================================================================
# Chunk size (in characters) controls the granularity of the vector space.
# A size of 1000 characters provides a balance between context richness
# and retrieval precision in the semantic similarity search.
CHUNK_SIZE = 1000

# Chunk overlap ensures that information at chunk boundaries is not lost
# during the segmentation process. A 200-character overlap preserves
# contextual continuity for the transformer-based embedding model.
CHUNK_OVERLAP = 200


# =========================================================================
# MODULE 1: DATA INGESTION - PDF DOCUMENT LOADER
# =========================================================================
def load_pdf(file) -> List[Document]:
    """
    Load and parse a PDF document using PyPDF.

    This function implements the PDF Ingestion sub-module of the
    Data Ingestion Pipeline. It extracts text content from each page
    of the uploaded PDF file and wraps it in LangChain Document objects
    with associated metadata (page numbers).

    Args:
        file: A Streamlit UploadedFile object containing the PDF data.

    Returns:
        List[Document]: A list of LangChain Document objects, one per page,
                        each containing the extracted text and metadata.
    """
    from pypdf import PdfReader

    # Save uploaded file to a temporary location for processing
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(file.read())
        tmp_path = tmp.name

    try:
        # Initialize the PDF reader for text extraction
        reader = PdfReader(tmp_path)
        documents = []

        # Iterate through each page and extract textual content
        for page_num, page in enumerate(reader.pages):
            text = page.extract_text()
            if text and text.strip():
                # Wrap extracted text in a LangChain Document with metadata
                doc = Document(
                    page_content=text,
                    metadata={
                        "source": file.name,
                        "page": page_num + 1,
                        "type": "pdf"
                    }
                )
                documents.append(doc)

        return documents

    finally:
        # Clean up the temporary file after processing
        os.unlink(tmp_path)


# =========================================================================
# MODULE 1: DATA INGESTION - TEXT DOCUMENT LOADER
# =========================================================================
def load_txt(file) -> List[Document]:
    """
    Load and parse a plain-text (TXT) document.

    This function implements the TXT Ingestion sub-module. It reads
    the entire content of a text file and wraps it in a LangChain
    Document object with source metadata.

    Args:
        file: A Streamlit UploadedFile object containing the TXT data.

    Returns:
        List[Document]: A list containing a single LangChain Document
                        with the full text content and metadata.
    """
    # Decode the uploaded bytes to UTF-8 text
    text = file.read().decode("utf-8")

    if text.strip():
        return [
            Document(
                page_content=text,
                metadata={
                    "source": file.name,
                    "type": "txt",
                    "page": "-"
                }
            )
        ]
    return []


# =========================================================================
# UNIFIED DOCUMENT LOADER (DISPATCHER)
# =========================================================================
def load_document(file) -> List[Document]:
    """
    Unified Document Loader - Routes files to the appropriate parser.

    This dispatcher function examines the file extension and delegates
    processing to the correct ingestion sub-module (PDF or TXT).

    Args:
        file: A Streamlit UploadedFile object.

    Returns:
        List[Document]: Parsed documents ready for the chunking pipeline.

    Raises:
        ValueError: If the file format is not supported.
    """
    file_name = file.name.lower()

    if file_name.endswith(".pdf"):
        return load_pdf(file)
    elif file_name.endswith(".txt"):
        return load_txt(file)
    else:
        raise ValueError(
            f"Unsupported file format: {file_name}. "
            f"Please upload a PDF or TXT file."
        )


# =========================================================================
# MODULE 2: TEXT CHUNKING - RECURSIVE CHARACTER SPLITTING
# =========================================================================
def split_documents(
    documents: List[Document],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP
) -> List[Document]:
    """
    Split documents into smaller chunks using Recursive Character Splitting.

    This module implements an intelligent text segmentation strategy that
    recursively splits text at natural boundaries (paragraphs, sentences,
    words) to produce chunks of approximately equal size while preserving
    semantic coherence.

    The RecursiveCharacterTextSplitter attempts to split at these
    separators in order of priority:
      1. Double newlines (paragraph boundaries)
      2. Single newlines (line boundaries)
      3. Spaces (word boundaries)
      4. Empty string (character-level, last resort)

    Args:
        documents: List of LangChain Document objects to be chunked.
        chunk_size: Maximum size of each chunk in characters.
        chunk_overlap: Number of overlapping characters between chunks.

    Returns:
        List[Document]: A list of smaller Document chunks, each retaining
                        the metadata from its parent document.
    """
    # Initialize the text splitter with configured parameters
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", " ", ""]
    )

    # Perform the chunking operation
    chunks = text_splitter.split_documents(documents)

    print(f"[IntelliQuery] Document split into {len(chunks)} chunks "
          f"(chunk_size={chunk_size}, overlap={chunk_overlap})")

    return chunks
