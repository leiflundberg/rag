"""
FastAPI backend for NATO Doctrine RAG system.

Endpoints:
- POST /api/chat: Chat with RAG
- POST /api/ingest: Ingest documents
- GET /api/documents: List indexed documents
- GET /api/health: Health check
"""

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from contextlib import asynccontextmanager
from typing import Optional
import json
import time
import os
from pathlib import Path
from loguru import logger

from .models.schemas import (
    ChatRequest, ChatResponse, SourceReference,
    IngestionRequest, IngestionStatus, DocumentInfo
)
from .ingestion import PDFProcessor, AdvancedChunker, EmbeddingService
from .retrieval import MilvusVectorStore, RAGRetriever
from .llm import OllamaLLM
from .utils.logging_config import setup_logging


# Setup logging with timestamp-based filename
setup_logging("backend")


# Global instances
vector_store: Optional[MilvusVectorStore] = None
embedder: Optional[EmbeddingService] = None
retriever: Optional[RAGRetriever] = None
llm: Optional[OllamaLLM] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize components on startup"""
    global vector_store, embedder, retriever, llm

    logger.info("Initializing RAG system...")

    try:
        # Read configuration from environment
        milvus_host = os.getenv("MILVUS_HOST", "localhost")
        milvus_port = os.getenv("MILVUS_PORT", "19530")
        ollama_host = os.getenv("OLLAMA_HOST", "http://localhost:11434")
        ollama_model = os.getenv("OLLAMA_MODEL", "gemma3:12b")
        embedding_model = os.getenv("EMBEDDING_MODEL", "nomic-embed-text")
        embedding_batch_size = int(os.getenv("EMBEDDING_BATCH_SIZE", "32"))

        logger.info(f"Configuration: MILVUS_HOST={milvus_host}, OLLAMA_HOST={ollama_host}")

        # Initialize embedding service
        embedder = EmbeddingService(
            model=embedding_model,
            batch_size=embedding_batch_size
        )

        # Initialize vector store
        vector_store = MilvusVectorStore(
            host=milvus_host,
            port=milvus_port,
            embedding_dim=embedder.get_embedding_dimension()
        )
        vector_store.connect()

        # Create collection if it doesn't exist
        vector_store.create_collection(drop_existing=False)

        # Create index if needed
        if not vector_store.collection.has_index():
            vector_store.create_index()

        # Load collection
        vector_store.load_collection()

        # Initialize retriever
        retriever = RAGRetriever(
            vector_store=vector_store,
            embedder=embedder
        )

        # Initialize LLM
        llm = OllamaLLM(
            model=ollama_model,
            host=ollama_host,
            temperature=0.7
        )

        logger.info("RAG system initialized successfully")

    except Exception as e:
        logger.error(f"Failed to initialize RAG system: {e}")
        raise

    yield

    # Cleanup
    logger.info("Shutting down RAG system...")


app = FastAPI(
    title="NATO Doctrine RAG API",
    description="Retrieval-Augmented Generation for NATO doctrine documents",
    version="1.0.0",
    lifespan=lifespan
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify frontend URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
async def health_check():
    """Health check endpoint"""
    status = {
        "status": "healthy",
        "vector_store": vector_store is not None,
        "embedder": embedder is not None,
        "llm": llm is not None
    }

    if vector_store:
        try:
            stats = vector_store.get_collection_stats()
            status["collection_stats"] = stats
        except Exception as e:
            status["collection_stats"] = {"error": str(e)}

    return status


@app.post("/api/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Chat endpoint with RAG.

    Process:
    1. Embed user query
    2. Retrieve relevant chunks
    3. Generate answer with LLM
    4. Return answer with sources
    """
    start_time = time.time()

    try:
        logger.info(f"Chat request: {request.message[:100]}...")

        # Retrieve relevant chunks
        chunks = retriever.retrieve(
            query=request.message,
            top_k=request.top_k,
            include_context_window=True
        )

        if not chunks:
            return ChatResponse(
                answer="I couldn't find any relevant information in the NATO doctrine documents for your question. Please try rephrasing or ask about a different topic.",
                sources=[],
                processing_time=time.time() - start_time
            )

        # Generate answer
        answer = llm.answer_question(
            query=request.message,
            context_chunks=chunks,
            stream=False
        )

        # Format sources
        sources = []
        if request.include_sources:
            for chunk in chunks:
                source = SourceReference(
                    document_name=chunk['document_name'],
                    page_number=chunk['page_number'],
                    section_heading=chunk.get('section_heading', ''),
                    text_snippet=chunk['text'][:200] + "...",
                    relevance_score=chunk['score']
                )
                sources.append(source)

        processing_time = time.time() - start_time

        logger.info(f"Chat response generated in {processing_time:.2f}s")

        return ChatResponse(
            answer=answer,
            sources=sources,
            processing_time=processing_time
        )

    except Exception as e:
        logger.error(f"Chat request failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/chat/stream")
async def chat_stream(request: ChatRequest):
    """Streaming chat endpoint"""
    try:
        # Retrieve relevant chunks
        chunks = retriever.retrieve(
            query=request.message,
            top_k=request.top_k,
            include_context_window=True
        )

        if not chunks:
            async def empty_stream():
                yield json.dumps({
                    "type": "answer",
                    "content": "I couldn't find any relevant information."
                }) + "\n"

            return StreamingResponse(
                empty_stream(),
                media_type="application/x-ndjson"
            )

        # Create streaming response
        async def generate_stream():
            # First, send sources
            if request.include_sources:
                sources_data = []
                for chunk in chunks:
                    source = {
                        "document_name": chunk['document_name'],
                        "page_number": chunk['page_number'],
                        "section_heading": chunk.get('section_heading', ''),
                        "relevance_score": chunk['score']
                    }
                    sources_data.append(source)

                yield json.dumps({
                    "type": "sources",
                    "content": sources_data
                }) + "\n"

            # Stream answer
            for chunk_text in llm.answer_question(
                query=request.message,
                context_chunks=chunks,
                stream=True
            ):
                yield json.dumps({
                    "type": "answer",
                    "content": chunk_text
                }) + "\n"

            # Send done signal
            yield json.dumps({"type": "done"}) + "\n"

        return StreamingResponse(
            generate_stream(),
            media_type="application/x-ndjson"
        )

    except Exception as e:
        logger.error(f"Streaming chat failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


def ingest_documents_task(
    document_paths: Optional[list] = None,
    force_reindex: bool = False
):
    """Background task for document ingestion"""
    try:
        logger.info("Starting document ingestion...")

        # Determine which documents to process
        docs_dir = Path("/app/docs")  # Mounted volume in container

        if document_paths:
            pdf_files = [docs_dir / path for path in document_paths]
        else:
            pdf_files = list(docs_dir.glob("*.pdf"))

        logger.info(f"Found {len(pdf_files)} PDFs to process")

        # Initialize processors
        pdf_processor = PDFProcessor(use_docling=True)
        chunker = AdvancedChunker(max_tokens=512, overlap_tokens=50)

        total_chunks = 0
        errors = []

        for pdf_file in pdf_files:
            try:
                doc_name = pdf_file.name

                # Check if already indexed (unless force_reindex)
                if not force_reindex:
                    # Could check vector store here
                    pass

                # Process PDF
                pages = pdf_processor.process_pdf(str(pdf_file))

                # Chunk pages
                chunks = chunker.chunk_pages(pages, doc_name)

                # Generate embeddings
                chunk_texts = [c.text for c in chunks]
                embeddings = embedder.embed_batch(chunk_texts)

                # Prepare for insertion
                chunk_data = []
                for chunk, embedding in zip(chunks, embeddings):
                    chunk_dict = {
                        "vector": embedding,
                        "text": chunk.text,
                        "document_name": doc_name,
                        "page_number": chunk.page_number,
                        "section_heading": chunk.section_heading or "",
                        "chunk_index": chunk.chunk_index,
                        "metadata_json": json.dumps(chunk.metadata)
                    }
                    chunk_data.append(chunk_dict)

                # Insert into vector store
                inserted = vector_store.insert_chunks(chunk_data)
                total_chunks += inserted

                logger.info(f"Processed {doc_name}: {inserted} chunks")

            except Exception as e:
                error_msg = f"Failed to process {pdf_file.name}: {e}"
                logger.error(error_msg)
                errors.append(error_msg)

        logger.info(
            f"Ingestion complete: {len(pdf_files)} documents, "
            f"{total_chunks} chunks, {len(errors)} errors"
        )

    except Exception as e:
        logger.error(f"Ingestion task failed: {e}")


@app.post("/api/ingest", response_model=IngestionStatus)
async def ingest_documents(
    request: IngestionRequest,
    background_tasks: BackgroundTasks
):
    """
    Trigger document ingestion.

    Can run in background for large document sets.
    """
    # Add task to background
    background_tasks.add_task(
        ingest_documents_task,
        document_paths=request.document_paths,
        force_reindex=request.force_reindex
    )

    return IngestionStatus(
        status="started",
        documents_processed=0,
        chunks_created=0,
        total_embeddings=0,
        errors=[]
    )


@app.get("/api/documents")
async def list_documents():
    """List indexed documents"""
    try:
        stats = vector_store.get_collection_stats()

        # TODO: Implement proper document listing from vector store
        # For now, return basic stats

        return {
            "total_documents": 0,  # Would need to count unique document_names
            "total_chunks": stats['total_chunks'],
            "documents": []
        }

    except Exception as e:
        logger.error(f"Failed to list documents: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "NATO Doctrine RAG API",
        "version": "1.0.0",
        "docs": "/docs"
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
