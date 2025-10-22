"""
Document ingestion script.

Processes all PDFs in docs directory and stores them in Milvus.
"""

import sys
import os
from pathlib import Path
import json
from loguru import logger

from app.ingestion import PDFProcessor, AdvancedChunker, EmbeddingService
from app.retrieval import MilvusVectorStore
from app.utils.logging_config import setup_logging


def main():
    """Run document ingestion"""
    # Setup logging with timestamp-based filename
    setup_logging("ingest")

    logger.info("Starting document ingestion...")

    # Read configuration from environment
    milvus_host = os.getenv("MILVUS_HOST", "localhost")
    milvus_port = os.getenv("MILVUS_PORT", "19530")
    embedding_model = os.getenv("EMBEDDING_MODEL", "nomic-embed-text")
    embedding_batch_size = int(os.getenv("EMBEDDING_BATCH_SIZE", "32"))

    logger.info(f"Configuration: MILVUS_HOST={milvus_host}:{milvus_port}")

    # Initialize components
    logger.info("Initializing services...")

    embedder = EmbeddingService(
        model=embedding_model,
        batch_size=embedding_batch_size
    )

    vector_store = MilvusVectorStore(
        host=milvus_host,
        port=milvus_port,
        embedding_dim=embedder.get_embedding_dimension()
    )

    vector_store.connect()
    vector_store.create_collection(drop_existing=False)

    if not vector_store.collection.has_index():
        vector_store.create_index()

    vector_store.load_collection()

    processor = PDFProcessor(use_docling=True)
    chunker = AdvancedChunker(
        max_tokens=512,
        overlap_tokens=50
    )

    # Find all PDFs
    # Support both container path (/app/docs) and local development (../docs)
    docs_dir_env = os.getenv("DOCS_DIR")
    if docs_dir_env:
        docs_dir = Path(docs_dir_env)
    else:
        # Try container path first, then fall back to relative path
        container_path = Path("/app/docs")
        relative_path = Path(__file__).parent.parent.parent.parent / "docs"
        docs_dir = container_path if container_path.exists() else relative_path

    logger.info(f"Looking for PDFs in: {docs_dir}")
    pdf_files = sorted(docs_dir.glob("*.pdf"))

    logger.info(f"Found {len(pdf_files)} PDF files")

    if not pdf_files:
        logger.warning("No PDF files found in /app/docs")
        return

    # Process each PDF
    total_chunks = 0
    errors = []

    for i, pdf_file in enumerate(pdf_files, 1):
        try:
            logger.info(f"\n[{i}/{len(pdf_files)}] Processing: {pdf_file.name}")

            # Extract text from PDF
            pages = processor.process_pdf(str(pdf_file))
            logger.info(f"  Extracted {len(pages)} pages")

            # Chunk pages
            chunks = chunker.chunk_pages(pages, pdf_file.name)
            logger.info(f"  Created {len(chunks)} chunks")

            # Generate embeddings
            chunk_texts = [c.text for c in chunks]
            embeddings = embedder.embed_batch(chunk_texts, show_progress=False)
            logger.info(f"  Generated {len(embeddings)} embeddings")

            # Prepare for insertion
            chunk_data = []
            for chunk, embedding in zip(chunks, embeddings):
                chunk_dict = {
                    "vector": embedding,
                    "text": chunk.text,
                    "document_name": pdf_file.name,
                    "page_number": chunk.page_number,
                    "section_heading": chunk.section_heading or "",
                    "chunk_index": chunk.chunk_index,
                    "metadata_json": json.dumps(chunk.metadata)
                }
                chunk_data.append(chunk_dict)

            # Insert into vector store
            inserted = vector_store.insert_chunks(chunk_data, batch_size=100)
            total_chunks += inserted

            logger.success(
                f"  Completed {pdf_file.name}: {inserted} chunks "
                f"(Total: {total_chunks})"
            )

        except Exception as e:
            error_msg = f"Failed to process {pdf_file.name}: {e}"
            logger.error(error_msg)
            errors.append(error_msg)

    # Summary
    logger.info("\n" + "="*70)
    logger.info("INGESTION SUMMARY")
    logger.info("="*70)
    logger.info(f"Documents processed: {len(pdf_files) - len(errors)}/{len(pdf_files)}")
    logger.info(f"Total chunks created: {total_chunks}")
    logger.info(f"Errors: {len(errors)}")

    if errors:
        logger.warning("\nErrors encountered:")
        for error in errors:
            logger.warning(f"  - {error}")

    logger.success("\nIngestion complete!")

    # Final stats
    stats = vector_store.get_collection_stats()
    logger.info(f"\nVector store stats: {stats}")


if __name__ == "__main__":
    main()
