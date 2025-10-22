"""
Milvus vector database integration with optimized schema and indexing.

Features:
- HNSW indexing for fast approximate nearest neighbor search
- Metadata filtering
- Batch operations for efficiency
"""

from typing import List, Dict, Any, Optional
from pymilvus import (
    connections,
    Collection,
    CollectionSchema,
    FieldSchema,
    DataType,
    utility
)
from loguru import logger
import numpy as np
import time


class MilvusVectorStore:
    """
    Vector store implementation using Milvus.

    Optimized for:
    - Fast similarity search with HNSW index
    - Rich metadata storage
    - Scalability
    """

    def __init__(
        self,
        host: str = "localhost",
        port: str = "19530",
        collection_name: str = "nato_doctrine",
        embedding_dim: int = 768  # nomic-embed-text dimension
    ):
        """
        Initialize Milvus vector store.

        Args:
            host: Milvus server host
            port: Milvus server port
            collection_name: Name of the collection
            embedding_dim: Dimension of embedding vectors
        """
        self.host = host
        self.port = port
        self.collection_name = collection_name
        self.embedding_dim = embedding_dim
        self.collection: Optional[Collection] = None

        logger.info(
            f"Initializing Milvus vector store: {host}:{port}, "
            f"collection={collection_name}"
        )

    def connect(self, alias: str = "default", timeout: int = 10):
        """Connect to Milvus server"""
        try:
            connections.connect(
                alias=alias,
                host=self.host,
                port=self.port,
                timeout=timeout
            )
            logger.info(f"Connected to Milvus at {self.host}:{self.port}")
        except Exception as e:
            logger.error(f"Failed to connect to Milvus: {e}")
            raise

    def create_collection(self, drop_existing: bool = False):
        """
        Create collection with optimized schema.

        Schema:
        - id: Primary key (auto-incremented)
        - vector: Embedding vector (768-dim for nomic-embed-text)
        - text: Chunk text content
        - document_name: Source document filename
        - page_number: Page number in source document
        - section_heading: Section/chapter heading
        - chunk_index: Position of chunk in document
        - metadata_json: Additional metadata as JSON string
        """
        # Drop existing collection if requested
        if drop_existing and utility.has_collection(self.collection_name):
            logger.warning(f"Dropping existing collection: {self.collection_name}")
            utility.drop_collection(self.collection_name)

        # Check if collection already exists
        if utility.has_collection(self.collection_name):
            logger.info(f"Collection '{self.collection_name}' already exists")
            self.collection = Collection(self.collection_name)
            return

        # Define schema
        fields = [
            FieldSchema(
                name="id",
                dtype=DataType.INT64,
                is_primary=True,
                auto_id=True
            ),
            FieldSchema(
                name="vector",
                dtype=DataType.FLOAT_VECTOR,
                dim=self.embedding_dim
            ),
            FieldSchema(
                name="text",
                dtype=DataType.VARCHAR,
                max_length=65535  # Max text length
            ),
            FieldSchema(
                name="document_name",
                dtype=DataType.VARCHAR,
                max_length=512
            ),
            FieldSchema(
                name="page_number",
                dtype=DataType.INT64
            ),
            FieldSchema(
                name="section_heading",
                dtype=DataType.VARCHAR,
                max_length=4096
            ),
            FieldSchema(
                name="chunk_index",
                dtype=DataType.INT64
            ),
            FieldSchema(
                name="metadata_json",
                dtype=DataType.VARCHAR,
                max_length=4096
            )
        ]

        schema = CollectionSchema(
            fields=fields,
            description="NATO doctrine document chunks with embeddings"
        )

        # Create collection
        self.collection = Collection(
            name=self.collection_name,
            schema=schema
        )

        logger.info(f"Created collection: {self.collection_name}")

    def create_index(
        self,
        index_type: str = "HNSW",
        metric_type: str = "COSINE",
        params: Optional[Dict] = None
    ):
        """
        Create HNSW index for fast similarity search.

        Args:
            index_type: Type of index (HNSW recommended for accuracy/speed)
            metric_type: Distance metric (COSINE for normalized vectors)
            params: Index parameters
        """
        if params is None:
            # Optimized HNSW parameters
            params = {
                "M": 16,  # Number of bi-directional links (higher = better recall, slower)
                "efConstruction": 200  # Size of dynamic candidate list (higher = better quality, slower build)
            }

        index_params = {
            "index_type": index_type,
            "metric_type": metric_type,
            "params": params
        }

        logger.info(f"Creating {index_type} index with params: {params}")

        self.collection.create_index(
            field_name="vector",
            index_params=index_params
        )

        logger.info("Index created successfully")

    def load_collection(self):
        """Load collection into memory for searching"""
        if not self.collection:
            self.collection = Collection(self.collection_name)

        self.collection.load()
        logger.info(f"Collection '{self.collection_name}' loaded into memory")

    def insert_chunks(
        self,
        chunks: List[Dict[str, Any]],
        batch_size: int = 100
    ) -> int:
        """
        Insert document chunks with embeddings.

        Args:
            chunks: List of dicts with keys: vector, text, document_name,
                   page_number, section_heading, chunk_index, metadata_json
            batch_size: Number of chunks to insert per batch

        Returns:
            Total number of chunks inserted
        """
        if not chunks:
            logger.warning("No chunks to insert")
            return 0

        total_inserted = 0

        # Process in batches
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i:i + batch_size]

            # Prepare data in columnar format (required by Milvus)
            # Milvus insert expects data as list of field values in schema order
            # Schema order (excluding auto_id): vector, text, document_name, page_number,
            # section_heading, chunk_index, metadata_json

            vectors = [c["vector"] for c in batch]
            texts = [c["text"] for c in batch]
            document_names = [c["document_name"] for c in batch]
            page_numbers = [c["page_number"] for c in batch]
            # Truncate section_headings to max_length (4096)
            section_headings = [c.get("section_heading", "")[:4096] for c in batch]
            chunk_indices = [c["chunk_index"] for c in batch]
            metadata_jsons = [c.get("metadata_json", "{}") for c in batch]

            try:
                # Insert batch - pass as list of field values in schema order
                insert_result = self.collection.insert([
                    vectors,
                    texts,
                    document_names,
                    page_numbers,
                    section_headings,
                    chunk_indices,
                    metadata_jsons
                ])
                total_inserted += len(batch)

                logger.info(
                    f"Inserted batch {i // batch_size + 1}: "
                    f"{len(batch)} chunks (total: {total_inserted})"
                )

            except Exception as e:
                logger.error(f"Failed to insert batch {i // batch_size + 1}: {e}")
                raise

        # Flush to persist data
        self.collection.flush()
        logger.info(f"Successfully inserted {total_inserted} chunks")

        return total_inserted

    def search(
        self,
        query_vector: List[float],
        top_k: int = 5,
        filter_expr: Optional[str] = None,
        output_fields: Optional[List[str]] = None
    ) -> List[Dict[str, Any]]:
        """
        Search for similar chunks.

        Args:
            query_vector: Query embedding vector
            top_k: Number of results to return
            filter_expr: Milvus filter expression (e.g., 'document_name == "AJP21.pdf"')
            output_fields: Fields to return (default: all except vector)

        Returns:
            List of dicts with chunk data and similarity scores
        """
        if output_fields is None:
            output_fields = [
                "text", "document_name", "page_number",
                "section_heading", "chunk_index", "metadata_json"
            ]

        search_params = {
            "metric_type": "COSINE",
            "params": {"ef": 64}  # HNSW search parameter (higher = better recall)
        }

        # Convert query vector to numpy array if it's a list
        if isinstance(query_vector, list):
            query_vector = np.array(query_vector, dtype=np.float32)
        elif isinstance(query_vector, np.ndarray):
            query_vector = query_vector.astype(np.float32)

        try:
            results = self.collection.search(
                data=[query_vector],
                anns_field="vector",
                param=search_params,
                limit=top_k,
                expr=filter_expr,
                output_fields=output_fields
            )

            # Format results
            formatted_results = []
            for hits in results:
                for hit in hits:
                    result = {
                        "id": hit.id,
                        "score": hit.score,
                    }
                    # Add all output fields from the entity
                    for field in output_fields:
                        result[field] = hit.entity.get(field)
                    formatted_results.append(result)

            logger.info(f"Found {len(formatted_results)} results")
            return formatted_results

        except Exception as e:
            logger.error(f"Search failed: {e}")
            raise

    def get_collection_stats(self) -> Dict[str, Any]:
        """Get statistics about the collection"""
        if not self.collection:
            self.collection = Collection(self.collection_name)

        stats = self.collection.num_entities
        return {
            "collection_name": self.collection_name,
            "total_chunks": stats,
            "indexed": self.collection.has_index()
        }

    def delete_by_document(self, document_name: str) -> int:
        """
        Delete all chunks from a specific document.

        Args:
            document_name: Name of document to delete

        Returns:
            Number of chunks deleted
        """
        expr = f'document_name == "{document_name}"'

        try:
            self.collection.delete(expr)
            self.collection.flush()
            logger.info(f"Deleted chunks from document: {document_name}")
            return 0  # Milvus doesn't return count
        except Exception as e:
            logger.error(f"Failed to delete document chunks: {e}")
            raise

    def clear_collection(self):
        """Delete all data from collection"""
        try:
            utility.drop_collection(self.collection_name)
            logger.warning(f"Dropped collection: {self.collection_name}")
            self.create_collection()
        except Exception as e:
            logger.error(f"Failed to clear collection: {e}")
            raise


# Example usage
if __name__ == "__main__":
    # Initialize vector store
    store = MilvusVectorStore(
        host="localhost",
        port="19530",
        collection_name="nato_doctrine"
    )

    # Connect and setup
    store.connect()
    store.create_collection(drop_existing=True)
    store.create_index()
    store.load_collection()

    # Example: Insert sample data
    import json

    sample_chunks = [
        {
            "vector": [0.1] * 768,  # Dummy vector
            "text": "NATO doctrine provides guidance on military operations.",
            "document_name": "AJP-01.pdf",
            "page_number": 1,
            "section_heading": "Introduction",
            "chunk_index": 0,
            "metadata_json": json.dumps({"token_count": 50})
        }
    ]

    # store.insert_chunks(sample_chunks)

    # Search
    query_vec = [0.1] * 768
    results = store.search(query_vec, top_k=5)

    print(f"\nSearch results: {len(results)}")
    for r in results:
        print(f"  Score: {r['score']:.4f}, Doc: {r['document_name']}, Page: {r['page_number']}")
