"""
Embedding generation using nomic-embed-text via Ollama.

Optimized for:
- Batch processing for efficiency
- Vector normalization for cosine similarity
- Error handling and retries
"""

from typing import List, Optional
import numpy as np
from loguru import logger
import ollama
import time


class EmbeddingService:
    """
    Generate embeddings using nomic-embed-text model via Ollama.

    Features:
    - Batch processing to reduce API calls
    - L2 normalization for cosine similarity
    - Automatic retries on failure
    - Progress tracking for large batches
    """

    def __init__(
        self,
        model: str = "nomic-embed-text",
        batch_size: int = 32,
        normalize: bool = True,
        ollama_host: Optional[str] = None
    ):
        """
        Initialize embedding service.

        Args:
            model: Ollama embedding model name
            batch_size: Number of texts to embed in one batch
            normalize: Whether to L2 normalize vectors
            ollama_host: Ollama server URL (default: http://localhost:11434)
        """
        self.model = model
        self.batch_size = batch_size
        self.normalize = normalize

        # Configure Ollama client
        if ollama_host:
            self.client = ollama.Client(host=ollama_host)
        else:
            # Use default localhost
            self.client = ollama.Client()

        logger.info(
            f"Embedding service initialized: model={model}, "
            f"batch_size={batch_size}, normalize={normalize}"
        )

        # Verify model availability
        self._verify_model()

    def _verify_model(self):
        """Check if embedding model is available in Ollama"""
        try:
            # Try to embed a test string
            result = self.client.embeddings(
                model=self.model,
                prompt="test"
            )
            embedding_dim = len(result['embedding'])
            logger.info(
                f"Model '{self.model}' verified, "
                f"embedding dimension: {embedding_dim}"
            )
        except Exception as e:
            logger.error(
                f"Failed to verify model '{self.model}': {e}\n"
                f"Make sure Ollama is running and the model is pulled:\n"
                f"  ollama pull {self.model}"
            )
            raise

    def _normalize_vector(self, vector: List[float]) -> List[float]:
        """L2 normalize a vector"""
        vec_array = np.array(vector)
        norm = np.linalg.norm(vec_array)
        if norm == 0:
            return vector
        return (vec_array / norm).tolist()

    def embed_single(self, text: str, retry_count: int = 3) -> List[float]:
        """
        Generate embedding for a single text.

        Args:
            text: Input text
            retry_count: Number of retries on failure

        Returns:
            Embedding vector (normalized if self.normalize=True)
        """
        for attempt in range(retry_count):
            try:
                result = self.client.embeddings(
                    model=self.model,
                    prompt=text
                )

                vector = result['embedding']

                if self.normalize:
                    vector = self._normalize_vector(vector)

                return vector

            except Exception as e:
                if attempt < retry_count - 1:
                    wait_time = 2 ** attempt  # Exponential backoff
                    logger.warning(
                        f"Embedding failed (attempt {attempt + 1}/{retry_count}): {e}. "
                        f"Retrying in {wait_time}s..."
                    )
                    time.sleep(wait_time)
                else:
                    logger.error(f"Embedding failed after {retry_count} attempts: {e}")
                    raise

    def embed_batch(
        self,
        texts: List[str],
        show_progress: bool = True
    ) -> List[List[float]]:
        """
        Generate embeddings for a batch of texts.

        Args:
            texts: List of input texts
            show_progress: Whether to log progress

        Returns:
            List of embedding vectors
        """
        if not texts:
            return []

        embeddings = []
        total_batches = (len(texts) + self.batch_size - 1) // self.batch_size

        for batch_idx in range(0, len(texts), self.batch_size):
            batch_texts = texts[batch_idx:batch_idx + self.batch_size]

            if show_progress:
                current_batch = batch_idx // self.batch_size + 1
                logger.info(
                    f"Processing batch {current_batch}/{total_batches} "
                    f"({len(batch_texts)} texts)"
                )

            # Process each text in batch
            # Note: Ollama's embedding endpoint processes one at a time
            batch_embeddings = []
            for text in batch_texts:
                embedding = self.embed_single(text)
                batch_embeddings.append(embedding)

            embeddings.extend(batch_embeddings)

        logger.info(f"Generated {len(embeddings)} embeddings")
        return embeddings

    def embed_documents(
        self,
        documents: List[str],
        batch_size: Optional[int] = None
    ) -> List[List[float]]:
        """
        Embed a list of documents (convenience method).

        Args:
            documents: List of document texts
            batch_size: Override default batch size

        Returns:
            List of embedding vectors
        """
        original_batch_size = self.batch_size
        if batch_size:
            self.batch_size = batch_size

        try:
            return self.embed_batch(documents, show_progress=True)
        finally:
            self.batch_size = original_batch_size

    def embed_query(self, query: str) -> List[float]:
        """
        Embed a single query (optimized for search).

        Args:
            query: Search query text

        Returns:
            Embedding vector
        """
        return self.embed_single(query)

    def get_embedding_dimension(self) -> int:
        """Get the dimension of embeddings produced by this model"""
        test_embedding = self.embed_single("test")
        return len(test_embedding)


# Example usage
if __name__ == "__main__":
    # Initialize service
    embedder = EmbeddingService(model="nomic-embed-text")

    # Test single embedding
    query = "What are the NATO operational procedures?"
    query_embedding = embedder.embed_query(query)
    print(f"Query embedding dimension: {len(query_embedding)}")
    print(f"First 5 values: {query_embedding[:5]}")

    # Test batch embedding
    documents = [
        "NATO doctrine provides guidance on military operations.",
        "Force protection is essential for mission success.",
        "Logistics support enables sustained operations."
    ]

    doc_embeddings = embedder.embed_documents(documents)
    print(f"\nGenerated {len(doc_embeddings)} document embeddings")

    # Calculate similarity between query and documents
    from numpy import dot
    from numpy.linalg import norm

    query_vec = np.array(query_embedding)
    for i, doc in enumerate(documents):
        doc_vec = np.array(doc_embeddings[i])
        similarity = dot(query_vec, doc_vec) / (norm(query_vec) * norm(doc_vec))
        print(f"Similarity with doc {i}: {similarity:.4f}")
