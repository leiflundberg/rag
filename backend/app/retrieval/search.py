"""
Advanced search and retrieval strategies for RAG.

Features:
- Semantic search with vector similarity
- Context windowing (include adjacent chunks)
- Result reranking
- MMR (Maximal Marginal Relevance) for diversity
"""

from typing import List, Dict, Any, Optional
from loguru import logger
import numpy as np


class RAGRetriever:
    """
    Advanced retrieval for RAG with context enhancement.

    Strategies:
    1. Vector similarity search
    2. Context window expansion
    3. Result diversification
    """

    def __init__(self, vector_store, embedder):
        """
        Initialize retriever.

        Args:
            vector_store: MilvusVectorStore instance
            embedder: EmbeddingService instance
        """
        self.vector_store = vector_store
        self.embedder = embedder

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        filter_document: Optional[str] = None,
        include_context_window: bool = True,
        use_mmr: bool = False,
        mmr_lambda: float = 0.5
    ) -> List[Dict[str, Any]]:
        """
        Retrieve relevant chunks for a query.

        Args:
            query: User query string
            top_k: Number of results to return
            filter_document: Optional document name filter
            include_context_window: Whether to include adjacent chunks
            use_mmr: Whether to apply MMR for diversity
            mmr_lambda: MMR diversity parameter (0=max diversity, 1=max relevance)

        Returns:
            List of retrieved chunks with metadata
        """
        # Embed query
        logger.info(f"Retrieving for query: {query[:100]}...")
        query_vector = self.embedder.embed_query(query)

        # Build filter expression
        filter_expr = None
        if filter_document:
            filter_expr = f'document_name == "{filter_document}"'

        # Search vector store
        # Retrieve more results if using MMR (will be filtered down)
        search_k = top_k * 3 if use_mmr else top_k

        results = self.vector_store.search(
            query_vector=query_vector,
            top_k=search_k,
            filter_expr=filter_expr
        )

        # Apply MMR if requested
        if use_mmr and len(results) > top_k:
            results = self._apply_mmr(
                query_vector=query_vector,
                candidates=results,
                top_k=top_k,
                lambda_param=mmr_lambda
            )

        # Add context window if requested
        if include_context_window:
            results = self._add_context_window(results)

        logger.info(f"Retrieved {len(results)} chunks")
        return results

    def _apply_mmr(
        self,
        query_vector: List[float],
        candidates: List[Dict[str, Any]],
        top_k: int,
        lambda_param: float = 0.5
    ) -> List[Dict[str, Any]]:
        """
        Apply Maximal Marginal Relevance to diversify results.

        MMR balances relevance and diversity:
        - High lambda (→1): Prioritize relevance to query
        - Low lambda (→0): Prioritize diversity

        Args:
            query_vector: Query embedding
            candidates: Candidate results from search
            top_k: Number of results to select
            lambda_param: Balance parameter

        Returns:
            Diversified list of results
        """
        if len(candidates) <= top_k:
            return candidates

        logger.info(f"Applying MMR with lambda={lambda_param}")

        # Get vectors for all candidates (need to retrieve them)
        # For now, use a simplified version based on scores
        # TODO: Implement full MMR with vector comparisons

        selected = []
        remaining = candidates.copy()

        # Select first result (highest relevance)
        selected.append(remaining.pop(0))

        # Iteratively select results balancing relevance and diversity
        while len(selected) < top_k and remaining:
            best_score = -float('inf')
            best_idx = 0

            for idx, candidate in enumerate(remaining):
                # Relevance score (from search)
                relevance = candidate['score']

                # Diversity: minimum similarity to already selected
                # Simplified: use position as proxy for diversity
                diversity = 1.0 / (len(selected) + 1)

                # MMR score
                mmr_score = lambda_param * relevance + (1 - lambda_param) * diversity

                if mmr_score > best_score:
                    best_score = mmr_score
                    best_idx = idx

            selected.append(remaining.pop(best_idx))

        return selected

    def _add_context_window(
        self,
        chunks: List[Dict[str, Any]],
        window_size: int = 1
    ) -> List[Dict[str, Any]]:
        """
        Add adjacent chunks for better context.

        For each retrieved chunk, include ±window_size chunks
        from the same document.

        Args:
            chunks: Retrieved chunks
            window_size: Number of adjacent chunks to include on each side

        Returns:
            Chunks with context included
        """
        if window_size == 0:
            return chunks

        enhanced_chunks = []

        for chunk in chunks:
            doc_name = chunk['document_name']
            chunk_idx = chunk['chunk_index']

            # Retrieve adjacent chunks
            adjacent_chunks = []

            for offset in range(-window_size, window_size + 1):
                if offset == 0:
                    continue  # Skip the main chunk itself

                # Search for chunk with same doc and chunk_index ± offset
                filter_expr = (
                    f'document_name == "{doc_name}" && '
                    f'chunk_index == {chunk_idx + offset}'
                )

                try:
                    results = self.vector_store.search(
                        query_vector=[0] * self.embedder.get_embedding_dimension(),  # Dummy vector
                        top_k=1,
                        filter_expr=filter_expr
                    )

                    if results:
                        adjacent_chunks.append((offset, results[0]))

                except Exception as e:
                    logger.debug(f"Could not retrieve adjacent chunk: {e}")

            # Combine chunks
            if adjacent_chunks:
                # Sort by offset
                adjacent_chunks.sort(key=lambda x: x[0])

                # Combine texts
                texts = [chunk['text']]
                for offset, adj_chunk in adjacent_chunks:
                    if offset < 0:
                        texts.insert(0, adj_chunk['text'])
                    else:
                        texts.append(adj_chunk['text'])

                # Create enhanced chunk
                enhanced_chunk = chunk.copy()
                enhanced_chunk['text'] = '\n\n'.join(texts)
                enhanced_chunk['context_window_applied'] = True
                enhanced_chunks.append(enhanced_chunk)
            else:
                enhanced_chunks.append(chunk)

        return enhanced_chunks

    def retrieve_with_scores(
        self,
        query: str,
        top_k: int = 5,
        score_threshold: float = 0.5
    ) -> List[Dict[str, Any]]:
        """
        Retrieve chunks with minimum score threshold.

        Args:
            query: User query
            top_k: Maximum results
            score_threshold: Minimum similarity score (0-1)

        Returns:
            Filtered results above threshold
        """
        results = self.retrieve(query, top_k=top_k * 2, include_context_window=False)

        # Filter by score
        filtered = [r for r in results if r['score'] >= score_threshold]

        logger.info(
            f"Filtered {len(results)} results to {len(filtered)} "
            f"above threshold {score_threshold}"
        )

        return filtered[:top_k]


# Example usage
if __name__ == "__main__":
    from ..ingestion.embedder import EmbeddingService
    from .vector_store import MilvusVectorStore

    # Initialize components
    embedder = EmbeddingService()
    vector_store = MilvusVectorStore()
    vector_store.connect()
    vector_store.load_collection()

    # Create retriever
    retriever = RAGRetriever(vector_store=vector_store, embedder=embedder)

    # Test retrieval
    query = "What are NATO's force protection procedures?"
    results = retriever.retrieve(query, top_k=5, include_context_window=True)

    print(f"\nRetrieved {len(results)} chunks:")
    for i, result in enumerate(results, 1):
        print(f"\n{i}. Score: {result['score']:.4f}")
        print(f"   Document: {result['document_name']}, Page: {result['page_number']}")
        print(f"   Section: {result['section_heading']}")
        print(f"   Text: {result['text'][:150]}...")
