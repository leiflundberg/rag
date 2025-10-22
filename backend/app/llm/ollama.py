"""
Ollama integration for LLM inference with gemma3.

Features:
- Streaming responses
- Prompt templating
- Context management
"""

from typing import List, Dict, Any, Optional, Iterator
import ollama
from loguru import logger


class OllamaLLM:
    """
    LLM interface using Ollama with gemma3 model.

    Handles:
    - RAG prompt construction
    - Streaming generation
    - Context formatting
    """

    def __init__(
        self,
        model: str = "gemma3",
        host: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 2048
    ):
        """
        Initialize Ollama LLM client.

        Args:
            model: Model name (default: gemma3)
            host: Ollama server URL (None = default localhost)
            temperature: Sampling temperature (0-1, lower = more focused)
            max_tokens: Maximum tokens to generate
        """
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

        # Initialize client
        if host:
            self.client = ollama.Client(host=host)
        else:
            self.client = ollama.Client()

        logger.info(
            f"Ollama LLM initialized: model={model}, "
            f"temp={temperature}, max_tokens={max_tokens}"
        )

        self._verify_model()

    def _verify_model(self):
        """Verify model is available"""
        try:
            # List available models
            models = self.client.list()
            available = [m.model for m in models.models]

            if not any(self.model in name for name in available):
                logger.warning(
                    f"Model '{self.model}' not found in available models: {available}\n"
                    f"Pull the model with: ollama pull {self.model}"
                )
            else:
                logger.info(f"Model '{self.model}' is available")

        except Exception as e:
            logger.warning(f"Could not verify model availability: {e}")

    def create_rag_prompt(
        self,
        query: str,
        context_chunks: List[Dict[str, Any]],
        include_sources: bool = True
    ) -> str:
        """
        Create RAG prompt with retrieved context.

        Args:
            query: User question
            context_chunks: Retrieved chunks from vector store
            include_sources: Whether to include source references in context

        Returns:
            Formatted prompt string
        """
        # Format context from chunks
        context_parts = []

        for i, chunk in enumerate(context_chunks, 1):
            source_info = ""
            if include_sources:
                source_info = (
                    f"[Source: {chunk['document_name']}, "
                    f"Page {chunk['page_number']}"
                )
                if chunk.get('section_heading'):
                    source_info += f", Section: {chunk['section_heading']}"
                source_info += "]\n"

            context_parts.append(
                f"{source_info}{chunk['text']}"
            )

        context = "\n\n---\n\n".join(context_parts)

        # Construct prompt
        prompt = f"""You are an expert assistant on NATO military doctrine. Your role is to answer questions accurately based on the provided context from official NATO documents.

INSTRUCTIONS:
- Answer the question using ONLY the information in the provided context
- Be precise and cite specific details from the context
- If the answer is not in the context, say "I cannot find this information in the provided documents"
- If the context is partially relevant, answer what you can and note what's missing
- Use clear, professional language appropriate for military doctrine

CONTEXT:
{context}

QUESTION:
{query}

ANSWER:"""

        return prompt

    def generate(
        self,
        prompt: str,
        stream: bool = False,
        system_prompt: Optional[str] = None
    ) -> str:
        """
        Generate response from prompt.

        Args:
            prompt: Input prompt
            stream: Whether to stream response (for streaming use generate_stream)
            system_prompt: Optional system prompt

        Returns:
            Generated text
        """
        messages = []

        if system_prompt:
            messages.append({
                "role": "system",
                "content": system_prompt
            })

        messages.append({
            "role": "user",
            "content": prompt
        })

        try:
            response = self.client.chat(
                model=self.model,
                messages=messages,
                stream=False,
                options={
                    "temperature": self.temperature,
                    "num_predict": self.max_tokens
                }
            )

            return response['message']['content']

        except Exception as e:
            logger.error(f"Generation failed: {e}")
            raise

    def generate_stream(
        self,
        prompt: str,
        system_prompt: Optional[str] = None
    ) -> Iterator[str]:
        """
        Generate response with streaming.

        Args:
            prompt: Input prompt
            system_prompt: Optional system prompt

        Yields:
            Text chunks as they're generated
        """
        messages = []

        if system_prompt:
            messages.append({
                "role": "system",
                "content": system_prompt
            })

        messages.append({
            "role": "user",
            "content": prompt
        })

        try:
            stream = self.client.chat(
                model=self.model,
                messages=messages,
                stream=True,
                options={
                    "temperature": self.temperature,
                    "num_predict": self.max_tokens
                }
            )

            for chunk in stream:
                if 'message' in chunk and 'content' in chunk['message']:
                    yield chunk['message']['content']

        except Exception as e:
            logger.error(f"Streaming generation failed: {e}")
            raise

    def answer_question(
        self,
        query: str,
        context_chunks: List[Dict[str, Any]],
        stream: bool = False
    ) -> str:
        """
        Answer question using RAG context.

        Args:
            query: User question
            context_chunks: Retrieved chunks
            stream: Whether to stream response

        Returns:
            Generated answer
        """
        prompt = self.create_rag_prompt(query, context_chunks)

        if stream:
            # Return generator for streaming
            return self.generate_stream(prompt)
        else:
            return self.generate(prompt)

    def chat(
        self,
        messages: List[Dict[str, str]],
        stream: bool = False
    ) -> str:
        """
        Chat with conversation history.

        Args:
            messages: List of {"role": "user/assistant", "content": "..."}
            stream: Whether to stream

        Returns:
            Response text or generator
        """
        try:
            response = self.client.chat(
                model=self.model,
                messages=messages,
                stream=stream,
                options={
                    "temperature": self.temperature,
                    "num_predict": self.max_tokens
                }
            )

            if stream:
                def stream_generator():
                    for chunk in response:
                        if 'message' in chunk and 'content' in chunk['message']:
                            yield chunk['message']['content']
                return stream_generator()
            else:
                return response['message']['content']

        except Exception as e:
            logger.error(f"Chat failed: {e}")
            raise


# Example usage
if __name__ == "__main__":
    llm = OllamaLLM(model="gemma3")

    # Test basic generation
    prompt = "Explain NATO's command structure in 2 sentences."
    response = llm.generate(prompt)
    print(f"Response: {response}")

    # Test RAG answer
    sample_chunks = [
        {
            "text": "NATO's command structure consists of two strategic commands: "
                   "Allied Command Operations (ACO) and Allied Command Transformation (ACT).",
            "document_name": "AJP-01.pdf",
            "page_number": 15,
            "section_heading": "Command Structure"
        }
    ]

    query = "What are NATO's strategic commands?"
    answer = llm.answer_question(query, sample_chunks)
    print(f"\nRAG Answer: {answer}")

    # Test streaming
    print("\nStreaming response:")
    for chunk in llm.generate_stream("Explain NATO in one sentence."):
        print(chunk, end='', flush=True)
    print()
