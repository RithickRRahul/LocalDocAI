"""Local SLM Client supporting Ollama with Streaming and Temperature Control."""

from collections.abc import Generator

import ollama


class OllamaClient:
    """Client for local SLM inference via Ollama."""

    def __init__(
        self,
        model_name: str = "gemma3:4b",
        host: str | None = None,
        temperature: float = 0.1,
    ):
        """
        Initializes the Ollama client.

        Args:
            model_name: Model tag in Ollama (e.g., 'qwen2.5:1.5b' or 'qwen2.5:3b').
            host: Optional custom Ollama server host URI.
            temperature: Sampling temperature (0.0 - 1.0). Low temperature prevents hallucinations.
        """
        self.model_name = model_name
        self.temperature = temperature
        self.client = ollama.Client(host=host) if host else ollama.Client()

    def is_available(self) -> bool:
        """Checks if the Ollama service is reachable and the model is loaded."""
        try:
            models_response = self.client.list()
            available = [m.model for m in models_response.models]
            # Check if model or model:tag exists
            return any(self.model_name in m for m in available)
        except (OSError, ConnectionError, RuntimeError):
            return False

    def generate(self, prompt: str, system_prompt: str = "") -> str:
        """
        Generates a non-streaming completion from the local SLM.

        Args:
            prompt: User / context prompt.
            system_prompt: System instructions defining behavior and constraints.

        Returns:
            The model's complete text response.
        """
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        response = self.client.chat(
            model=self.model_name,
            messages=messages,
            options={"temperature": self.temperature},
        )
        return response.message.content.strip()

    def generate_stream(
        self, prompt: str, system_prompt: str = ""
    ) -> Generator[str, None, None]:
        """
        Yields tokens in real-time as they are produced by the local SLM.

        Args:
            prompt: User / context prompt.
            system_prompt: System instructions.

        Yields:
            Token chunks as strings.
        """
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        stream = self.client.chat(
            model=self.model_name,
            messages=messages,
            options={"temperature": self.temperature},
            stream=True,
        )

        for chunk in stream:
            token = chunk.message.content
            if token:
                yield token
