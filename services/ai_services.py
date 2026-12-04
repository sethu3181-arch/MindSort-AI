
"""
MindSort AI Services
--------------------
Centralized Groq API integration for:
- Email summarization
- Email folder classification
- Batch email classification
- Helpdesk AI agents
"""

import os
from groq import Groq


class GroqAIService:
    """Centralized service for all Groq AI requests."""

    def __init__(self, model="openai/gpt-oss-20b"):
        self.model = model
        self.api_key = os.environ.get("GROQ_API_KEY", "").strip()
        self._client = None

        if self.api_key:
            self._client = Groq(
                api_key=self.api_key,
                timeout=30.0,
                max_retries=1,
            )

    @property
    def is_configured(self):
        """Check whether the Groq API is configured."""
        return self._client is not None

    def chat_completion(self, messages, **kwargs):
        """
        Send a chat completion request to Groq.

        Supports optional per-request:
        - timeout
        - max_retries

        Other arguments are passed to Groq unchanged.
        """

        if not self.is_configured:
            raise RuntimeError(
                "Groq API is not configured. "
                "Please add GROQ_API_KEY to your environment variables."
            )

        timeout = kwargs.pop("timeout", 30.0)
        max_retries = kwargs.pop("max_retries", 1)

        request_client = self._client.with_options(
            timeout=timeout,
            max_retries=max_retries,
        )

        return request_client.chat.completions.create(
            model=self.model,
            messages=messages,
            **kwargs,
        )
