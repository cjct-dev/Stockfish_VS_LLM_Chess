"""
OpenRouter.ai Chat Completion Agent

A simple Python wrapper for calling OpenRouter.ai chat completion APIs.
"""

import os
import requests
from typing import Optional, List, Union
from dataclasses import dataclass


@dataclass
class LLMResponse:
    """Response from an LLM call, including optional reasoning content and token usage."""
    content: str
    reasoning: Optional[str] = None
    reasoning_details: Optional[List[dict]] = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0  # Tokens used for thinking/reasoning

    def __str__(self):
        return self.content

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class Agent:
    """
    An agent class for interacting with OpenRouter.ai chat completion APIs.

    Args:
        model: The model identifier (e.g., "openai/gpt-4", "anthropic/claude-3-opus")
        api_key: OpenRouter API key. If not provided, reads from OPENROUTER_API_KEY env var.
        system_prompt: Optional default system prompt for all requests.
        temperature: Sampling temperature (0.0-2.0). Higher = more random.
        max_tokens: Maximum tokens for response.
        top_p: Nucleus sampling parameter (0.0-1.0).
        top_k: Top-k sampling parameter. Limits token selection to top k options.
        frequency_penalty: Penalize repeated tokens based on frequency (-2.0 to 2.0).
        presence_penalty: Penalize tokens based on presence in text so far (-2.0 to 2.0).
        repetition_penalty: Alternative repetition penalty (typically 1.0-2.0).
        stop: Stop sequence(s) to end generation.
        seed: Random seed for reproducible outputs.
        reasoning: Reasoning/thinking token configuration. Can be:
            - True/False to enable/disable with defaults
            - Dict with keys: effort ("high"/"medium"/"low"), max_tokens, exclude, enabled

    All parameters except model and api_key are optional. If not set, model defaults are used.
    """

    BASE_URL = "https://openrouter.ai/api/v1/chat/completions"

    def __init__(
        self,
        model: str,
        api_key: Optional[str] = None,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
        frequency_penalty: Optional[float] = None,
        presence_penalty: Optional[float] = None,
        repetition_penalty: Optional[float] = None,
        stop: Optional[Union[str, List[str]]] = None,
        seed: Optional[int] = None,
        reasoning: Optional[Union[bool, dict]] = None,
    ):
        self.model = model
        self.api_key = api_key or os.getenv("OPENROUTER_API_KEY")

        if not self.api_key:
            raise ValueError(
                "API key must be provided or set in OPENROUTER_API_KEY environment variable"
            )

        # Store system prompt
        self.system_prompt = system_prompt

        # Store optional parameters - only include if explicitly set
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.top_p = top_p
        self.top_k = top_k
        self.frequency_penalty = frequency_penalty
        self.presence_penalty = presence_penalty
        self.repetition_penalty = repetition_penalty
        self.stop = stop
        self.seed = seed
        self.reasoning = reasoning

        # Initialize conversation history
        self.messages = []

    def _build_request_body(self, messages: list) -> dict:
        """Build the request body, only including optional params if set."""
        body = {
            "model": self.model,
            "messages": messages,
        }

        # Only add optional parameters if they were explicitly set
        if self.temperature is not None:
            body["temperature"] = self.temperature
        if self.max_tokens is not None:
            body["max_tokens"] = self.max_tokens
        if self.top_p is not None:
            body["top_p"] = self.top_p
        if self.top_k is not None:
            body["top_k"] = self.top_k
        if self.frequency_penalty is not None:
            body["frequency_penalty"] = self.frequency_penalty
        if self.presence_penalty is not None:
            body["presence_penalty"] = self.presence_penalty
        if self.repetition_penalty is not None:
            body["repetition_penalty"] = self.repetition_penalty
        if self.stop is not None:
            body["stop"] = self.stop
        if self.seed is not None:
            body["seed"] = self.seed
        if self.reasoning is not None:
            if isinstance(self.reasoning, bool):
                body["reasoning"] = {"enabled": self.reasoning}
            else:
                body["reasoning"] = self.reasoning

        return body

    def _extract_reasoning(self, message: dict) -> tuple[Optional[str], Optional[List[dict]]]:
        """Extract reasoning content from a response message."""
        reasoning = message.get("reasoning")
        reasoning_details = message.get("reasoning_details")

        # If reasoning_details exists, try to extract text from it
        reasoning_text = None
        if reasoning_details:
            texts = []
            for detail in reasoning_details:
                if detail.get("type") == "reasoning.text" and detail.get("text"):
                    texts.append(detail["text"])
                elif detail.get("type") == "reasoning.summary" and detail.get("summary"):
                    texts.append(f"[Summary] {detail['summary']}")
            if texts:
                reasoning_text = "\n".join(texts)

        # Use direct reasoning field if no details text extracted
        if not reasoning_text and reasoning:
            reasoning_text = reasoning

        return reasoning_text, reasoning_details

    def response(self, prompt: str, system_prompt: Optional[str] = None) -> str:
        """
        Send a prompt to the LLM and get the text response.

        Args:
            prompt: The user's input prompt.
            system_prompt: Optional system prompt to override the default.

        Returns:
            The text content of the LLM's response.

        Raises:
            requests.RequestException: If the API request fails.
            ValueError: If the response format is unexpected.
        """
        return self.response_full(prompt, system_prompt).content

    def response_full(self, prompt: str, system_prompt: Optional[str] = None) -> LLMResponse:
        """
        Send a prompt to the LLM and get the full response including reasoning.

        Args:
            prompt: The user's input prompt.
            system_prompt: Optional system prompt to override the default.

        Returns:
            LLMResponse object with content, reasoning, and reasoning_details.

        Raises:
            requests.RequestException: If the API request fails.
            ValueError: If the response format is unexpected.
        """
        messages = []

        # Use provided system_prompt, fall back to instance default
        effective_system_prompt = system_prompt if system_prompt is not None else self.system_prompt
        if effective_system_prompt:
            messages.append({"role": "system", "content": effective_system_prompt})

        messages.append({"role": "user", "content": prompt})

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        body = self._build_request_body(messages)

        response = requests.post(self.BASE_URL, headers=headers, json=body)
        response.raise_for_status()

        data = response.json()

        if "choices" not in data or len(data["choices"]) == 0:
            raise ValueError(f"Unexpected API response format: {data}")

        message = data["choices"][0]["message"]
        content = message.get("content") or ""
        reasoning_text, reasoning_details = self._extract_reasoning(message)

        # Extract token usage from response
        usage = data.get("usage", {})
        prompt_tokens = usage.get("prompt_tokens", 0)
        completion_tokens = usage.get("completion_tokens", 0)
        # Reasoning tokens may be reported separately or as part of completion
        reasoning_tokens = usage.get("reasoning_tokens", 0)

        return LLMResponse(
            content=content,
            reasoning=reasoning_text,
            reasoning_details=reasoning_details,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            reasoning_tokens=reasoning_tokens
        )

    def chat(self, prompt: str, system_prompt: Optional[str] = None) -> str:
        """
        Send a prompt and maintain conversation history.

        Args:
            prompt: The user's input prompt.
            system_prompt: Optional system prompt to override the default (only used on first message).

        Returns:
            The text content of the LLM's response.
        """
        # Add system prompt on first message if history is empty
        if not self.messages:
            effective_system_prompt = system_prompt if system_prompt is not None else self.system_prompt
            if effective_system_prompt:
                self.messages.append({"role": "system", "content": effective_system_prompt})

        # Add user message
        self.messages.append({"role": "user", "content": prompt})

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        body = self._build_request_body(self.messages)

        response = requests.post(self.BASE_URL, headers=headers, json=body)
        response.raise_for_status()

        data = response.json()

        if "choices" not in data or len(data["choices"]) == 0:
            raise ValueError(f"Unexpected API response format: {data}")

        assistant_message = data["choices"][0]["message"]["content"]

        # Add assistant response to history
        self.messages.append({"role": "assistant", "content": assistant_message})

        return assistant_message

    def clear_history(self):
        """Clear the conversation history."""
        self.messages = []


if __name__ == "__main__":
    # Example usage
    agent = Agent(
        model="openai/gpt-3.5-turbo",
        system_prompt="You are a helpful assistant. Be concise.",
        temperature=0.7,
        max_tokens=500,
        top_p=0.9,
        frequency_penalty=0.5,
    )

    # Uses the system prompt from init
    response = agent.response(prompt="What is the capital of France?")
    print(response)

    # Override system prompt for a specific call
    response = agent.response(
        prompt="Explain quantum physics",
        system_prompt="You are a physicist. Use simple analogies."
    )
    print(response)
