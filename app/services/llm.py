import json
import logging
from collections.abc import Iterator

import httpx

from app.core.exceptions import LLMServiceError

logger = logging.getLogger(__name__)


class OllamaChat:
    def __init__(
        self,
        base_url: str,
        model: str,
        num_ctx: int,
        temperature: float,
        max_tokens: int,
        keep_alive: str,
        disable_thinking: bool = False,
    ):
        self.model = model
        self._payload_extras: dict = {"keep_alive": keep_alive}
        if disable_thinking:
            self._payload_extras["think"] = False
        self._options = {
            "num_ctx": num_ctx,
            "temperature": temperature,
            "num_predict": max_tokens,
        }
        # Read timeout is long because on a CPU the model may need a while before its first word.
        self._client = httpx.Client(
            base_url=base_url.rstrip("/"),
            timeout=httpx.Timeout(connect=5.0, read=300.0, write=30.0, pool=5.0),
        )

    def stream(self, messages: list[dict]) -> Iterator[str]:
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "options": self._options,
            **self._payload_extras,
        }
        try:
            with self._client.stream("POST", "/api/chat", json=payload) as response:
                if response.status_code == 404:
                    raise LLMServiceError(
                        f"Model '{self.model}' is not installed. Run: ollama pull {self.model}"
                    )
                if response.is_error:
                    response.read()
                    logger.error(
                        "Ollama chat error %s: %s",
                        response.status_code,
                        response.text[:300],
                    )
                    raise LLMServiceError(
                        f"Ollama returned an error ({response.status_code})."
                    )
                for line in response.iter_lines():
                    if not line:
                        continue
                    data = json.loads(line)
                    if "error" in data:
                        raise LLMServiceError(f"Ollama error: {data['error']}")
                    piece = data.get("message", {}).get("content", "")
                    if piece:
                        yield piece
                    if data.get("done"):
                        break
        except httpx.ConnectError as exc:
            raise LLMServiceError(
                "Cannot reach Ollama. Is it running? (try: ollama serve)"
            ) from exc
        except httpx.TimeoutException as exc:
            raise LLMServiceError(
                "The language model took too long to respond."
            ) from exc
