from __future__ import annotations


import getpass
import json
import os
import sys
import urllib.error
import urllib.request
from typing import Any, Dict, Optional

# ---------------------------------------------------------------------------
# Answer generation and grounding
# ---------------------------------------------------------------------------


class OpenAIChatClient:
    """Tiny optional OpenAI-compatible chat client using urllib.

    This keeps the project single-file. It is only used if the user passes
    --llm openai/deepseek and provides the corresponding API key. The default
    path is offline.
    """

    def __init__(
        self,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        api_key_env: str = "OPENAI_API_KEY",
        model_env: str = "OPENAI_MODEL",
        base_url_env: str = "OPENAI_BASE_URL",
        default_model: str = "gpt-4.1-mini",
        default_base_url: str = "https://api.openai.com/v1",
        provider_name: str = "OpenAI",
        extra_body: Optional[Dict[str, Any]] = None,
        allow_api_key_prompt: bool = False,
    ) -> None:
        self.provider_name = provider_name
        self.api_key_env = api_key_env
        self.api_key = os.environ.get(api_key_env, "")
        if not self.api_key and allow_api_key_prompt and sys.stdin.isatty():
            self.api_key = getpass.getpass(f"{provider_name} API Key ({api_key_env}): ").strip()
        self.model = model or os.environ.get(model_env, default_model)
        self.base_url = (base_url or os.environ.get(base_url_env, default_base_url)).rstrip("/")
        self.extra_body = extra_body or {}
        if not self.api_key:
            raise RuntimeError(f"{api_key_env} is not set")

    def complete(self, system: str, user: str, timeout: int = 45) -> str:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": 0.2,
        }
        payload.update(self.extra_body)
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return data["choices"][0]["message"]["content"].strip()
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"{self.provider_name} request failed: HTTP {exc.code}: {body}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"{self.provider_name} request failed: {exc}") from exc


class DeepSeekChatClient(OpenAIChatClient):
    """DeepSeek API backend.

    DeepSeek exposes an OpenAI-compatible /chat/completions endpoint. The
    official base_url is https://api.deepseek.com. You only need:

        $env:DEEPSEEK_API_KEY="sk-..."
        python advanced_course_rag_system.py --llm deepseek ask "..."
    """

    def __init__(self, model: Optional[str] = None, base_url: Optional[str] = None) -> None:
        extra_body: Dict[str, Any] = {}
        thinking = os.environ.get("DEEPSEEK_THINKING", "").strip()
        if thinking:
            extra_body["thinking"] = {"type": thinking}
        super().__init__(
            model=model,
            base_url=base_url,
            api_key_env="DEEPSEEK_API_KEY",
            model_env="DEEPSEEK_MODEL",
            base_url_env="DEEPSEEK_BASE_URL",
            default_model="deepseek-v4-flash",
            default_base_url="https://api.deepseek.com",
            provider_name="DeepSeek",
            extra_body=extra_body,
            allow_api_key_prompt=True,
        )


def build_chat_client(llm_mode: str) -> Optional[OpenAIChatClient]:
    if llm_mode == "offline":
        return None
    if llm_mode == "openai":
        return OpenAIChatClient()
    if llm_mode == "deepseek":
        return DeepSeekChatClient()
    raise ValueError(f"Unsupported llm mode: {llm_mode}")
