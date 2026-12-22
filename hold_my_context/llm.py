"""One JSON call to DeepSeek, standard library only.

Settings use the same names as hold-my-horses (environment first, then ./.env):
DEEPSEEK_API_KEY, COACH_DEEPSEEK_MODEL, COACH_DEEPSEEK_BASE_URL, COACH_DEEPSEEK_API_KEY_HEADER.
"""

import json
import os
import urllib.error
import urllib.request
from pathlib import Path


class LLMError(RuntimeError):
    pass


def setting(name: str, default: str = "") -> str:
    if os.getenv(name):
        return os.environ[name]
    env = Path(".env")
    if env.is_file():
        for line in env.read_text(encoding="utf-8-sig").splitlines():
            key, sep, value = line.strip().removeprefix("export ").partition("=")
            if sep and key.strip() == name and value.strip():
                return value.strip().strip("'\"")
    return default


class DeepSeek:
    def __init__(self) -> None:
        self.key = setting("DEEPSEEK_API_KEY")
        if not self.key:
            raise LLMError("No API key. Put DEEPSEEK_API_KEY=... in a .env file in this folder.")
        self.model = setting("COACH_DEEPSEEK_MODEL", "deepseek-flash")
        self.url = setting("COACH_DEEPSEEK_BASE_URL", "https://api.deepseek.com").rstrip("/")
        self.header = setting("COACH_DEEPSEEK_API_KEY_HEADER", "Authorization")
        self.tokens_in = self.tokens_out = 0

    def ask_json(self, system: str, user: str) -> dict:
        body = {
            "model": self.model,
            "thinking": {"type": "disabled"},
            "response_format": {"type": "json_object"},
            "temperature": 0,
            "max_tokens": 4000,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }
        bearer = self.header.lower() == "authorization"
        request = urllib.request.Request(
            self.url + "/chat/completions",
            data=json.dumps(body).encode(),
            headers={
                "Content-Type": "application/json",
                self.header: f"Bearer {self.key}" if bearer else self.key,
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                reply = json.load(response)
            usage = reply.get("usage") or {}
            self.tokens_in += usage.get("prompt_tokens", 0)
            self.tokens_out += usage.get("completion_tokens", 0)
            answer = json.loads(reply["choices"][0]["message"]["content"])
        except urllib.error.HTTPError as error:
            detail = error.read().decode(errors="replace")[:300]
            raise LLMError(f"DeepSeek returned HTTP {error.code}: {detail}") from None
        except OSError as error:
            raise LLMError(f"Could not reach DeepSeek: {error}") from None
        except (ValueError, KeyError, IndexError, TypeError):
            raise LLMError("DeepSeek sent a reply that is not valid JSON.") from None
        if not isinstance(answer, dict):
            raise LLMError("DeepSeek sent JSON that is not an object.")
        return answer
