"""Thin client for DeepSeek's Search and Fetch APIs (`/v1/tools/search`, `/v1/tools/fetch`).

One request per operation, no auxiliary model turn. Mirrors the DSH
``@deepseek-ai/dsh-web-deepseek-api`` provider: bearer API key, JSON body,
redirects rejected, errors surface the API's own message.
"""

from __future__ import annotations

import asyncio
import json
import os
import urllib.error
import urllib.request
from typing import Any

DEFAULT_BASE_URL = "https://api.deepseek.com/v1/tools"
DEFAULT_CHAT_BASE_URL = "https://api.deepseek.com"
DEFAULT_CHAT_MODEL = "deepseek-flash"
DEFAULT_COUNT = 10
USER_AGENT = "moss-web-research/0.1"
DEFAULT_TIMEOUT = 45.0


class DeepSeekWebError(RuntimeError):
    """A Search/Fetch API call failed (HTTP error, transport error, bad payload)."""


class DeepSeekWebClient:
    """Search + fetch against DeepSeek's official web tools API."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        chat_base_url: str | None = None,
        chat_model: str | None = None,
        timeout: float = DEFAULT_TIMEOUT,
    ) -> None:
        self._api_key = api_key if api_key is not None else os.getenv("DEEPSEEK_API_KEY", "")
        self._base_url = (base_url or os.getenv("DEEPSEEK_WEB_API_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")
        self._chat_base_url = (
            chat_base_url or os.getenv("DEEPSEEK_CHAT_BASE_URL") or DEFAULT_CHAT_BASE_URL
        ).rstrip("/")
        self._chat_model = chat_model or os.getenv("DEEPSEEK_CHAT_MODEL") or DEFAULT_CHAT_MODEL
        self._timeout = timeout

    def available(self) -> bool:
        return bool(self._api_key)

    def _post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        if not self._api_key:
            raise DeepSeekWebError("DEEPSEEK_API_KEY is not set — DeepSeek web search/fetch needs an API key")
        url = f"{self._base_url}/{path}"
        request = urllib.request.Request(
            url,
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
                "User-Agent": USER_AGENT,
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self._timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                raw = exc.read().decode("utf-8", "replace")
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    err = parsed.get("error")
                    detail = err.get("message", "") if isinstance(err, dict) else str(err or parsed.get("message", ""))
            except Exception:  # noqa: BLE001 — an unreadable error body must not hide the HTTP status
                pass
            message = f"DeepSeek {path} API error (HTTP {exc.code})"
            if detail:
                message += f": {detail}"
            raise DeepSeekWebError(message) from exc
        except Exception as exc:  # noqa: BLE001 — transport errors become one shape
            raise DeepSeekWebError(f"DeepSeek {path} API request failed: {exc}") from exc
        if not isinstance(payload, dict):
            raise DeepSeekWebError(f"DeepSeek {path} API returned a non-object response")
        return payload

    async def search(self, query: str, *, count: int = DEFAULT_COUNT,
                     ori_question: str = "") -> list[dict[str, Any]]:
        """One Search API call → a list of results (url/title/snippet/summary/date/site_name)."""
        query = (query or "").strip()
        if not query:
            raise DeepSeekWebError("search query is empty")
        body: dict[str, Any] = {
            "query": query,
            "count": max(1, min(int(count), 50)),
            "need_content": False,
        }
        question = " ".join((ori_question or "").split())[:128]
        if question:
            body["ori_question"] = question
        payload = await asyncio.to_thread(self._post, "search", body)
        results = payload.get("results")
        if not isinstance(results, list):
            raise DeepSeekWebError("DeepSeek search returned no results list")
        out: list[dict[str, Any]] = []
        for item in results:
            if not isinstance(item, dict) or not item.get("url"):
                continue
            out.append({
                "url": str(item.get("url", "")),
                "title": str(item.get("title", "") or ""),
                "snippet": str(item.get("snippet", "") or ""),
                "summary": str(item.get("summary", "") or ""),
                "date": str(item.get("date", "") or ""),
                "site_name": str(item.get("site_name", "") or ""),
                "site_icon": str(item.get("site_icon", "") or ""),
            })
        return out

    async def fetch(self, url: str) -> dict[str, str]:
        """One Fetch API call → page Markdown (title + content)."""
        url = (url or "").strip()
        if not url:
            raise DeepSeekWebError("fetch url is empty")
        payload = await asyncio.to_thread(self._post, "fetch", {"url": url})
        content = payload.get("content")
        if not isinstance(content, str):
            raise DeepSeekWebError("DeepSeek fetch returned no content")
        return {"title": str(payload.get("title", "") or ""), "content": content}

    # -- LLM (chat completions) — used by page micro-features like translate ----

    def _chat(self, body: dict[str, Any]) -> dict[str, Any]:
        if not self._api_key:
            raise DeepSeekWebError("DEEPSEEK_API_KEY is not set — LLM features need an API key")
        url = f"{self._chat_base_url}/chat/completions"
        request = urllib.request.Request(
            url,
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
                "User-Agent": USER_AGENT,
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=max(self._timeout, 90.0)) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                raw = exc.read().decode("utf-8", "replace")
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    err = parsed.get("error")
                    detail = err.get("message", "") if isinstance(err, dict) else str(err or parsed.get("message", ""))
            except Exception:  # noqa: BLE001
                pass
            message = f"DeepSeek chat API error (HTTP {exc.code})"
            if detail:
                message += f": {detail}"
            raise DeepSeekWebError(message) from exc
        except Exception as exc:  # noqa: BLE001
            raise DeepSeekWebError(f"DeepSeek chat API request failed: {exc}") from exc
        if not isinstance(payload, dict):
            raise DeepSeekWebError("DeepSeek chat API returned a non-object response")
        return payload

    async def translate(self, text: str, *, target: str = "中文") -> str:
        """Translate a markdown page into `target` (keeps markdown structure)."""
        content = (text or "").strip()
        if not content:
            raise DeepSeekWebError("nothing to translate")
        content = content[:12000]
        body: dict[str, Any] = {
            "model": self._chat_model,
            "stream": False,
            "temperature": 0.2,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        f"Translate the user's markdown document into {target}. "
                        "Keep the markdown structure (headings, lists, code blocks, links) intact; "
                        "do not add commentary or explanations; output only the translated markdown."
                    ),
                },
                {"role": "user", "content": content},
            ],
        }
        payload = await asyncio.to_thread(self._chat, body)
        choices = payload.get("choices")
        if not isinstance(choices, list) or not choices:
            raise DeepSeekWebError("DeepSeek chat API returned no choices")
        message = choices[0].get("message") if isinstance(choices[0], dict) else None
        out = str((message or {}).get("content", "") or "").strip()
        if not out:
            raise DeepSeekWebError("DeepSeek chat API returned an empty translation")
        return out
