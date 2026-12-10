"""Google GenAI Interactions client with bounded, fully logged retries."""

import io
import json
import sys
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from urllib.error import HTTPError, URLError

from .credentials import load_key

GOOGLE_BASE_URL = "https://generativelanguage.googleapis.com"


def create_google_client(key, timeout=120):
    try:
        from google import genai
    except ImportError:
        raise RuntimeError(
            "Установите зависимости: python -m pip install -r requirements.txt"
        ) from None
    # Retries belong to ask(): every actual attempt must appear in the experiment log.
    return genai.Client(
        api_key=key,
        http_options={"timeout": int(timeout * 1000), "retry_options": {"attempts": 1}},
    )


def google_error(error):
    status = getattr(error, "status_code", None) or getattr(error, "code", None)
    response = getattr(error, "response", None)
    if not isinstance(status, int) and response is not None:
        status = getattr(response, "status_code", None)
    if isinstance(status, int):
        headers = getattr(response, "headers", {}) or {}
        return HTTPError(
            GOOGLE_BASE_URL + "/v1beta/interactions",
            status,
            "Google SDK API error",
            headers,
            io.BytesIO(str(error).encode()),
        )
    return URLError(
        f"Google GenAI SDK: {type(error).__name__}; проверьте соединение и версию google-genai"
    )


class LLM:
    """Keep provider responses intact; never repair or invent model predictions."""

    def __init__(self, model, base_url=GOOGLE_BASE_URL, timeout=120, retries=2, interval=4):
        if base_url.rstrip("/") != GOOGLE_BASE_URL:
            raise ValueError("Поддерживается только Google GenAI Interactions API")
        if retries < 0 or interval < 0 or timeout <= 0:
            raise ValueError("Некорректные timeout, retries или interval")
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.calls = 0
        self.history = []
        self.retries = retries
        self.interval = interval
        self.last_request = None
        self._google_client = None

    def google_completion(self, body, key):
        if self._google_client is None:
            self._google_client = create_google_client(key, self.timeout)
        if not hasattr(self._google_client, "interactions"):
            raise RuntimeError("Установленный google-genai не содержит Interactions API.")
        try:
            interaction = self._google_client.interactions.create(
                model=self.model,
                input=body["messages"][1]["content"],
                system_instruction=body["messages"][0]["content"],
                generation_config=body["generation_config"],
                response_format=body["response_format"],
                store=False,
                stream=False,
            )
        except Exception as error:
            raise google_error(error) from None
        data = interaction.model_dump(mode="json", exclude_none=True)
        usage = data.get("usage") or {}
        normalized = {}
        for source, target in [
            ("total_input_tokens", "prompt_tokens"),
            ("total_output_tokens", "completion_tokens"),
            ("total_tokens", "total_tokens"),
        ]:
            if source in usage:
                normalized[target] = usage[source]
        status = str(data.get("status", "completed")).lower()
        return {
            "model": data.get("model") or self.model,
            "provider": "Google AI Studio",
            "choices": [
                {
                    "finish_reason": "stop" if status == "completed" else "length",
                    "message": {"content": interaction.output_text or ""},
                }
            ],
            "usage": normalized,
            "provider_response": data,
        }

    def ask(self, system, payload):
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ]
        body = {
            "model": self.model,
            "messages": messages,
            "generation_config": {"temperature": 0, "max_output_tokens": 8192},
            "response_format": {"type": "text", "mime_type": "application/json"},
            "store": False,
        }
        try:
            key = load_key()
        except (OSError, ValueError, SyntaxError):
            raise RuntimeError(
                "API-ключ не найден; задайте GEMINI_API_KEY/GOOGLE_API_KEY или приватный .env."
            ) from None
        for attempt in range(self.retries + 1):
            if self.last_request is not None:
                pause = self.interval - (time.monotonic() - self.last_request)
                if pause > 0:
                    time.sleep(pause)
            self.last_request = time.monotonic()
            self.calls += 1
            entry = {
                "messages": messages,
                "parameters": {k: v for k, v in body.items() if k != "messages"},
                "attempt": attempt + 1,
                "transport": "google-genai-interactions",
            }
            self.history.append(entry)
            try:
                raw = self.google_completion(body, key)
            except HTTPError as error:
                detail = error.read().decode("utf-8", errors="replace").replace(key, "[redacted]")
                entry.update(http_status=error.code, error_body=detail)
                retry_after = error.headers.get("Retry-After") if error.headers else None
                entry["retry_after"] = retry_after
                daily = any(
                    word in detail.lower()
                    for word in ("daily", "per day", "per-day", "per_day", "perday")
                )
                wait = retry_delay(retry_after, 20 * (attempt + 1))
                if (
                    error.code not in (429, 502, 503, 504)
                    or daily
                    or attempt >= self.retries
                    or wait > 60
                ):
                    hint = " Суточный лимит: продолжите после его сброса." if daily else ""
                    if retry_after:
                        hint += f" Retry-After: {retry_after}."
                    raise RuntimeError(f"API HTTP {error.code}: {detail[:3000]}.{hint}") from None
                print(
                    f"API HTTP {error.code}. Повтор через {wait:.0f} с ({attempt + 1}/{self.retries}).",
                    file=sys.stderr,
                    flush=True,
                )
                time.sleep(wait)
                continue
            except URLError as error:
                entry["connection_error"] = str(error.reason).replace(key, "[redacted]")
                raise RuntimeError(entry["connection_error"]) from None
            entry["response"] = raw
            try:
                choice = raw["choices"][0]
                entry["finish_reason"] = choice.get("finish_reason")
                if choice.get("finish_reason") == "length":
                    raise ValueError("Ответ обрезан провайдером: finish_reason=length")
                content = choice["message"]["content"]
                if not isinstance(content, str) or not content.strip():
                    raise ValueError("Пустой текст ответа модели")
                content = content.strip()
                if content.startswith("```") and content.endswith("```"):
                    content = "\n".join(content.splitlines()[1:-1])
                result = json.loads(content)
                if not isinstance(result, dict):
                    raise ValueError("Ответ модели должен быть JSON-объектом")
                return result
            except (ValueError, KeyError, TypeError, IndexError) as error:
                self.retry_format(entry, str(error), attempt)

    def retry_format(self, entry, reason, attempt):
        entry["format_error"] = reason
        if attempt >= self.retries:
            raise RuntimeError(
                f"Не удалось получить полный JSON за {attempt + 1} попытки: {reason}. "
                "Исходные ответы сохранены в логе."
            )
        print(
            f"Неполный/некорректный JSON: {reason}. Повтор того же запроса "
            f"({attempt + 1}/{self.retries}).",
            file=sys.stderr,
            flush=True,
        )


def retry_delay(header, default):
    if not header:
        return default
    try:
        return max(0, float(header))
    except ValueError:
        try:
            date = parsedate_to_datetime(header)
            if date.tzinfo is None:
                date = date.replace(tzinfo=timezone.utc)
            return max(0, (date - datetime.now(timezone.utc)).total_seconds())
        except (ValueError, TypeError, OverflowError):
            return default
