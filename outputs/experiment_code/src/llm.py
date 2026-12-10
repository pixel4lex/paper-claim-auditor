import json
import io
import os
import sys
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from urllib.error import HTTPError
from urllib.error import URLError
from urllib.request import Request, urlopen
from urllib.parse import urlparse


def create_groq_client(key, base_url, timeout=120):
    try:
        from groq import Groq
    except ImportError:
        raise RuntimeError('Установите Groq SDK: python -m pip install -r requirements.txt') from None
    # Retries are owned by LLM.ask so every actual attempt is counted and logged.
    # SDK resource paths already include /openai/v1; config keeps the full REST URL.
    sdk_base_url = base_url.rstrip('/')
    if urlparse(sdk_base_url).hostname == 'api.groq.com' and sdk_base_url.endswith('/openai/v1'):
        sdk_base_url = sdk_base_url[:-len('/openai/v1')]
    return Groq(api_key=key, base_url=sdk_base_url, timeout=timeout, max_retries=0)


def groq_error(error):
    """Normalize SDK errors for the existing logged retry policy, without sending HTTP ourselves."""
    status = getattr(error, 'status_code', None)
    response = getattr(error, 'response', None)
    if status is not None and response is not None:
        return HTTPError(str(response.url), status, 'Groq SDK API error', response.headers,
                         io.BytesIO(response.text.encode('utf-8')))
    return URLError('Groq SDK connection failed; check connectivity to api.groq.com')


def create_google_client(key, timeout=120):
    try:
        from google import genai
    except ImportError:
        raise RuntimeError('Установите Google GenAI SDK: python -m pip install --upgrade -r requirements.txt') from None
    return genai.Client(api_key=key, http_options={'timeout': int(timeout * 1000),
                                                 'retry_options': {'attempts': 1}})


def google_error(error):
    status = getattr(error, 'status_code', None) or getattr(error, 'code', None)
    response = getattr(error, 'response', None)
    if not isinstance(status, int) and response is not None:
        status = getattr(response, 'status_code', None)
    if isinstance(status, int):
        headers = getattr(response, 'headers', {}) or {}
        return HTTPError('https://generativelanguage.googleapis.com/v1beta/interactions', status,
                         'Google SDK API error', headers, io.BytesIO(str(error).encode()))
    return URLError(f'Google GenAI SDK: {type(error).__name__}; проверьте соединение и версию google-genai')


class LLM:
    """Клиент сервера с интерфейсом POST /chat/completions."""

    def __init__(self, model, base_url, timeout=120, retries=2, interval=4):
        self.model = model
        self.base_url = base_url.rstrip('/')
        self.timeout = timeout
        self.calls = 0
        self.history = []
        self.retries = retries
        self.interval = interval
        self.last_request = None
        self._groq_client = None
        self._google_client = None

    def google_completion(self, body, key):
        if self._google_client is None:
            self._google_client = create_google_client(key, self.timeout)
        if not hasattr(self._google_client, 'interactions'):
            raise RuntimeError('Обновите google-genai: установленный SDK не содержит Interactions API.')
        try:
            interaction = self._google_client.interactions.create(
                model=self.model, input=body['messages'][1]['content'],
                system_instruction=body['messages'][0]['content'],
                generation_config=body['generation_config'], response_format=body['response_format'],
                store=False, stream=False)
        except Exception as error:
            raise google_error(error) from None
        data = interaction.model_dump(mode='json', exclude_none=True)
        content = interaction.output_text
        usage = data.get('usage') or {}
        normalized = {}
        for source, target in [('total_input_tokens', 'prompt_tokens'),
                               ('total_output_tokens', 'completion_tokens'), ('total_tokens', 'total_tokens')]:
            if source in usage:
                normalized[target] = usage[source]
        status = str(data.get('status', 'completed')).lower()
        return {'model': data.get('model') or self.model, 'provider': 'Google AI Studio',
                'choices': [{'finish_reason': 'stop' if status == 'completed' else 'length',
                             'message': {'content': content or ''}}],
                'usage': normalized, 'provider_response': data}

    def groq_completion(self, body, key):
        if self._groq_client is None:
            self._groq_client = create_groq_client(key, self.base_url, self.timeout)
        import groq
        try:
            completion = self._groq_client.chat.completions.create(**body, stream=False)
            return completion.to_dict()
        except (groq.APIStatusError, groq.APIConnectionError) as error:
            raise groq_error(error) from None

    def ask(self, system, payload):
        messages = [
            {'role': 'system', 'content': system},
            {'role': 'user', 'content': json.dumps(payload, ensure_ascii=False)},
        ]
        body = {'model': self.model, 'temperature': 0, 'messages': messages}
        host = urlparse(self.base_url).hostname
        if host == 'generativelanguage.googleapis.com':
            body['generation_config'] = {'temperature': 0, 'max_output_tokens': 8192}
            body['response_format'] = {'type': 'text', 'mime_type': 'application/json'}
            body['store'] = False
        elif host == 'openrouter.ai':
            # This endpoint requires reasoning; leave its provider defaults intact.
            body['response_format'] = {'type': 'json_object'}
        elif host == 'api.groq.com':
            body['response_format'] = {'type': 'json_object'}
            if self.model in ('openai/gpt-oss-20b', 'openai/gpt-oss-120b'):
                # GPT-OSS on Groq supports low/medium/high, never none.
                # Excluding reasoning hides its text, not its internal computation.
                body['reasoning_effort'] = 'low'
                body['include_reasoning'] = False
                body['max_completion_tokens'] = 4096
        headers = {'Content-Type': 'application/json', 'Accept': 'application/json',
                   'User-Agent': 'scientific-claim-audit/1.0'}
        if host == 'generativelanguage.googleapis.com':
            key = os.environ.get('GEMINI_API_KEY') or os.environ.get('GOOGLE_API_KEY')
        else:
            key = os.environ.get('GROQ_API_KEY') if host == 'api.groq.com' else os.environ.get('LLM_API_KEY')
        if host == 'api.groq.com' and not key:
            candidate = os.environ.get('LLM_API_KEY', '')
            key = candidate if candidate.startswith('gsk_') else None
        if not key and host not in ('api.groq.com', 'generativelanguage.googleapis.com'):
            try:
                from .local_settings import LLM_API_KEY
            except ModuleNotFoundError:
                LLM_API_KEY = None
            key = LLM_API_KEY
        if key:
            headers['Authorization'] = 'Bearer ' + key
        request = Request(self.base_url + '/chat/completions',
                          data=json.dumps(body).encode(), headers=headers)
        for attempt in range(self.retries + 1):
            if self.last_request is not None:
                pause = self.interval - (time.monotonic() - self.last_request)
                if pause > 0:
                    time.sleep(pause)
            self.last_request = time.monotonic()
            self.calls += 1
            entry = {'messages': messages, 'parameters': {k: v for k, v in body.items() if k != 'messages'},
                     'attempt': attempt + 1, 'transport': ('google-genai-interactions' if host == 'generativelanguage.googleapis.com'
                                                          else 'groq-sdk' if host == 'api.groq.com' else 'urllib')}
            self.history.append(entry)
            try:
                if host == 'generativelanguage.googleapis.com':
                    raw = self.google_completion(body, key)
                elif host == 'api.groq.com':
                    raw = self.groq_completion(body, key)
                else:
                    with urlopen(request, timeout=self.timeout) as response:
                        raw = json.load(response)
            except json.JSONDecodeError as error:
                entry['raw_response_text'] = error.doc.replace(key, '[redacted]') if key else error.doc
                self.retry_format(entry, f'Некорректный JSON ответа API: {error.msg}', attempt)
                continue
            except HTTPError as error:
                # В обычном traceback тела ответа нет, хотя именно там описана причина 429.
                detail = error.read().decode('utf-8', errors='replace')
                if key:
                    detail = detail.replace(key, '[redacted]')
                entry['http_status'] = error.code
                entry['error_body'] = detail
                if error.headers:
                    entry['diagnostic_headers'] = {name: error.headers[name] for name in
                        ('cf-ray', 'server', 'cf-error-type', 'cf-error-origin') if error.headers.get(name)}
                retry_after = error.headers.get('Retry-After') if error.headers else None
                entry['retry_after'] = retry_after
                daily = any(word in detail.lower() for word in
                            ['free-models-per-day', 'daily', 'per day', 'per-day', 'per_day'])
                wait = retry_delay(retry_after, 20 * (attempt + 1))
                can_retry = (error.code in (429, 502, 503, 504) and not daily
                             and attempt < self.retries and wait <= 60)
                if not can_retry:
                    hint = ' Суточный лимит: продолжи после его сброса.' if daily else ''
                    if retry_after:
                        hint += f' Retry-After: {retry_after}.'
                    if error.code == 403 and '1010' in detail:
                        hint += ' Cloudflare 1010: блокировка HTTP-клиента. Если повторяется с настроенным User-Agent, обратитесь в поддержку Groq; cf-ray сохранён в логе, если доступен.'
                    raise RuntimeError(f'API HTTP {error.code}: {detail[:3000]}.{hint}') from None
                print(f'API HTTP {error.code}: {detail[:1000]}. '
                      f'Повтор через {wait:.0f} с ({attempt + 1}/{self.retries}).',
                      file=sys.stderr, flush=True)
                time.sleep(wait)
                continue
            entry['response'] = raw
            try:
                choice = raw['choices'][0]
                entry['finish_reason'] = choice.get('finish_reason')
                if choice.get('finish_reason') == 'length':
                    raise ValueError('Ответ обрезан провайдером: finish_reason=length')
                content = choice['message']['content']
                if not isinstance(content, str) or not content.strip():
                    raise ValueError('Пустой текст ответа модели')
                content = content.strip()
                if content.startswith('```') and content.endswith('```'):
                    content = '\n'.join(content.splitlines()[1:-1])
                result = json.loads(content)
                if not isinstance(result, dict):
                    raise ValueError('Ответ модели должен быть JSON-объектом')
                return result
            except (ValueError, KeyError, TypeError, IndexError) as error:
                self.retry_format(entry, str(error), attempt)

    def retry_format(self, entry, reason, attempt):
        """Retry the exact request, retaining failures; never invent or repair evidence."""
        entry['format_error'] = reason
        if attempt >= self.retries:
            raise RuntimeError(f'Не удалось получить полный JSON за {attempt + 1} попытки: {reason}. '
                               'Исходные ответы сохранены в логе.')
        print(f'Неполный/некорректный JSON: {reason}. '
              f'Повтор того же запроса ({attempt + 1}/{self.retries}).', file=sys.stderr, flush=True)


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
