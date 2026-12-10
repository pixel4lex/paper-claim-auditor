"""Google Interactions adapter, retry budget, and credential isolation; no network calls."""

import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from urllib.error import HTTPError

from scripts.run_experiments import preflight
from src.credentials import load_key
from src.llm import GOOGLE_BASE_URL, LLM, create_google_client


def response(content='{"ok":true}', finish="stop"):
    return {"choices": [{"finish_reason": finish, "message": {"content": content}}]}


def http_error(status=429, message="busy", headers=None):
    return HTTPError(
        GOOGLE_BASE_URL,
        status,
        "API error",
        headers or {},
        io.BytesIO(json.dumps({"error": message}).encode()),
    )


class GoogleTests(unittest.TestCase):
    def setUp(self):
        credentials = patch.dict(os.environ, {"GEMINI_API_KEY": "test-secret"}, clear=True)
        credentials.start()
        self.addCleanup(credentials.stop)

    def test_sdk_request_and_usage(self):
        client = MagicMock()
        client.interactions.create.return_value = SimpleNamespace(
            output_text='{"ok":true}',
            model_dump=lambda **kwargs: {
                "model": "test",
                "status": "completed",
                "usage": {
                    "total_input_tokens": 10,
                    "total_output_tokens": 3,
                    "total_tokens": 13,
                },
            },
        )
        llm = LLM("test", interval=0)
        with patch("src.llm.create_google_client", return_value=client):
            self.assertEqual(llm.ask("Return JSON", {"claim": "Result"}), {"ok": True})
        body = client.interactions.create.call_args.kwargs
        self.assertEqual(body["generation_config"], {"temperature": 0, "max_output_tokens": 8192})
        self.assertEqual(body["response_format"]["mime_type"], "application/json")
        self.assertIs(body["store"], False)
        self.assertIs(body["stream"], False)
        self.assertEqual(body["system_instruction"], "Return JSON")
        self.assertEqual(json.loads(body["input"]), {"claim": "Result"})
        self.assertEqual(llm.history[0]["response"]["usage"]["total_tokens"], 13)
        self.assertNotIn("test-secret", json.dumps(llm.history))

    def test_sdk_retries_are_disabled(self):
        with patch("google.genai.Client") as factory:
            create_google_client("test-secret", 30)
        self.assertEqual(
            factory.call_args.kwargs["http_options"],
            {"timeout": 30000, "retry_options": {"attempts": 1}},
        )

    def test_truncated_and_invalid_json_share_retry_budget(self):
        llm = LLM("test", retries=2, interval=0)
        with patch.object(
            llm,
            "google_completion",
            side_effect=[response("{bad", "length"), response("{bad"), response()],
        ) as send:
            self.assertEqual(llm.ask("Return JSON", {}), {"ok": True})
        self.assertEqual(llm.calls, 3)
        self.assertEqual(send.call_args_list[0], send.call_args_list[2])
        self.assertTrue(all("format_error" in h for h in llm.history[:2]))
        self.assertEqual(llm.history[0]["response"], response("{bad", "length"))

    def test_format_failure_stops_without_inventing_prediction(self):
        llm = LLM("test", retries=1, interval=0)
        with patch.object(llm, "google_completion", return_value=response("{bad")) as send:
            with self.assertRaisesRegex(RuntimeError, "2 попытки"):
                llm.ask("Return JSON", {})
        self.assertEqual(send.call_count, 2)

    def test_http_and_format_errors_share_budget(self):
        llm = LLM("test", retries=2, interval=0)
        with (
            patch.object(
                llm,
                "google_completion",
                side_effect=[
                    http_error(headers={"Retry-After": "1"}),
                    response("{bad"),
                    response(),
                ],
            ),
            patch("src.llm.time.sleep") as sleep,
        ):
            self.assertEqual(llm.ask("Return JSON", {}), {"ok": True})
        sleep.assert_called_once_with(1)
        self.assertEqual(llm.calls, 3)

    def test_daily_or_long_limits_do_not_retry(self):
        for error in (
            http_error(message="daily quota"),
            http_error(message="GenerateRequestsPerDayPerProjectPerModel"),
            http_error(headers={"Retry-After": "300"}),
        ):
            with self.subTest(error=error):
                llm = LLM("test", interval=0)
                with (
                    patch.object(llm, "google_completion", side_effect=error) as send,
                    patch("src.llm.time.sleep") as sleep,
                ):
                    with self.assertRaises(RuntimeError):
                        llm.ask("Return JSON", {})
                self.assertEqual(send.call_count, 1)
                sleep.assert_not_called()

    def test_error_redacts_key(self):
        llm = LLM("test", interval=0)
        with patch.object(
            llm, "google_completion", side_effect=http_error(401, "Invalid test-secret")
        ):
            with self.assertRaises(RuntimeError) as raised:
                llm.ask("Return JSON", {})
        self.assertNotIn("test-secret", str(raised.exception))
        self.assertNotIn("test-secret", json.dumps(llm.history))

    def test_markdown_wrapped_json_is_accepted(self):
        llm = LLM("test", interval=0)
        with patch.object(
            llm, "google_completion", return_value=response('```json\n{"ok":true}\n```')
        ):
            self.assertEqual(llm.ask("Return JSON", {}), {"ok": True})

    def test_model_preflight_closes_client_without_generation(self):
        client = MagicMock()
        with patch("scripts.run_experiments.create_google_client", return_value=client):
            result = preflight(GOOGLE_BASE_URL, "test-secret", "test")
        self.assertTrue(result["ok"])
        client.models.get.assert_called_once_with(model="test")
        client.interactions.create.assert_not_called()
        client.close.assert_called_once_with()

    def test_google_alias_and_literal_dotenv(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.dict(os.environ, {}, clear=True),
        ):
            path = Path(folder) / ".env"
            path.write_text('GOOGLE_API_KEY="literal-$(do-not-run)"\n')
            self.assertEqual(load_key(path), "literal-$(do-not-run)")
        with patch.dict(os.environ, {"GOOGLE_API_KEY": "alias"}, clear=True):
            self.assertEqual(load_key(), "alias")

    def test_other_endpoints_rejected(self):
        with self.assertRaises(ValueError):
            LLM("test", "https://invalid.example")


if __name__ == "__main__":
    unittest.main()
