"""Exercise the SDK with an in-memory HTTP transport."""

import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

import httpx

from financial_research_ai.__main__ import main
from financial_research_ai.analysis import SAMPLE


class AnalysisTests(unittest.TestCase):
    def invoke(self, status, body, key="offline-test"):
        def respond(request):
            self.assertEqual(request.url.path, "/v1/responses")
            payload = json.loads(request.content)
            self.assertEqual(payload["input"], SAMPLE)
            self.assertEqual(payload["model"], "gpt-6.1-terra")
            self.assertFalse(payload["store"])
            return httpx.Response(status, json=body, headers={"x-request-id": "req_test"})

        out = io.StringIO()
        with (
            patch.dict("os.environ", {"OPENAI_API_KEY": key, "OPENAI_BASE_URL": "https://api.openai.com/v1"}),
            patch("sys.argv", ["financial-research-ai", "analyze"]),
            patch.object(httpx.HTTPTransport, "handle_request", side_effect=respond) as send,
            redirect_stdout(out),
            redirect_stderr(out),
        ):
            try:
                main()
                code = 0
            except SystemExit as error:
                code = error.code
            self.assertEqual(send.call_count, int(bool(key)))
        return code, out.getvalue()

    def test_analysis(self):
        code, output = self.invoke(200, {
            "status": "completed",
            "output": [{"type": "message", "role": "assistant", "content": [
                {"type": "output_text", "text": "Increase of 2.5 percentage points."}
            ]}],
            "usage": {"input_tokens": 82, "output_tokens": 81, "total_tokens": 163},
        })
        self.assertEqual(code, 0)
        self.assertIn("Estimated cost: $0.000487 USD", output)
        self.assertIn("2.5 percentage points", output)
        self.assertIn("82 input, 81 output, 163 total", output)

    def test_missing_key(self):
        code, output = self.invoke(200, {}, key="")
        self.assertEqual(code, 2)
        self.assertIn("--prompt-key", output)

    def test_auth_error_hides_details(self):
        code, output = self.invoke(401, {"error": {"message": "offline-test"}})
        self.assertEqual(code, 1)
        self.assertIn("Authentication failed", output)
        self.assertNotIn("offline-test", output)

    def test_incomplete(self):
        code, output = self.invoke(200, {"status": "incomplete", "output": [], "usage": None})
        self.assertEqual(code, 1)
        self.assertIn("unavailable (no usage returned)", output)
        self.assertIn("No complete analysis", output)

    def test_model_error_includes_safe_details(self):
        code, output = self.invoke(404, {"error": {
            "message": "Model unavailable for offline-test. Bearer secret-token sk-proj-abc123",
            "type": "invalid_request_error", "code": "model_not_found", "param": "model",
        }})
        self.assertEqual(code, 1)
        for detail in ("HTTP 404", "model_not_found", "invalid_request_error",
                       "Parameter: model", "req_test", "Model unavailable"):
            self.assertIn(detail, output)
        for secret in ("offline-test", "secret-token", "sk-proj-abc123"):
            self.assertNotIn(secret, output)

    def test_permission_error(self):
        code, output = self.invoke(403, {"error": {"message": "Missing scopes: api.responses.write"}})
        self.assertEqual(code, 1)
        self.assertIn("HTTP 403", output)
        self.assertIn("api.responses.write", output)

    def test_quota_and_rate_limits_keep_distinct_codes(self):
        for reason in ("insufficient_quota", "rate_limit_exceeded"):
            with self.subTest(reason=reason):
                code, output = self.invoke(429, {"error": {"code": reason}})
                self.assertEqual(code, 1)
                self.assertIn("HTTP 429", output)
                self.assertIn(reason, output)

    def test_cache_pricing_on_incomplete_request(self):
        code, output = self.invoke(200, {
            "status": "incomplete", "output": [],
            "usage": {"input_tokens": 100, "output_tokens": 10, "total_tokens": 110,
                      "input_tokens_details": {"cached_tokens": 40, "cache_write_tokens": 20}},
        })
        self.assertEqual(code, 1)
        self.assertIn("$0.000117 USD", output)

    def test_unknown_model(self):
        _, output = self.invoke(200, {
            "model": "other-model", "status": "incomplete", "output": [],
            "usage": {"input_tokens": 1, "output_tokens": 0, "total_tokens": 1},
        })
        self.assertIn("unavailable (unknown model pricing)", output)

    def test_long_context_pricing(self):
        _, output = self.invoke(200, {
            "status": "incomplete", "output": [],
            "usage": {"input_tokens": 300000, "output_tokens": 100, "total_tokens": 300100},
        })
        self.assertIn("$0.600750 USD", output)

    def test_sol_estimate(self):
        _, output = self.invoke(200, {
            "model": "gpt-6.2-sol", "status": "incomplete", "output": [],
            "usage": {"input_tokens": 82, "output_tokens": 81, "total_tokens": 163},
        })
        self.assertIn("$0.000974 USD", output)
