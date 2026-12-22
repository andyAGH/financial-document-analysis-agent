"""Format SDK failures without dumping request headers or raw exceptions."""

import re

from openai import APIConnectionError, APIError, APIStatusError, APITimeoutError


def describe_error(error: APIError, key: str) -> str:
    if isinstance(error, APITimeoutError):
        return "OpenAI request timed out."
    if isinstance(error, APIConnectionError):
        return "Could not connect to OpenAI. Check network and proxy settings."
    if not isinstance(error, APIStatusError):
        return f"OpenAI SDK error ({type(error).__name__})."

    def safe(value: str) -> str:
        text = value.replace(key, "[redacted]")
        text = re.sub(r"(?i)\bbearer\s+\S+|\bsk-[\w.*-]+", "[redacted]", text)
        return " ".join(text.split())[:600]

    lines = [f"OpenAI HTTP {error.status_code} ({type(error).__name__})"]
    for label, value in (
        ("Code", error.code),
        ("Type", error.type),
        ("Parameter", error.param),
        ("Request ID", error.request_id),
    ):
        if isinstance(value, str) and value:
            lines.append(f"{label}: {safe(value)}")

    # Authentication messages sometimes echo a partial credential.
    if error.status_code == 401:
        lines.append("Authentication failed. Check your API key.")
    elif isinstance(error.body, dict):
        message = error.body.get("message")
        if isinstance(message, str) and message:
            lines.append(f"Message: {safe(message)}")
    return "\n".join(lines)
