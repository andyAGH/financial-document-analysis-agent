"""Export a small, explicit LangSmith trace without serialising graph state."""

import os
import sys
from contextlib import contextmanager
from datetime import datetime, timezone

from langsmith import Client
from langsmith.run_trees import RunTree


REGIONS = {
    "https://api.smith.langchain.com": "US",
    "https://apac.api.smith.langchain.com": "APAC",
    "https://eu.api.smith.langchain.com": "EU",
    "https://aws.api.smith.langchain.com": "AWS US",
}


def trace_endpoint():
    # Existing Windows terminals may predate a change to the user environment.
    if os.getenv("LANGSMITH_RUNS_ENDPOINTS"):
        return None
    endpoint = os.getenv("LANGSMITH_ENDPOINT") or os.getenv("LANGCHAIN_ENDPOINT")
    if endpoint or sys.platform != "win32":
        return endpoint
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as key:
            value = winreg.QueryValueEx(key, "LANGSMITH_ENDPOINT")[0]
    except OSError:
        return None
    # Never redirect credentials to an arbitrary registry URL.
    if isinstance(value, str) and value.rstrip("/") in REGIONS:
        return value.rstrip("/")
    return None


class StepTrace:
    def __init__(self):
        self.started = datetime.now(timezone.utc)
        self.steps = []
        self.region = "unresolved"

    def step(self, node, update):
        # Node names come from our compiled graph. Never export arbitrary update values.
        summary = {}
        if isinstance(update, dict):
            for key in ("hits", "searches", "calculations"):
                if isinstance(update.get(key), list):
                    summary[key] = len(update[key])
            if "verification" in update:
                summary["withheld"] = bool(update.get("stopped"))
            for message in update.get("messages") or []:
                name = getattr(message, "name", None)
                if name in ("search_reports", "calculate_ratio", "ask_human"):
                    summary["tool"] = name
        self.steps.append((node, datetime.now(timezone.utc), summary))

    def publish(self, mode, failed):
        ended = datetime.now(timezone.utc)
        project = os.getenv("LANGSMITH_PROJECT") or "financial-document-analysis-agent"
        client = Client(api_url=trace_endpoint(), auto_batch_tracing=False)
        try:
            self.region = REGIONS.get(client.api_url, "custom")
            root = RunTree(name="financial.ask", project_name=project, client=client,
                           inputs={"mode": mode}, start_time=self.started)
            # These intervals include time between updates, including human pauses.
            start = self.started
            for node, end, summary in self.steps:
                child = root.create_child(node, start_time=start)
                child.end(outputs=summary, end_time=end)
                start = end
            root.end(outputs={"steps": len(self.steps)}, end_time=ended,
                     error="Agent execution failed" if failed else None)
            root.post(exclude_child_runs=False)
            print(f"LangSmith trace ID: {root.id}", file=sys.stderr)
        finally:
            client.close()


def export_error(error):
    # The SDK wraps HTTP errors. Only expose the status, never the response body.
    cause = error
    for _ in range(8):
        status = getattr(getattr(cause, "response", None), "status_code", None)
        if isinstance(status, int):
            hint = {
                401: "Check LANGSMITH_API_KEY and the workspace region.",
                403: "Check LANGSMITH_ENDPOINT, workspace access and key permissions.",
                429: "Check LangSmith rate limits and quotas.",
            }.get(status, "Check the LangSmith service and endpoint.")
            return f"HTTP {status}. {hint}"
        cause = cause.__cause__ or cause.__context__
        if cause is None:
            break
    return f"{type(error).__name__}. Check LangSmith configuration and connectivity."


@contextmanager
def trace_run(enabled, mode):
    if not enabled:
        yield None
        return
    if not os.getenv("LANGSMITH_API_KEY", "").strip():
        raise ValueError("Set LANGSMITH_API_KEY or omit --langsmith.")
    monitor = StepTrace()
    failed = True
    try:
        yield monitor
        failed = False
    finally:
        # A telemetry outage must never replace the answer or the original exception.
        try:
            monitor.publish(mode, failed)
        except Exception as exc:
            print(f"LangSmith export failed. Region={monitor.region}. {export_error(exc)}", file=sys.stderr)
