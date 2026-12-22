"""Analyze a synthetic income statement using the OpenAI Responses API."""

from openai import OpenAI
from openai.types.responses import Response

SAMPLE = """Synthetic annual results (USD millions)
Year   Revenue   Operating income
2024   100       15
2025   120       21
"""


def analyze_sample(client: OpenAI, model: str) -> Response:
    return client.responses.create(
        model=model,
        instructions=(
            "Use only the supplied figures. Show operating income divided by revenue "
            "for each year as a percentage. Report the change in percentage points. "
            "Do not speculate about causes. Keep the answer under 100 words."
        ),
        input=SAMPLE,
        max_output_tokens=1500,
        store=False,
    )
