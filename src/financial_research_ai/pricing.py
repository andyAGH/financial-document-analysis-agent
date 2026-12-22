"""Standard text pricing in USD per million tokens, with 30-minute cache writes."""

import re
from decimal import Decimal

from openai.types.responses.response_usage import ResponseUsage


def estimate_usd(model: str, usage: ResponseUsage) -> Decimal | None:
    # https://developers.openai.com/api/docs/models/gpt-6.1-terra
    # https://developers.openai.com/api/docs/models/gpt-6.2-sol
    name = re.sub(r"-\d{4}-\d{2}-\d{2}$", "", model)
    rates = {
        "gpt-6.1-terra": ("1", "0.05", "1.25", "5"),
        "gpt-6.2-sol": ("2", "0.10", "2.50", "10"),
    }
    if name not in rates:
        return None

    details = usage.input_tokens_details
    cached = getattr(details, "cached_tokens", 0) or 0
    written = getattr(details, "cache_write_tokens", 0) or 0
    uncached = usage.input_tokens - cached - written
    standard, read, write, output = map(Decimal, rates[name])
    input_cost = uncached * standard + cached * read + written * write
    output_cost = usage.output_tokens * output

    if usage.input_tokens > 272_000:
        input_cost *= 2
        output_cost *= Decimal("1.5")
    return (input_cost + output_cost) / 1_000_000
