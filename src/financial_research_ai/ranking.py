"""Local lexical ranking and equal-weight reciprocal rank fusion."""

import math
import re
from collections import Counter

# Keep fiscal years and decimals intact. Normalize thousands separators.
TERM = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?|[^\W_]+")
STOP = frozenset("a an and are did do for how in is of on the to was were what why".split())


def terms(text: str) -> list[str]:
    words = TERM.findall(text.casefold())
    return [word.replace(",", "") for word in words if word not in STOP]


def bm25(question: str, documents: dict[str, str]) -> dict[str, float]:
    """Score matching chunks with BM25 using k1=1.2 and b=0.75."""
    k1, b = 1.2, 0.75
    query = sorted(set(terms(question)))
    counts = {key: Counter(terms(text)) for key, text in documents.items()}
    n = len(counts)
    total = sum(c.total() for c in counts.values())
    if not total or not query:
        return {}
    average = total / n
    weights = {}
    for word in query:
        df = sum(word in c for c in counts.values())
        weights[word] = math.log1p((n - df + 0.5) / (df + 0.5))
    scores = {}
    for key, freq in counts.items():
        penalty = k1 * (1 - b + b * freq.total() / average)
        score = sum(weights[w] * freq[w] * (k1 + 1) / (freq[w] + penalty)
                    for w in query if w in freq)
        if score:
            scores[key] = score
    return scores


def ranked(scores: dict[str, float], limit: int) -> list[str]:
    return sorted(scores, key=lambda key: (-scores[key], key))[:limit]


def fuse(*rankings: list[str]) -> dict[str, float]:
    """One vote per chunk per list. Missing chunks receive no vote."""
    scores = Counter()
    for ranking in rankings:
        for rank, key in enumerate(dict.fromkeys(ranking), start=1):
            scores[key] += 1 / (60 + rank)
    return dict(scores)
