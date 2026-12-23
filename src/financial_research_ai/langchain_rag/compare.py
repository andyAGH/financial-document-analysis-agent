"""Compare two splitting algorithms on identical page text without API calls."""

from pathlib import Path

from ..chunking import chunk_page
from ..reports import Page
from .splitter import BUDGETS, split_pages, token_count, word_count
from .loader import load_pages


def describe(label: str, text: str, spans: list[tuple[int, int]]) -> None:
    print(f"  {label} | character range | words | overlap (chars/words) | preview")
    end = 0
    for i, (left, right) in enumerate(spans, 1):
        content = text[left:right]
        shared = text[left:end]
        preview = " ".join(content.split())[:64]
        print(f"  {i:2} [{left:5},{right:5}) {len(content.split()):4} words  "
              f"{len(shared):3} chars/{len(shared.split()):2} words  {preview}")
        end = right


def compare(path: Path, page: int | None) -> None:
    docs = load_pages(path)
    if page is not None and not 1 <= page <= len(docs):
        raise ValueError(f"Choose a page from 1 to {len(docs)} for {path.name}.")
    original = recursive = boundaries = repeated = 0
    for doc in docs:
        number = doc.metadata["page"]
        text = doc.page_content
        rows = chunk_page(path.name, Page(number, text), 200, 30)
        chunks = split_pages([doc])
        original += len(rows)
        recursive += len(chunks)
        spans = []
        end = 0
        for chunk in chunks:
            left = chunk.metadata["start_index"]
            right = left + len(chunk.page_content)
            if left < 0 or text[left:right] != chunk.page_content or text[end:left].strip():
                raise ValueError(f"Unverified chunk offset on page {number}.")
            if spans:
                boundaries += 1
                repeated += int(left < end)
            spans.append((left, right))
            end = right
        if text[end:].strip():
            raise ValueError(f"Missing trailing text on page {number}.")
        if number == page:
            print(f"{path.name} | PDF page {number} | {len(text)} characters")
            describe("Original", text, [(r["start_char"], r["end_char"]) for r in rows])
            describe("Recursive", text, spans)
    print(f"{path.name}: {len(docs)} pages | original {original} | recursive {recursive}"
          f" | recursive boundaries with overlap {repeated}/{boundaries}")


def compare_budgets(paths: list[Path], page: int | None = None) -> None:
    """Measure the same pages in four configurations without calling an API."""
    from collections import Counter

    modes = ["original", *BUDGETS]
    totals = {mode: Counter() for mode in modes}
    for path in paths:
        docs = load_pages(path)
        if page is not None and not 1 <= page <= len(docs):
            raise ValueError(f"Choose a page from 1 to {len(docs)} for {path.name}.")
        print(path.name)
        for mode in modes:
            stats = Counter()
            for doc in docs:
                text = doc.page_content
                number = doc.metadata["page"]
                if mode == "original":
                    rows = chunk_page(path.name, Page(number, text), 200, 30)
                    spans = [(r["start_char"], r["text"]) for r in rows]
                else:
                    spans = [(c.metadata["start_index"], c.page_content)
                             for c in split_pages([doc], mode)]
                end = 0
                for i, (left, content) in enumerate(spans, 1):
                    shared = text[left:end]
                    words, tokens = word_count(content), token_count(content)
                    stats.update(chunks=1, tokens=tokens, short=int(words < 30),
                                 boundaries=int(i > 1), overlap=int(bool(shared.strip())))
                    stats["peak"] = max(stats["peak"], tokens)
                    end = left + len(content)
                    if number == page:
                        preview = " ".join(content.split())[:45]
                        print(f"  {mode} p{page} #{i} [{left},{end}) {words}w {tokens}t "
                              f"overlap {word_count(shared)}w/{token_count(shared)}t | {preview}")
            peak = max(totals[mode]["peak"], stats["peak"])
            totals[mode].update(stats)
            totals[mode]["peak"] = peak
            print(f"  {mode}: {stats['chunks']} chunks, {stats['tokens']} tokens")
    print("Totals | short = under 30 words | overlap = shared text across adjacent chunks")
    for mode, s in totals.items():
        print(f"{mode}: {s['chunks']} chunks, {s['tokens']} tokens, peak {s['peak']} tokens, "
              f"{s['short']} short, overlap {s['overlap']}/{s['boundaries']}")
