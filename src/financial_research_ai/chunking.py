"""Build searchable passages with exact locations in the extracted page text."""

import json
import re
from pathlib import Path

from .reports import Page, read_pages


def chunk_page(source: str, page: Page, size: int, overlap: int) -> list[dict]:
    """Cap passages by whitespace-delimited words and prefer nearby line ends."""
    if not 0 <= overlap < size:
        raise ValueError("Require 0 <= overlap < chunk size.")
    words = list(re.finditer(r"\S+", page.text))
    chunks = []
    start = 0
    while start < len(words):
        stop = min(start + size, len(words))
        if stop < len(words):
            # Search the last fifth for a row boundary, always advancing.
            lower = start + max(overlap + 1, size - size // 5)
            for cut in range(stop, lower - 1, -1):
                if "\n" in page.text[words[cut - 1].end():words[cut].start()]:
                    stop = cut
                    break
        left, right = words[start].start(), words[stop - 1].end()
        index = len(chunks) + 1
        chunks.append({
            "chunk_id": f"{source}:p{page.number}:c{index}",
            "source": source,
            "page": page.number,
            "chunk_index": index,
            "start_char": left,
            "end_char": right,
            "word_count": stop - start,
            "text": page.text[left:right],
        })
        if stop == len(words):
            break
        start = stop - overlap
    return chunks


def export_chunks(paths: list[Path], output: Path, size: int, overlap: int) -> None:
    if len({p.name.casefold() for p in paths}) != len(paths):
        raise ValueError("Use distinct PDF filenames so citation IDs are unique.")
    if output.exists():
        raise FileExistsError(f"{output} already exists. Choose a new --output path.")
    chunks = []
    for path in paths:
        pages = read_pages(path)
        before = len(chunks)
        for page in pages:
            chunks.extend(chunk_page(path.name, page, size, overlap))
        count = len(chunks) - before
        if not count:
            raise ValueError(f"No text in {path.name}. Check for scanned pages.")
        skipped = [p.number for p in pages if not p.text.strip()]
        if skipped:
            print(f"{path.name}: skipped pages without text {skipped}")
        print(f"{path.name}: {len(pages)} pages, {count} chunks")
    data = {"chunk_size_words": size, "overlap_words": overlap, "chunks": chunks}
    with output.open("x", encoding="utf-8") as target:
        json.dump(data, target, ensure_ascii=False, indent=2)
    print(f"Saved {len(chunks)} chunks to {output}")
