"""Page-local recursive splitters with explicit length units."""

from functools import cache

import tiktoken
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

BUDGETS = {"characters": (1000, 150), "words": (200, 30), "tokens": (400, 60)}


@cache
def encoding():
    return tiktoken.encoding_for_model("text-embedding-3-small")


def token_count(text: str) -> int:
    return len(encoding().encode_ordinary(text))


def word_count(text: str) -> int:
    return len(text.split())


def split_pages(pages: list[Document], unit: str = "words") -> list[Document]:
    size, overlap = BUDGETS[unit]
    measure = {"words": word_count, "tokens": token_count, "characters": len}[unit]
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=size, chunk_overlap=overlap, length_function=measure,
        separators=["\n\n", "\n", " ", ""],
    )
    chunks = []
    for page in pages:
        text = page.page_content
        end = 0
        for chunk in splitter.split_documents([page]):
            part = chunk.page_content
            # LangChain's built-in start-index calculation assumes character overlap.
            # Find a forward-moving match that leaves no non-whitespace gap.
            left = text.find(part, max(0, end - len(part) + 1))
            while left >= 0 and left < end and measure(text[left:end]) > overlap:
                left = text.find(part, left + 1)
            if left < 0 or text[end:left].strip():
                raise ValueError(f"Cannot align {unit} chunk on page {page.metadata.get('page')}.")
            end = left + len(part)
            chunk.metadata["start_index"] = left
            chunks.append(chunk)
        if text[end:].strip():
            raise ValueError("Splitter left trailing text uncovered.")
    return chunks
