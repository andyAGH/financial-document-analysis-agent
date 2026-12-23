"""Local PDF adapter for the optional pipeline."""

from pathlib import Path

from langchain_core.documents import Document


def load_pages(path: Path) -> list[Document]:
    from langchain_community.document_loaders import PyPDFLoader

    pages = PyPDFLoader(str(path), mode="page", extraction_mode="layout").load()
    for page in pages:
        page.page_content = page.page_content.strip()
        page.metadata = {"source": path.name, "page": page.metadata["page"] + 1}
    return pages
