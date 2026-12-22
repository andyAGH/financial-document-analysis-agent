"""Read text locally and keep one-based PDF page numbers for citations."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from pypdf import PdfReader
from pypdf.constants import UserAccessPermissions
from pypdf.errors import FileNotDecryptedError, PyPdfError


@dataclass(frozen=True)
class Page:
    number: int
    text: str


def read_pages(path: Path, page: int | None = None) -> list[Page]:
    with path.open("rb") as stream:
        if b"%PDF-" not in stream.read(1024):
            raise ValueError("Expected a PDF file.")
        stream.seek(0)
        try:
            reader = PdfReader(stream)
            count = len(reader.pages)
            permissions = reader.user_access_permissions
            if permissions is not None and not (permissions & UserAccessPermissions.EXTRACT):
                raise ValueError("This PDF does not permit text extraction.")
            if not count:
                raise ValueError("This PDF has no pages.")
            if page is not None and not 1 <= page <= count:
                raise ValueError(f"Choose a PDF page from 1 to {count}.")
            numbers = [page] if page is not None else range(1, count + 1)
            pages = []
            for number in numbers:
                text = reader.pages[number - 1].extract_text(extraction_mode="layout")
                pages.append(Page(number, text.strip()))
            return pages
        except FileNotDecryptedError as exc:
            raise ValueError("This PDF requires a password. Use an unlocked copy.") from exc
        except (PyPdfError, RecursionError) as exc:
            raise ValueError("Cannot parse this PDF. Check the file or try another copy.") from exc


def show_report(path: Path, page: int | None, output: Path | None) -> None:
    pages = read_pages(path, page)
    readable = [p for p in pages if p.text]
    print(f"{path.name} | Pages read: {len(pages)} | With text: {len(readable)}")
    if not readable:
        raise ValueError("No text found. Blank or scanned pages may require OCR.")
    if len(readable) < len(pages):
        missing = ", ".join(str(p.number) for p in pages if not p.text)
        print(f"No text found on PDF pages: {missing}. Check for scans or blank pages.")
    first = readable[0]
    print(f"PDF page {first.number}")
    print(first.text if page else first.text[:800])
    if output:
        data = {"source": path.name, "pages": [asdict(p) for p in pages]}
        with output.open("x", encoding="utf-8") as target:
            json.dump(data, target, ensure_ascii=False, indent=2)
        print(f"Saved {output}")
