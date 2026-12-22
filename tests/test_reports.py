"""Exercise real PDF parsing without network calls or external files."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from financial_research_ai.__main__ import main
from financial_research_ai.reports import read_pages, show_report


class ReportTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "Annual Results.pdf"
        writer = PdfWriter()
        writer.add_blank_page(612, 792)
        page = writer.add_blank_page(612, 792)
        font = DictionaryObject({
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        })
        page[NameObject("/Resources")] = DictionaryObject({
            NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})
        })
        stream = DecodedStreamObject()
        stream.set_data(b"BT /F1 12 Tf 40 700 Td (Revenue 120 million) Tj ET")
        page[NameObject("/Contents")] = stream
        writer.write(self.path)

    def test_cli_without_key(self):
        target = self.path.with_suffix(".json")
        argv = ["app", "read", str(self.path), "--output", str(target)]
        with patch("sys.argv", argv), patch.dict("os.environ", {"OPENAI_API_KEY": ""}), \
                redirect_stdout(io.StringIO()) as out:
            main()
        self.assertIn("PDF page 2", out.getvalue())
        data = json.loads(target.read_text(encoding="utf-8"))
        self.assertEqual(data["source"], self.path.name)
        self.assertEqual(data["pages"], [
            {"number": 1, "text": ""}, {"number": 2, "text": "Revenue 120 million"}
        ])

    def test_page_selection(self):
        pages = read_pages(self.path, 2)
        self.assertEqual([p.number for p in pages], [2])
        for number in (0, 3):
            with self.assertRaisesRegex(ValueError, "1 to 2"):
                read_pages(self.path, number)

    def test_blank_page(self):
        with redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "OCR"):
            show_report(self.path, 1, None)

    def test_no_overwrite(self):
        with redirect_stdout(io.StringIO()), self.assertRaises(FileExistsError):
            show_report(self.path, 2, self.path)

    def test_invalid_file(self):
        self.path.write_bytes(b"not a report")
        with self.assertRaisesRegex(ValueError, "Expected a PDF"):
            read_pages(self.path)

    def test_encrypted(self):
        writer = PdfWriter()
        writer.add_blank_page(612, 792)
        writer.encrypt("test")
        writer.write(self.path)
        with self.assertRaisesRegex(ValueError, "unlocked"):
            read_pages(self.path)

    def test_encrypted_but_readable(self):
        writer = PdfWriter()
        writer.add_blank_page(612, 792)
        writer.encrypt("", owner_password="test")
        writer.write(self.path)
        self.assertEqual(len(read_pages(self.path)), 1)

    def test_extraction_restricted(self):
        from pypdf.constants import UserAccessPermissions

        writer = PdfWriter()
        writer.add_blank_page(612, 792)
        writer.encrypt("", owner_password="test", permissions_flag=UserAccessPermissions.PRINT)
        writer.write(self.path)
        with self.assertRaisesRegex(ValueError, "does not permit"):
            read_pages(self.path)
