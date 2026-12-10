from io import BytesIO

import pytest
from pypdf import PdfWriter

from app.services.extraction import (
    CorruptFileError,
    EmptyDocumentError,
    UnsupportedFileTypeError,
    extract_text,
)


def test_txt_is_extracted_and_cleaned() -> None:
    content = b"Hello   \r\n\r\n\r\n\r\nWorld"
    assert extract_text("a.txt", content) == "Hello\n\nWorld"


def test_extension_check_is_case_insensitive() -> None:
    assert extract_text("NOTES.TXT", b"hi") == "hi"


def test_unsupported_extension_is_rejected() -> None:
    with pytest.raises(UnsupportedFileTypeError):
        extract_text("data.docx", b"whatever")


def test_empty_txt_is_rejected() -> None:
    with pytest.raises(EmptyDocumentError):
        extract_text("empty.txt", b"   \n  ")


def test_garbage_pdf_is_rejected() -> None:
    with pytest.raises(CorruptFileError):
        extract_text("fake.pdf", b"this is not a pdf")


def test_blank_pdf_counts_as_empty() -> None:
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    buffer = BytesIO()
    writer.write(buffer)
    with pytest.raises(EmptyDocumentError):
        extract_text("blank.pdf", buffer.getvalue())