"""Extract plain text from uploaded PDF and TXT files."""

import re
from io import BytesIO
from pathlib import PurePath

from pypdf import PdfReader
from pypdf.errors import PdfReadError

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".pdf", ".txt"})


class ExtractionError(Exception):
    """Base class for all text-extraction failures."""


class UnsupportedFileTypeError(ExtractionError):
    """The file extension is not .pdf or .txt."""


class CorruptFileError(ExtractionError):
    """The file could not be read (damaged or password protected)."""


class EmptyDocumentError(ExtractionError):
    """The file was readable but contained no extractable text."""


def extract_text(filename: str, content: bytes) -> str:
    """Return cleaned plain text from an uploaded file.

    Args:
        filename: Original file name, used only to detect the file type.
        content: Raw bytes of the uploaded file.

    Raises:
        UnsupportedFileTypeError: If the extension is not supported.
        CorruptFileError: If the file cannot be parsed.
        EmptyDocumentError: If no text could be extracted.
    """
    extension = PurePath(filename).suffix.lower()

    if extension == ".pdf":
        raw_text = _extract_pdf(content)
    elif extension == ".txt":
        raw_text = _extract_txt(content)
    else:
        allowed = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise UnsupportedFileTypeError(
            f"Unsupported file type '{extension or 'none'}'. Allowed: {allowed}."
        )

    cleaned = _clean_text(raw_text)
    if not cleaned:
        raise EmptyDocumentError(
            "No text could be extracted. The file may be empty or a scanned PDF."
        )
    return cleaned


def _extract_pdf(content: bytes) -> str:
    """Read every page of a PDF and join the text with blank lines."""
    try:
        reader = PdfReader(BytesIO(content))
        if reader.is_encrypted:
            raise CorruptFileError("The PDF is password protected.")
        pages: list[str] = [page.extract_text() or "" for page in reader.pages]
    except (PdfReadError, ValueError, OSError) as exc:
        raise CorruptFileError(f"Could not read the PDF: {exc}") from exc
    return "\n\n".join(pages)


def _extract_txt(content: bytes) -> str:
    """Decode a text file, trying UTF-8 first and falling back to Latin-1."""
    try:
        return content.decode("utf-8-sig")  # also strips a BOM if present
    except UnicodeDecodeError:
        return content.decode("latin-1")  # never fails, may show odd characters


def _clean_text(text: str) -> str:
    """Normalise line endings and whitespace but keep paragraph breaks."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\x00", "")  # null bytes sometimes appear in PDFs
    text = re.sub(r"[ \t]+\n", "\n", text)  # trailing spaces on lines
    text = re.sub(r"\n{3,}", "\n\n", text)  # 3+ blank lines become 1
    return text.strip()