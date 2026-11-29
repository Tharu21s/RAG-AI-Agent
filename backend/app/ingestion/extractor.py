"""Text extraction module for PDF and TXT documents.

Supports extracting text from PDF (preserving page numbers) using pypdf,
and reading UTF-8 encoded TXT files with appropriate error handling.
"""

import io
import logging
from pathlib import Path
from typing import List, Tuple
import pypdf
from pypdf.errors import PyPdfError

logger = logging.getLogger("reasoning_agent.ingestion.extractor")

ALLOWED_EXTENSIONS = {".pdf", ".txt"}


def extract_text_from_file(file_bytes: bytes, filename: str) -> List[Tuple[int, str]]:
    """Extracts text content and page numbers from PDF or TXT file bytes.

    Args:
        file_bytes: Raw binary content of the file.
        filename: Name of the uploaded file.

    Returns:
        List of tuples: (page_number, page_text). Page numbers are 1-indexed.

    Raises:
        ValueError: For unsupported file types, empty files, corrupted files,
            or files with no extractable text.
    """
    if not file_bytes:
        raise ValueError("Uploaded file is empty.")

    clean_filename = Path(filename).name
    ext = Path(clean_filename).suffix.lower()

    if ext not in ALLOWED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{ext}'. Only .pdf and .txt files are supported."
        )

    pages: List[Tuple[int, str]] = []

    if ext == ".pdf":
        try:
            stream = io.BytesIO(file_bytes)
            reader = pypdf.PdfReader(stream)

            if reader.is_encrypted:
                try:
                    # Attempt empty password decryption; pypdf>=5 returns 0/NOT_DECRYPTED on failure
                    decrypt_result = reader.decrypt("")
                except Exception:
                    decrypt_result = 0
                if not decrypt_result:
                    raise ValueError(
                        "Password-protected or encrypted PDF files are not supported."
                    )

            if len(reader.pages) == 0:
                raise ValueError("PDF file contains no pages.")

            for idx, page in enumerate(reader.pages):
                page_text = page.extract_text() or ""
                pages.append((idx + 1, page_text))

        except PyPdfError as err:
            logger.warning(f"Failed to read PDF '{clean_filename}': {err}")
            raise ValueError("Invalid or corrupted PDF file.") from err
        except Exception as err:
            if isinstance(err, ValueError):
                raise
            logger.warning(f"Unexpected error extracting PDF '{clean_filename}': {err}")
            raise ValueError("Invalid or corrupted PDF file.") from err

    elif ext == ".txt":
        try:
            text = file_bytes.decode("utf-8")
        except UnicodeDecodeError:
            try:
                text = file_bytes.decode("utf-8-sig")
            except UnicodeDecodeError as err:
                logger.warning(f"Failed to decode text file '{clean_filename}': {err}")
                raise ValueError("Invalid text file encoding. UTF-8 encoding is required.") from err

        pages.append((1, text))

    # Verify that at least some non-whitespace text was extracted
    total_text = "".join(text for _, text in pages).strip()
    if not total_text:
        raise ValueError("Document contains no extractable text.")

    logger.info(
        f"Extracted {len(pages)} page(s) from '{clean_filename}' "
        f"({len(total_text)} characters total)."
    )
    return pages
