"""Structure-aware document chunking module.

Splits document text into manageable chunks with configurable size and overlap,
preserving paragraph, bullet point, and section boundaries.
Detects common section headings (e.g. SUMMARY, EDUCATION, TECHNICAL SKILLS, PROJECTS),
injects section context prefixes into chunks, and populates chunk metadata.
"""

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from app.config import settings

logger = logging.getLogger("reasoning_agent.ingestion.chunker")

# Recognized section headings mapping canonical headings to common variants
KNOWN_SECTION_CATEGORIES: Dict[str, List[str]] = {
    "SUMMARY": [
        "SUMMARY",
        "PROFESSIONAL SUMMARY",
        "EXECUTIVE SUMMARY",
        "CAREER OBJECTIVE",
        "OBJECTIVE",
        "ABOUT ME",
        "PROFILE",
    ],
    "EDUCATION": [
        "EDUCATION",
        "ACADEMIC BACKGROUND",
        "ACADEMIC QUALIFICATIONS",
    ],
    "TECHNICAL SKILLS": [
        "TECHNICAL SKILLS",
        "SKILLS",
        "CORE COMPETENCIES",
        "AREAS OF EXPERTISE",
        "TECHNOLOGIES",
        "TECH STACK",
    ],
    "PROJECTS": [
        "PROJECTS",
        "ACADEMIC PROJECTS",
        "PERSONAL PROJECTS",
        "KEY PROJECTS",
    ],
    "EXPERIENCE": [
        "EXPERIENCE",
        "WORK EXPERIENCE",
        "PROFESSIONAL EXPERIENCE",
        "EMPLOYMENT HISTORY",
        "WORK HISTORY",
    ],
    "CERTIFICATIONS": [
        "CERTIFICATIONS",
        "CERTIFICATIONS & LICENSES",
        "COURSES & CERTIFICATIONS",
        "LICENSES & CERTIFICATIONS",
        "CERTIFICATES",
    ],
    "ACHIEVEMENTS": [
        "ACHIEVEMENTS",
        "AWARDS",
        "HONORS & AWARDS",
        "AWARDS & ACHIEVEMENTS",
    ],
    "LEADERSHIP": [
        "HACKATHON & LEADERSHIP",
        "LEADERSHIP",
        "HACKATHONS",
        "LEADERSHIP & ACTIVITIES",
        "EXTRACURRICULAR ACTIVITIES",
        "VOLUNTEERING",
        "ACTIVITIES",
    ],
    "PUBLICATIONS": [
        "PUBLICATIONS",
        "RESEARCH & PUBLICATIONS",
        "RESEARCH",
    ],
}

# Core section keywords used for boundary verification
SECTION_KEYWORDS: List[str] = [
    "SUMMARY",
    "EDUCATION",
    "SKILL",
    "SKILLS",
    "PROJECT",
    "PROJECTS",
    "EXPERIENCE",
    "CERTIFICATION",
    "CERTIFICATIONS",
    "ACHIEVEMENT",
    "ACHIEVEMENTS",
    "AWARD",
    "AWARDS",
    "LEADERSHIP",
    "HACKATHON",
    "HACKATHONS",
    "PUBLICATION",
    "PUBLICATIONS",
]


@dataclass
class DocumentChunk:
    """Represents an extracted chunk of text with complete metadata."""

    chunk_id: str
    text: str
    document_id: str
    filename: str
    chunk_index: int
    page_number: Optional[int]
    source: str
    metadata: Dict[str, Any]


def detect_section_heading(line: str) -> Optional[str]:
    """Detects if a single text line represents a section heading.

    Args:
        line: Text line to test.

    Returns:
        The detected heading name (e.g. 'PROJECTS') or None if not a heading.
    """
    s = line.strip()
    if not s or len(s) > 55:
        return None

    # Exclude common non-heading lines (emails, URLs, pipe-separated titles, sentences)
    if any(c in s for c in ["@", "http://", "https://", "www.", "|", ",", ";"]):
        return None
    if s.endswith((".", "!", "?")):
        return None

    clean = s.lstrip("#*- \t").rstrip(": \t").strip()
    upper = clean.upper()

    # Direct match against recognized section heading patterns
    for canon, patterns in KNOWN_SECTION_CATEGORIES.items():
        if upper in patterns:
            return canon

    # Keyword check: line must be uppercase or titlecase and contain a core section keyword
    words = re.findall(r"\b[A-Za-z]+\b", upper)
    if not words or len(words) > 5:
        return None

    matching_keywords = [w for w in words if w in SECTION_KEYWORDS]
    if matching_keywords and (s.isupper() or s.istitle()):
        for canon, patterns in KNOWN_SECTION_CATEGORIES.items():
            if any(p in upper for p in patterns):
                return canon
        return upper

    return None


def split_text_into_sections(text: str) -> List[Tuple[Optional[str], str]]:
    """Splits a document page text into sections based on detected headings.

    Args:
        text: Raw page text.

    Returns:
        List of (section_name, section_body) tuples. section_name is None for
        text appearing before the first heading.
    """
    lines = text.splitlines()
    sections: List[Tuple[Optional[str], List[str]]] = []
    current_heading: Optional[str] = None
    current_lines: List[str] = []

    for line in lines:
        detected = detect_section_heading(line)
        if detected:
            if current_lines or current_heading:
                content = "\n".join(current_lines).strip()
                if content:
                    sections.append((current_heading, current_lines))
            current_heading = detected
            current_lines = []
        else:
            current_lines.append(line)

    if current_lines or current_heading:
        content = "\n".join(current_lines).strip()
        if content:
            sections.append((current_heading, current_lines))

    result: List[Tuple[Optional[str], str]] = []
    for h, l in sections:
        body = "\n".join(l).strip()
        if body:
            result.append((h, body))
    return result


def find_best_split_point(text: str, max_pos: int, min_pos: int) -> int:
    """Finds the most natural boundary (paragraph, bullet, line, sentence, word)
    to split text between min_pos and max_pos.
    """
    sub = text[:max_pos]

    # 1. Paragraph boundary (\n\n)
    idx = sub.rfind("\n\n", min_pos)
    if idx != -1:
        return idx + 2

    # 2. Bullet point or list item boundary
    for bullet in ["\n●", "\n•", "\n- ", "\n* "]:
        idx = sub.rfind(bullet, min_pos)
        if idx != -1:
            return idx + 1

    # 3. Line break
    idx = sub.rfind("\n", min_pos)
    if idx != -1:
        return idx + 1

    # 4. Sentence boundary (. , ! , ? )
    for punct in [". ", "? ", "! "]:
        idx = sub.rfind(punct, min_pos)
        if idx != -1:
            return idx + 2

    # 5. Word boundary (space)
    idx = sub.rfind(" ", min_pos)
    if idx != -1:
        return idx + 1

    # Fallback to max_pos
    return max_pos


def split_section_into_chunks(
    body: str,
    section_name: Optional[str],
    chunk_size: int,
    chunk_overlap: int,
) -> List[str]:
    """Splits section body text into overlapping chunks, injecting section context."""
    prefix = f"[Section: {section_name}]\n" if section_name else ""
    effective_chunk_size = max(chunk_size - len(prefix), 200)
    effective_overlap = min(chunk_overlap, effective_chunk_size // 2)

    text = body.strip()
    if not text:
        return []

    # If the entire section fits comfortably in one chunk
    if len(text) <= effective_chunk_size:
        return [prefix + text]

    chunks: List[str] = []
    start = 0
    text_len = len(text)

    while start < text_len:
        if text_len - start <= effective_chunk_size:
            chunk_slice = text[start:].strip()
            if chunk_slice:
                chunks.append(prefix + chunk_slice)
            break

        target_end = start + effective_chunk_size
        min_split = max(start + effective_chunk_size - effective_overlap, start + 1)

        split_pos = find_best_split_point(
            text[start:target_end],
            target_end - start,
            min_split - start,
        )
        actual_end = start + split_pos

        chunk_slice = text[start:actual_end].strip()
        if chunk_slice:
            chunks.append(prefix + chunk_slice)

        # Calculate next start with overlap, snapping to a clean boundary
        next_target_start = max(start + 1, actual_end - effective_overlap)
        if next_target_start < actual_end:
            # Snap forward to next line or word boundary
            line_idx = text.find("\n", next_target_start, actual_end)
            if line_idx != -1 and line_idx + 1 < actual_end:
                start = line_idx + 1
            else:
                space_idx = text.find(" ", next_target_start, actual_end)
                if space_idx != -1 and space_idx + 1 < actual_end:
                    start = space_idx + 1
                else:
                    start = next_target_start
        else:
            start = actual_end

    return chunks


def chunk_document(
    pages: List[Tuple[int, str]],
    document_id: str,
    filename: str,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> List[DocumentChunk]:
    """Splits extracted document pages into structure-aware overlapping chunks.

    Preserves paragraph and section boundaries, avoids slicing words or bullet points,
    detects section headings, injects section context, and retains all metadata.

    Args:
        pages: List of (page_number, text) tuples.
        document_id: Unique document identifier.
        filename: Original filename of the document.
        chunk_size: Maximum character length per chunk. Defaults to settings.CHUNK_SIZE.
        chunk_overlap: Character overlap between consecutive chunks. Defaults to settings.CHUNK_OVERLAP.

    Returns:
        List of DocumentChunk objects with complete metadata.

    Raises:
        ValueError: If chunk_size <= chunk_overlap or chunk_size <= 0.
    """
    if chunk_size is None:
        chunk_size = settings.CHUNK_SIZE
    if chunk_overlap is None:
        chunk_overlap = settings.CHUNK_OVERLAP

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap cannot be negative.")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be strictly less than chunk_size.")

    clean_filename = Path(filename).name
    chunks: List[DocumentChunk] = []
    global_chunk_idx = 0

    for page_num, raw_text in pages:
        text = raw_text.strip() if raw_text else ""
        if not text:
            continue

        # Split page into section blocks
        sections = split_text_into_sections(text)

        for section_name, section_body in sections:
            section_chunks = split_section_into_chunks(
                body=section_body,
                section_name=section_name,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )

            for chunk_text in section_chunks:
                chunk_id = f"{document_id}_chunk_{global_chunk_idx}"
                metadata = {
                    "document_id": document_id,
                    "filename": clean_filename,
                    "chunk_index": global_chunk_idx,
                    "page_number": page_num,
                    "source": clean_filename,
                    "section": section_name or "",
                }
                chunks.append(
                    DocumentChunk(
                        chunk_id=chunk_id,
                        text=chunk_text,
                        document_id=document_id,
                        filename=clean_filename,
                        chunk_index=global_chunk_idx,
                        page_number=page_num,
                        source=clean_filename,
                        metadata=metadata,
                    )
                )
                global_chunk_idx += 1

    logger.info(
        f"Document '{clean_filename}' chunked into {len(chunks)} structure-aware chunk(s) "
        f"(size={chunk_size}, overlap={chunk_overlap})."
    )
    return chunks
