from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

from .schemas import ClauseChunk

INLINE_CLAUSE_RE = re.compile(
    r"(?P<clause>(?:GB|SH|HG|NB|DL)\s*\d{4,6}(?:[-—]\d{4})?\s+\d+(?:\.\d+)*)\s*(?P<body>.+)"
)
HEADING_RE = re.compile(r"^\s*\[?(?P<section>\d+(?:\.\d+)*)\s+(?P<title>[^\]\(]+)")
STANDARD_ID_RE = re.compile(r"(GB|SH|HG|NB|DL)\s*[-]?\s*(\d{4,6}(?:[-—]\d{4})?)")
TOKEN_RE = re.compile(r"[\u4e00-\u9fffA-Za-z0-9]{2,}")


def normalize_text(text: str) -> str:
    text = re.sub(r"!\[[^\]]*\]\([^)]+\)", " ", text)
    text = re.sub(r"\{[^}]+\}", " ", text)
    text = re.sub(r"\[[^\]]+\]\([^)]+\)", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def detect_standard_id(text: str, source_name: str) -> str:
    match = STANDARD_ID_RE.search(text)
    if match:
        prefix = match.group(1)
        suffix = match.group(2).replace("—", "-")
        return f"{prefix}{suffix}"
    return Path(source_name).stem.upper()


def extract_keywords(text: str, limit: int = 8) -> List[str]:
    tokens = TOKEN_RE.findall(text)
    seen = set()
    keywords: List[str] = []
    for token in tokens:
        if token in seen:
            continue
        seen.add(token)
        keywords.append(token)
        if len(keywords) >= limit:
            break
    return keywords


def infer_applicable_objects(text: str) -> List[str]:
    candidates = ["储罐", "泵", "管道", "阀门", "仪表", "保护", "电缆", "断路器", "互感器", "开关柜"]
    return [candidate for candidate in candidates if candidate in text]


def build_chunks_from_inline_text(text: str, source_path: str) -> List[ClauseChunk]:
    chunks: List[ClauseChunk] = []
    for index, raw_line in enumerate(text.splitlines(), start=1):
        line = normalize_text(raw_line)
        if not line:
            continue
        match = INLINE_CLAUSE_RE.match(line)
        if not match:
            continue
        clause_id = re.sub(r"\s+", " ", match.group("clause")).strip()
        body = match.group("body").strip()
        chunk_id = f"{Path(source_path).stem}:{index}"
        title = clause_id
        chunks.append(
            ClauseChunk(
                chunk_id=chunk_id,
                clause_id=clause_id,
                title=title,
                body=body,
                keywords=extract_keywords(body),
                applicable_objects=infer_applicable_objects(body),
                source_path=source_path,
                source_span=f"line:{index}",
            )
        )
    return chunks


def build_chunks_from_markdown(text: str, source_path: str) -> List[ClauseChunk]:
    standard_id = detect_standard_id(text, source_path)
    chunks: List[ClauseChunk] = []
    current_section = ""
    current_title = ""
    current_lines: List[str] = []
    line_start = 1

    def flush(end_line: int) -> None:
        nonlocal current_section, current_title, current_lines, line_start
        body = normalize_text(" ".join(current_lines))
        if not current_section or len(body) < 20:
            current_lines = []
            return
        clause_id = f"{standard_id} {current_section}"
        chunk_id = f"{Path(source_path).stem}:{current_section}"
        chunks.append(
            ClauseChunk(
                chunk_id=chunk_id,
                clause_id=clause_id,
                title=current_title or clause_id,
                body=body,
                keywords=extract_keywords(body),
                applicable_objects=infer_applicable_objects(body),
                source_path=source_path,
                source_span=f"line:{line_start}-{end_line}",
            )
        )
        current_lines = []

    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        cleaned = normalize_text(raw_line)
        if not cleaned:
            continue
        heading_match = HEADING_RE.match(cleaned)
        if heading_match:
            flush(line_no - 1)
            current_section = heading_match.group("section")
            current_title = heading_match.group("title").strip()
            current_lines = [cleaned]
            line_start = line_no
        elif current_section:
            current_lines.append(cleaned)
    flush(len(text.splitlines()))
    return chunks


def load_corpus_from_paths(paths: Sequence[str | Path]) -> List[ClauseChunk]:
    chunks: List[ClauseChunk] = []
    for path in paths:
        path_obj = Path(path)
        text = path_obj.read_text(encoding="utf-8")
        inline_chunks = build_chunks_from_inline_text(text, str(path_obj))
        if inline_chunks:
            chunks.extend(inline_chunks)
        else:
            chunks.extend(build_chunks_from_markdown(text, str(path_obj)))
    return chunks


def load_corpus_from_directory(directory: str | Path) -> List[ClauseChunk]:
    paths = sorted(Path(directory).glob("*.md"))
    return load_corpus_from_paths(paths)


def load_corpus_from_documents(documents: Iterable[Dict[str, str]]) -> List[ClauseChunk]:
    chunks: List[ClauseChunk] = []
    for index, document in enumerate(documents, start=1):
        text = document.get("text", "")
        source_path = document.get("source_path") or f"inline://document-{index}"
        inline_chunks = build_chunks_from_inline_text(text, source_path)
        if inline_chunks:
            chunks.extend(inline_chunks)
        else:
            chunks.extend(build_chunks_from_markdown(text, source_path))
    return chunks
