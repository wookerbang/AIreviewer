from __future__ import annotations

from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class ClauseChunk(BaseModel):
    chunk_id: str
    clause_id: str
    title: str
    body: str
    keywords: List[str] = Field(default_factory=list)
    applicable_objects: List[str] = Field(default_factory=list)
    source_path: str
    source_span: str = ""


class RetrievalTrace(BaseModel):
    query: str
    chunk_id: str
    clause_id: str
    score: float
    rerank_score: float = 0.0
    matched_object: str = ""
    source_span: str = ""
    title: str = ""
    body_preview: str = ""


class RAGRunOutput(BaseModel):
    queries: List[str] = Field(default_factory=list)
    retrieval_traces: List[RetrievalTrace] = Field(default_factory=list)
    grouped_clauses: Dict[str, Dict[str, object]] = Field(default_factory=dict)
    coverage_stats: Dict[str, object] = Field(default_factory=dict)
