from __future__ import annotations

import re
from typing import Dict, Iterable, List, Sequence

from .indexer import DenseIndex
from .schemas import ClauseChunk, RetrievalTrace

TOKEN_RE = re.compile(r"[\u4e00-\u9fffA-Za-z0-9]{2,}")


def _extract_tokens(text: str) -> List[str]:
    return TOKEN_RE.findall(text or "")


def build_queries(project_context: Dict, topology_summary: Dict) -> List[str]:
    queries: List[str] = []
    project_metadata = project_context.get("project_metadata", {}) or {}
    production_category = project_metadata.get("production_category", "")
    project_type = project_metadata.get("project_unit", "") or project_metadata.get("project_name", "")

    if production_category or project_type:
        queries.append(f"{production_category} {project_type} 安全设计 审查条款".strip())

    for equipment in project_context.get("equipment_list", [])[:4]:
        description = equipment.get("description", "")
        item_no = equipment.get("item_no", "")
        if description:
            queries.append(f"{description} {item_no} 安全设计 仪表 配置")

    for pipeline in project_context.get("pipeline_list", [])[:3]:
        pipe_no = pipeline.get("pipe_no", "")
        medium = pipeline.get("medium", "")
        if pipe_no or medium:
            queries.append(f"{medium} {pipe_no} 管道 布置 安全 条款".strip())

    for critical_node in topology_summary.get("critical_nodes", [])[:3]:
        queries.append(f"{critical_node} 拓扑 保护 联锁 核验")

    deduped: List[str] = []
    seen = set()
    for query in queries:
        normalized = re.sub(r"\s+", " ", query).strip()
        if normalized and normalized not in seen:
            seen.add(normalized)
            deduped.append(normalized)
    return deduped


def retrieve_clauses(index: DenseIndex, queries: Sequence[str], top_k: int = 6) -> List[RetrievalTrace]:
    traces: List[RetrievalTrace] = []
    for query in queries:
        results = index.search(query, top_k=top_k)
        for chunk, score in results:
            traces.append(
                RetrievalTrace(
                    query=query,
                    chunk_id=chunk.chunk_id,
                    clause_id=chunk.clause_id,
                    score=round(score, 4),
                    rerank_score=round(score, 4),
                    matched_object="",
                    source_span=chunk.source_span,
                    title=chunk.title,
                    body_preview=chunk.body[:160],
                )
            )
    return traces


def rerank_clauses(
    query: str,
    candidates: Sequence[RetrievalTrace],
    top_n: int = 4,
    chunk_lookup: Dict[str, ClauseChunk] | None = None,
) -> List[RetrievalTrace]:
    query_tokens = set(_extract_tokens(query))
    reranked: List[RetrievalTrace] = []
    for candidate in candidates:
        chunk = chunk_lookup.get(candidate.chunk_id) if chunk_lookup else None
        body = chunk.body if chunk else candidate.body_preview
        title = chunk.title if chunk else candidate.title
        body_tokens = set(_extract_tokens(f"{title} {body}"))
        overlap = len(query_tokens & body_tokens)
        overlap_score = overlap / max(1, len(query_tokens))
        matched_object = ""
        for token in query_tokens:
            if token in body:
                matched_object = token
                break
        rerank_score = candidate.score * 0.7 + overlap_score * 0.3
        reranked.append(
            RetrievalTrace(
                query=candidate.query,
                chunk_id=candidate.chunk_id,
                clause_id=candidate.clause_id,
                score=candidate.score,
                rerank_score=round(rerank_score, 4),
                matched_object=matched_object,
                source_span=candidate.source_span,
                title=title,
                body_preview=(body or "")[:160],
            )
        )
    reranked.sort(key=lambda item: item.rerank_score, reverse=True)
    return reranked[:top_n]
