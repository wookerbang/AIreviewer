from __future__ import annotations

from collections import defaultdict
from typing import Dict, Iterable, List, Optional

from .corpus import load_corpus_from_directory, load_corpus_from_documents
from .indexer import build_index
from .retriever import build_queries, rerank_clauses, retrieve_clauses
from .schemas import ClauseChunk, RAGRunOutput, RetrievalTrace


def _infer_topology_summary(project_context: Dict) -> Dict:
    adjacency = defaultdict(set)
    for component in project_context.get("pid_components", []):
        component_id = str(component.get("id", "")).strip()
        if not component_id:
            continue
        for connection in component.get("connections", []) or []:
            for token in str(connection).replace("与", " ").replace("连接", " ").split():
                if token and any(char.isdigit() for char in token):
                    adjacency[component_id].add(token)
                    adjacency[token].add(component_id)
    critical_nodes = sorted(adjacency.keys(), key=lambda node: len(adjacency[node]), reverse=True)
    return {
        "nodes": sorted(adjacency.keys()),
        "edges": sorted(
            {
                tuple(sorted((left, right)))
                for left, neighbors in adjacency.items()
                for right in neighbors
                if left != right
            }
        ),
        "critical_nodes": critical_nodes[:5],
    }


def _group_clauses(traces: List[RetrievalTrace], chunk_lookup: Dict[str, ClauseChunk]) -> Dict[str, Dict[str, object]]:
    grouped: Dict[str, Dict[str, object]] = {}
    for trace in traces:
        chunk = chunk_lookup[trace.chunk_id]
        existing = grouped.get(trace.clause_id)
        if existing is None or trace.rerank_score > existing["best_rerank_score"]:
            grouped[trace.clause_id] = {
                "clause_id": trace.clause_id,
                "title": chunk.title,
                "body": chunk.body,
                "keywords": chunk.keywords,
                "applicable_objects": chunk.applicable_objects,
                "source_path": chunk.source_path,
                "source_span": chunk.source_span,
                "best_query": trace.query,
                "best_score": trace.score,
                "best_rerank_score": trace.rerank_score,
            }
    return grouped


def _build_coverage_stats(queries: List[str], grouped_clauses: Dict[str, Dict[str, object]], topology_summary: Dict) -> Dict[str, object]:
    covered_objects = set()
    for clause in grouped_clauses.values():
        covered_objects.update(clause.get("applicable_objects", []))
    return {
        "num_queries": len(queries),
        "num_unique_clauses": len(grouped_clauses),
        "covered_objects": sorted(covered_objects),
        "topology_nodes": len(topology_summary.get("nodes", [])),
        "critical_nodes": topology_summary.get("critical_nodes", []),
    }


def run_rag(
    project_context: Dict,
    topology_summary: Optional[Dict] = None,
    documents: Optional[Iterable[Dict[str, str]]] = None,
    corpus_dir: str = "standards",
    top_k: int = 6,
    top_n: int = 4,
    prefer_embeddings: Optional[bool] = None,
) -> Dict[str, object]:
    topology_summary = topology_summary or _infer_topology_summary(project_context)
    if documents is not None:
        chunks = load_corpus_from_documents(documents)
    else:
        chunks = load_corpus_from_directory(corpus_dir)
    use_embeddings = prefer_embeddings if prefer_embeddings is not None else documents is None
    index = build_index(chunks, prefer_embeddings=use_embeddings)
    chunk_lookup = {chunk.chunk_id: chunk for chunk in chunks}

    queries = build_queries(project_context, topology_summary)
    raw_traces = retrieve_clauses(index, queries, top_k=top_k)

    reranked: List[RetrievalTrace] = []
    for query in queries:
        query_candidates = [trace for trace in raw_traces if trace.query == query]
        reranked.extend(rerank_clauses(query, query_candidates, top_n=top_n, chunk_lookup=chunk_lookup))

    grouped = _group_clauses(reranked, chunk_lookup)
    coverage_stats = _build_coverage_stats(queries, grouped, topology_summary)
    coverage_stats["index_backend"] = index.backend
    output = RAGRunOutput(
        queries=queries,
        retrieval_traces=reranked,
        grouped_clauses=grouped,
        coverage_stats=coverage_stats,
    )
    return output.model_dump()
