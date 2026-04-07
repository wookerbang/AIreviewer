from __future__ import annotations

import json
import re
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from rag.service import run_rag
from rag.schemas import RetrievalTrace

from .schemas import (
    AuditDecisionOutput,
    AuditDecisionSample,
    AuditEvidence,
    AuditItem,
    AuditItemGenerationOutput,
    AuditItemGenerationSample,
    ContextField,
    ContextParseOutput,
    ContextParseSample,
    EvidenceBox,
    EvidenceGroundingOutput,
    EvidenceGroundingSample,
    GroundedObject,
    MissingEvidence,
    NormalizedBBox,
    PreferenceCandidate,
    PreferenceRecord,
    SourceAnchor,
    TrainingBundle,
)
from .verifier import build_topology_graph, parse_clauses_from_standards, score_audit_item_prediction

CLAUSE_PATTERN = re.compile(r"(?:GB|SH|HG|NB|DL)[A-Z0-9/-]*\s*\d+(?:\.\d+)*")
ID_PATTERN = re.compile(r"[A-Z]{1,4}\d{2,}(?:[A-Z0-9/-]+)?")


def _as_dict(obj: Any) -> Dict[str, Any]:
    if obj is None:
        return {}
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    if isinstance(obj, Mapping):
        return dict(obj)
    raise TypeError(f"Unsupported object type: {type(obj)!r}")


def _find_page_id(document_map: List[Dict[str, Any]], keywords: Iterable[str], default: int = 1) -> int:
    lowered_keywords = [keyword.lower() for keyword in keywords]
    for item in document_map:
        title = str(item.get("detected_title", "")).lower()
        if any(keyword in title for keyword in lowered_keywords):
            return int(item.get("page_number", default))
    return default


def _safe_bbox(values: Optional[List[float]]) -> Optional[NormalizedBBox]:
    if not values or len(values) != 4:
        return None
    try:
        return NormalizedBBox(x1=values[0], y1=values[1], x2=values[2], y2=values[3])
    except Exception:
        return None


def extract_clause_ids(text: str) -> List[str]:
    deduped: List[str] = []
    seen = set()
    for match in CLAUSE_PATTERN.findall(text or ""):
        clause = re.sub(r"\s+", " ", match).strip()
        if clause not in seen:
            seen.add(clause)
            deduped.append(clause)
    return deduped


def build_topology_summary(project_context: Any) -> Dict[str, Any]:
    context = _as_dict(project_context)
    nodes, edges = build_topology_graph(context)
    adjacency: Dict[str, List[str]] = {}
    for left, right in edges:
        adjacency.setdefault(left, []).append(right)
        adjacency.setdefault(right, []).append(left)
    critical_nodes = sorted(adjacency.keys(), key=lambda node: len(adjacency[node]), reverse=True)
    component_types = {
        str(component.get("id")): str(component.get("type", ""))
        for component in context.get("pid_components", [])
        if component.get("id")
    }
    return {
        "nodes": sorted(nodes),
        "edges": [list(edge) for edge in sorted(edges)],
        "adjacency": {key: sorted(value) for key, value in adjacency.items()},
        "critical_nodes": critical_nodes[:5],
        "component_types": component_types,
    }


def build_context_parse_samples(project_context: Any) -> List[ContextParseSample]:
    context = _as_dict(project_context)
    document_map = list(context.get("document_map", []))
    metadata = context.get("project_metadata", {}) or {}
    equipment_list = list(context.get("equipment_list", []))
    pipeline_list = list(context.get("pipeline_list", []))

    metadata_page = _find_page_id(document_map, ["工程说明", "设计说明", "总说明"])
    equipment_page = _find_page_id(document_map, ["设备表", "设备一览表"], default=metadata_page)
    pipeline_page = _find_page_id(document_map, ["管道", "line list", "管线"], default=metadata_page)

    samples: List[ContextParseSample] = []
    metadata_fields = [
        ContextField(
            name=name,
            value=str(value),
            anchor=SourceAnchor(page_id=metadata_page, anchor_text=str(value), source_type="ocr"),
        )
        for name, value in metadata.items()
        if value not in (None, "", [])
    ]
    samples.append(
        ContextParseSample(
            sample_id="context-project-metadata",
            instruction="Extract normalized project metadata and bind every field to a page anchor.",
            inputs={"page_ids": [metadata_page], "page_titles": ["project_metadata"], "task_focus": "project metadata extraction"},
            gold_output=ContextParseOutput(fields=metadata_fields),
            metadata={"section": "project_metadata"},
        )
    )

    equipment_fields: List[ContextField] = []
    for index, equipment in enumerate(equipment_list):
        item_no = str(equipment.get("item_no") or f"EQUIP-{index+1}")
        for field_name, field_value in equipment.items():
            if field_value in (None, "", []):
                continue
            equipment_fields.append(
                ContextField(
                    name=f"equipment.{item_no}.{field_name}",
                    value=str(field_value),
                    anchor=SourceAnchor(page_id=equipment_page, anchor_text=item_no, source_type="ocr"),
                )
            )
    samples.append(
        ContextParseSample(
            sample_id="context-equipment-list",
            instruction="Extract the equipment list into normalized structured fields.",
            inputs={"page_ids": [equipment_page], "page_titles": ["equipment_list"], "task_focus": "equipment list extraction"},
            gold_output=ContextParseOutput(fields=equipment_fields),
            metadata={"section": "equipment_list"},
        )
    )

    pipeline_fields: List[ContextField] = []
    for index, pipeline in enumerate(pipeline_list):
        pipe_no = str(pipeline.get("pipe_no") or f"PIPE-{index+1}")
        for field_name, field_value in pipeline.items():
            if field_value in (None, "", []):
                continue
            pipeline_fields.append(
                ContextField(
                    name=f"pipeline.{pipe_no}.{field_name}",
                    value=str(field_value),
                    anchor=SourceAnchor(page_id=pipeline_page, anchor_text=pipe_no, source_type="ocr"),
                )
            )
    samples.append(
        ContextParseSample(
            sample_id="context-pipeline-list",
            instruction="Extract the pipeline list into normalized structured fields.",
            inputs={"page_ids": [pipeline_page], "page_titles": ["pipeline_list"], "task_focus": "pipeline list extraction"},
            gold_output=ContextParseOutput(fields=pipeline_fields),
            metadata={"section": "pipeline_list"},
        )
    )
    return samples


def build_evidence_grounding_samples(
    checklist: Any,
    verified_evidence_list: Any,
    pid_page_id: int,
) -> List[EvidenceGroundingSample]:
    checklist_items = [_as_dict(item) for item in checklist]
    evidence_items = [_as_dict(item) for item in verified_evidence_list]
    evidence_by_item = {item.get("check_item"): item for item in evidence_items}

    samples: List[EvidenceGroundingSample] = []
    for index, item in enumerate(checklist_items, start=1):
        evidence = evidence_by_item.get(item.get("check_item"), {})
        target_id = str(item.get("target_id") or f"TARGET-{index}")
        boxes = []
        for box in evidence.get("evidence_boxes", []) or []:
            bbox = _safe_bbox(box.get("bbox"))
            if not bbox:
                continue
            boxes.append(
                EvidenceBox(
                    page_id=int(box.get("page_id", pid_page_id)),
                    bbox=bbox,
                    label=str(box.get("label") or item.get("check_item")),
                    target_id=str(box.get("target_id") or target_id),
                )
            )
        missing = []
        if not boxes:
            missing.append(
                MissingEvidence(
                    label=str(item.get("check_item")),
                    reason=str(evidence.get("verified_evidence") or "No localized evidence was generated."),
                )
            )
        samples.append(
            EvidenceGroundingSample(
                sample_id=f"grounding-{index:03d}",
                instruction="Locate the visual evidence for the clause-oriented audit question and return normalized boxes.",
                inputs={"question": item.get("evidence_to_find", ""), "target_id": target_id, "pid_page_id": pid_page_id},
                gold_output=EvidenceGroundingOutput(
                    objects=[
                        GroundedObject(
                            object_id=target_id,
                            label=str(item.get("check_item") or target_id),
                            anchor=SourceAnchor(page_id=pid_page_id, anchor_text=target_id, source_type="visual"),
                        )
                    ],
                    evidence_boxes=boxes,
                    missing_evidence=missing,
                ),
                metadata={"standard_ref": item.get("standard_ref", "")},
            )
        )
    return samples


def _build_topology_path(target_id: str, topology_summary: Dict[str, Any]) -> List[str]:
    adjacency = topology_summary.get("adjacency", {})
    if target_id not in adjacency:
        return [target_id] if target_id else []
    neighbors = adjacency.get(target_id, [])[:1]
    return [target_id, *neighbors]


def build_audit_decision_samples(
    project_context: Any,
    standards: str,
    verified_evidence_list: Any,
    final_results: Any,
    pid_page_id: int,
    topology_summary: Optional[Dict[str, Any]] = None,
) -> List[AuditDecisionSample]:
    topology = topology_summary or build_topology_summary(project_context)
    evidence_items = [_as_dict(item) for item in verified_evidence_list]
    evidence_by_item = {item.get("check_item"): item for item in evidence_items}

    samples: List[AuditDecisionSample] = []
    for index, result in enumerate(final_results, start=1):
        item = _as_dict(result)
        evidence_item = evidence_by_item.get(item.get("check_item"), {})
        evidence_refs: List[AuditEvidence] = []
        for box in evidence_item.get("evidence_boxes", []) or []:
            bbox = _safe_bbox(box.get("bbox"))
            if not bbox:
                continue
            evidence_refs.append(
                AuditEvidence(
                    page_id=int(box.get("page_id", pid_page_id)),
                    bbox=bbox,
                    label=str(box.get("label") or item.get("check_item")),
                    clause_id=str(item.get("standard_ref") or ""),
                )
            )
        if not evidence_refs:
            anchor_text = str(item.get("evidence") or evidence_item.get("verified_evidence") or item.get("component_id"))
            evidence_refs.append(
                AuditEvidence(
                    page_id=pid_page_id,
                    anchor_text=anchor_text,
                    label=str(item.get("check_item") or item.get("component_id") or f"audit-{index}"),
                    clause_id=str(item.get("standard_ref") or ""),
                )
            )

        target_id = str(item.get("component_id") or item.get("target_id") or f"TARGET-{index}")
        reasoning = str(item.get("reasoning") or "").strip()
        reasoning_short = reasoning.split("。")[0].strip() if reasoning else str(item.get("evidence") or "")
        samples.append(
            AuditDecisionSample(
                sample_id=f"decision-{index:03d}",
                instruction="Return a grounded compliance verdict. Every conclusion must bind to evidence and clause ids.",
                inputs={
                    "audit_target": target_id,
                    "retrieved_clauses": extract_clause_ids(standards) or extract_clause_ids(str(item.get("standard_ref", ""))),
                    "pid_page_id": pid_page_id,
                },
                gold_output=AuditDecisionOutput(
                    verdict=str(item.get("status") or "证据不足"),
                    clause_ids=extract_clause_ids(str(item.get("standard_ref", ""))),
                    evidence=evidence_refs,
                    topology_path=_build_topology_path(target_id, topology),
                    reasoning_short=reasoning_short,
                ),
                metadata={"check_item": item.get("check_item", ""), "standard_ref": item.get("standard_ref", ""), "target_id": target_id},
            )
        )
    return samples


def _select_retrieval_traces(clause_id: str, audit_object: str, rag_output: Dict[str, Any]) -> List[RetrievalTrace]:
    traces: List[RetrievalTrace] = []
    for trace in rag_output.get("retrieval_traces", []):
        trace_obj = RetrievalTrace.model_validate(trace)
        if trace_obj.clause_id == clause_id:
            if not audit_object or audit_object in trace_obj.query or trace_obj.matched_object in {"", audit_object}:
                traces.append(trace_obj)
    return traces[:3]


def _infer_required_evidence(text: str) -> str:
    if any(keyword in text for keyword in ["ESV", "切断阀", "阀门"]):
        return "symbol_presence"
    if any(keyword in text for keyword in ["压力表", "PI", "PIC", "仪表"]):
        return "instrument_config"
    if any(keyword in text for keyword in ["高液位", "报警", "LAH", "LSH"]):
        return "tag_text"
    if any(keyword in text for keyword in ["连接", "拓扑", "管道", "路径"]):
        return "connection_path"
    return "parameter_label"


def _infer_risk_level(clause_id: str, rag_output: Dict[str, Any], text: str) -> str:
    clause_body = ""
    if clause_id in rag_output.get("grouped_clauses", {}):
        clause_body = str(rag_output["grouped_clauses"][clause_id].get("body", ""))
    combined = f"{clause_body} {text}"
    if any(keyword in combined for keyword in ["必须", "紧急切断", "保护", "联锁"]):
        return "critical"
    if any(keyword in combined for keyword in ["报警", "高液位", "安全"]):
        return "high"
    if any(keyword in combined for keyword in ["监测", "仪表", "管道"]):
        return "medium"
    return "low"


def _priority_from_risk(risk_level: str) -> int:
    return {"critical": 1, "high": 2, "medium": 3, "low": 4}.get(risk_level, 4)


def _topology_targets_for_object(audit_object: str, topology_summary: Dict[str, Any]) -> List[str]:
    path = _build_topology_path(audit_object, topology_summary)
    return path if path else [audit_object]


def build_audit_item_generation_samples(
    project_context: Any,
    rag_output: Dict[str, Any],
    topology_summary: Dict[str, Any],
    final_results: Optional[Any] = None,
) -> List[AuditItemGenerationSample]:
    context = _as_dict(project_context)
    final_results = list(final_results or [])
    audit_items: List[AuditItem] = []
    seen_pairs = set()

    if final_results:
        for index, result in enumerate(final_results, start=1):
            item = _as_dict(result)
            clause_ids = extract_clause_ids(str(item.get("standard_ref", "")))
            clause_id = clause_ids[0] if clause_ids else next(iter(rag_output.get("grouped_clauses", {}).keys()), "")
            audit_object = str(item.get("component_id") or item.get("target_id") or f"TARGET-{index}")
            pair = (audit_object, clause_id)
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)
            question = f"请核查 {audit_object} 是否满足“{item.get('check_item', clause_id)}”，并定位对应证据。"
            rationale = str(item.get("reasoning") or item.get("evidence") or item.get("check_item", ""))
            risk_level = _infer_risk_level(clause_id, rag_output, rationale)
            audit_items.append(
                AuditItem(
                    item_id=f"AI-{index:03d}",
                    audit_object=audit_object,
                    clause_id=clause_id,
                    audit_question=question,
                    required_evidence=_infer_required_evidence(question),
                    priority=_priority_from_risk(risk_level),
                    risk_level=risk_level,
                    retrieval_trace=_select_retrieval_traces(clause_id, audit_object, rag_output),
                    topology_targets=_topology_targets_for_object(audit_object, topology_summary),
                    rationale_short=rationale.split("。")[0].strip(),
                )
            )
    else:
        for index, (clause_id, clause_info) in enumerate(list(rag_output.get("grouped_clauses", {}).items())[:3], start=1):
            audit_object = next(
                (
                    equipment.get("item_no")
                    for equipment in context.get("equipment_list", [])
                    if any(keyword in str(clause_info.get("body", "")) for keyword in [str(equipment.get("description", "")), str(equipment.get("item_no", ""))])
                ),
                context.get("equipment_list", [{}])[0].get("item_no", f"TARGET-{index}"),
            )
            question = f"请核查 {audit_object} 是否满足 {clause_id} 的要求，并定位图纸中的直接证据。"
            risk_level = _infer_risk_level(clause_id, rag_output, question)
            audit_items.append(
                AuditItem(
                    item_id=f"AI-{index:03d}",
                    audit_object=str(audit_object),
                    clause_id=clause_id,
                    audit_question=question,
                    required_evidence=_infer_required_evidence(question),
                    priority=_priority_from_risk(risk_level),
                    risk_level=risk_level,
                    retrieval_trace=_select_retrieval_traces(clause_id, str(audit_object), rag_output),
                    topology_targets=_topology_targets_for_object(str(audit_object), topology_summary),
                    rationale_short=str(clause_info.get("body", ""))[:80],
                )
            )

    sample = AuditItemGenerationSample(
        sample_id="audit-item-generation-001",
        instruction="Generate a deduplicated, grounded audit checklist from project context, topology summary, and retrieved clauses.",
        inputs={
            "project_context": context,
            "topology_summary": topology_summary,
            "retrieved_clauses": list(rag_output.get("grouped_clauses", {}).values()),
            "document_hints": [item.get("detected_title", "") for item in context.get("document_map", [])],
        },
        gold_output=AuditItemGenerationOutput(audit_items=audit_items),
        metadata={"num_items": len(audit_items)},
    )
    return [sample]


def _build_rejected_audit_item_output(sample: AuditItemGenerationSample) -> AuditItemGenerationOutput:
    rejected = deepcopy(sample.gold_output)
    if not rejected.audit_items:
        return rejected
    first = rejected.audit_items[0]
    first.clause_id = "GB99999-2099 9.9.9"
    first.audit_object = "FAKE-OBJECT-001"
    first.audit_question = "请综合判断是否合理。"
    first.required_evidence = "parameter_label"
    first.retrieval_trace = []
    rejected.audit_items.append(deepcopy(first))
    return rejected


def build_audit_item_preference_records(
    audit_item_samples: List[AuditItemGenerationSample],
    project_context: Any,
    rag_output: Dict[str, Any],
    downstream_hits: Optional[Sequence[Mapping[str, Any]]] = None,
) -> List[PreferenceRecord]:
    records: List[PreferenceRecord] = []
    for sample in audit_item_samples:
        chosen_result = score_audit_item_prediction(
            sample_id=sample.sample_id,
            prediction=sample.gold_output.model_dump(),
            gold_output=sample.gold_output,
            project_context=project_context,
            rag_output=rag_output,
            downstream_hits=downstream_hits,
        )
        rejected_output = _build_rejected_audit_item_output(sample)
        rejected_result = score_audit_item_prediction(
            sample_id=sample.sample_id,
            prediction=rejected_output.model_dump(),
            gold_output=sample.gold_output,
            project_context=project_context,
            rag_output=rag_output,
            downstream_hits=downstream_hits,
        )
        records.append(
            PreferenceRecord(
                sample_id=f"preference-{sample.sample_id}",
                prompt=sample.instruction,
                inputs=sample.inputs,
                chosen=PreferenceCandidate(
                    text=json.dumps(sample.gold_output.model_dump(), ensure_ascii=False, indent=2),
                    structured_output=sample.gold_output.model_dump(),
                    reward=chosen_result.breakdown.model_dump(),
                    violations=chosen_result.violations,
                ),
                rejected=PreferenceCandidate(
                    text=json.dumps(rejected_output.model_dump(), ensure_ascii=False, indent=2),
                    structured_output=rejected_output.model_dump(),
                    reward=rejected_result.breakdown.model_dump(),
                    violations=rejected_result.violations,
                ),
                metadata=sample.metadata,
            )
        )
    return records


def build_audit_item_rl_records(
    audit_item_samples: List[AuditItemGenerationSample],
    project_context: Any,
    rag_output: Dict[str, Any],
    topology_summary: Dict[str, Any],
    downstream_hits: Optional[Sequence[Mapping[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for sample in audit_item_samples:
        records.append(
            {
                "sample_id": f"grpo-{sample.sample_id}",
                "prompt": sample.instruction,
                "inputs": sample.inputs,
                "gold_output": sample.gold_output.model_dump(),
                "project_context": _as_dict(project_context),
                "rag_output": rag_output,
                "topology_summary": topology_summary,
                "downstream_hits": [dict(item) for item in (downstream_hits or [])],
            }
        )
    return records


def build_training_bundle(
    project_title: str,
    project_context: Any,
    standards: str,
    checklist: Any,
    verified_evidence_list: Any,
    final_results: Any,
    pid_page_id: int,
    rag_output: Optional[Dict[str, Any]] = None,
) -> TrainingBundle:
    context = _as_dict(project_context)
    topology_summary = build_topology_summary(context)
    rag_artifacts = rag_output or run_rag(
        project_context=context,
        topology_summary=topology_summary,
        documents=[{"source_path": "inline://standards", "text": standards}] if standards.strip() else None,
    )
    context_samples = build_context_parse_samples(context)
    grounding_samples = build_evidence_grounding_samples(checklist, verified_evidence_list, pid_page_id)
    decision_samples = build_audit_decision_samples(
        project_context=context,
        standards=standards,
        verified_evidence_list=verified_evidence_list,
        final_results=final_results,
        pid_page_id=pid_page_id,
        topology_summary=topology_summary,
    )
    audit_item_samples = build_audit_item_generation_samples(
        project_context=context,
        rag_output=rag_artifacts,
        topology_summary=topology_summary,
        final_results=final_results,
    )
    audit_item_preferences = build_audit_item_preference_records(
        audit_item_samples,
        project_context=context,
        rag_output=rag_artifacts,
        downstream_hits=verified_evidence_list,
    )
    audit_item_rl = build_audit_item_rl_records(
        audit_item_samples,
        project_context=context,
        rag_output=rag_artifacts,
        topology_summary=topology_summary,
        downstream_hits=verified_evidence_list,
    )

    return TrainingBundle(
        project_title=project_title,
        summary="Unified project bundle for RAG, SFT, DPO, and GRPO centered on audit item generation.",
        task_datasets={
            "sft_parse": [sample.model_dump() for sample in context_samples],
            "sft_ground": [sample.model_dump() for sample in grounding_samples],
            "sft_decision": [sample.model_dump() for sample in decision_samples],
            "sft_audit_item": [sample.model_dump() for sample in audit_item_samples],
            "dpo_audit_item": [record.model_dump() for record in audit_item_preferences],
            "grpo_audit_item": audit_item_rl,
        },
        source_artifacts={
            "project_context": context,
            "standards": standards,
            "checklist": [_as_dict(item) for item in checklist],
            "verified_evidence": [_as_dict(item) for item in verified_evidence_list],
            "final_results": [_as_dict(item) for item in final_results],
            "pid_page_id": pid_page_id,
            "topology_summary": topology_summary,
            "rag_artifacts": rag_artifacts,
            "audit_items": audit_item_samples[0].gold_output.model_dump()["audit_items"] if audit_item_samples else [],
        },
        notes=[
            "RAG provides grounded clause retrieval and traceability for audit item generation.",
            "SFT/DPO/GRPO are centered on audit item quality rather than raw final verdict generation.",
            "Decision-level verification is retained as a downstream execution and utility evaluator.",
        ],
    )


def bundle_to_jsonl(task_records: List[Dict[str, Any]]) -> str:
    return "\n".join(json.dumps(record, ensure_ascii=False) for record in task_records)


def write_bundle(bundle: TrainingBundle, output_dir: str | Path) -> None:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    (output_path / "bundle.json").write_text(bundle.model_dump_json(indent=2), encoding="utf-8")
    for task_name, records in bundle.task_datasets.items():
        (output_path / f"{task_name}.jsonl").write_text(bundle_to_jsonl(records), encoding="utf-8")
