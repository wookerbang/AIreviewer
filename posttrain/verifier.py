from __future__ import annotations

import json
import re
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from pydantic import ValidationError

from .schemas import (
    AuditDecisionOutput,
    AuditItem,
    AuditItemGenerationOutput,
    AuditItemRewardBreakdown,
    AuditItemRewardWeights,
    AuditItemVerificationResult,
    AuditVerificationResult,
    EvidenceType,
    NormalizedBBox,
    RewardBreakdown,
    RewardWeights,
    VerificationFlags,
)

ID_PATTERN = re.compile(r"[A-Z]{1,4}\d{2,}(?:[A-Z0-9/-]+)?")
CLAUSE_PATTERN = re.compile(r"(?:GB|SH|HG|NB|DL)[A-Z0-9/-]*\s*\d+(?:\.\d+)*")
ALLOWED_EVIDENCE_TYPES: Set[str] = {
    "symbol_presence",
    "tag_text",
    "connection_path",
    "instrument_config",
    "protection_logic",
    "cross_page_ref",
    "parameter_label",
}
RISK_PRIORITY_TARGET = {"critical": 1, "high": 2, "medium": 3, "low": 4}


def _coerce_dict(data: Any) -> Dict[str, Any]:
    if hasattr(data, "model_dump"):
        return data.model_dump()
    if isinstance(data, Mapping):
        return dict(data)
    if isinstance(data, str):
        return json.loads(data)
    raise TypeError(f"Unsupported prediction type: {type(data)!r}")


def bbox_iou(pred_bbox: Optional[NormalizedBBox], gold_bbox: Optional[NormalizedBBox]) -> float:
    if not pred_bbox or not gold_bbox:
        return 0.0
    x_left = max(pred_bbox.x1, gold_bbox.x1)
    y_top = max(pred_bbox.y1, gold_bbox.y1)
    x_right = min(pred_bbox.x2, gold_bbox.x2)
    y_bottom = min(pred_bbox.y2, gold_bbox.y2)
    if x_right <= x_left or y_bottom <= y_top:
        return 0.0
    intersection = (x_right - x_left) * (y_bottom - y_top)
    pred_area = (pred_bbox.x2 - pred_bbox.x1) * (pred_bbox.y2 - pred_bbox.y1)
    gold_area = (gold_bbox.x2 - gold_bbox.x1) * (gold_bbox.y2 - gold_bbox.y1)
    union = pred_area + gold_area - intersection
    return 0.0 if union <= 0 else intersection / union


def _extract_ids(text: str) -> List[str]:
    return ID_PATTERN.findall(text or "")


def build_topology_graph(project_context: Any) -> Tuple[Set[str], Set[Tuple[str, str]]]:
    context = _coerce_dict(project_context)
    pid_components = list(context.get("pid_components", []))
    nodes: Set[str] = set()
    edges: Set[Tuple[str, str]] = set()

    for component in pid_components:
        component_id = str(component.get("id") or "").strip()
        if not component_id:
            continue
        nodes.add(component_id)
        for connection in component.get("connections", []) or []:
            for neighbor in _extract_ids(str(connection)):
                if neighbor == component_id:
                    continue
                nodes.add(neighbor)
                edges.add(tuple(sorted((component_id, neighbor))))
    return nodes, edges


def build_object_registry(project_context: Any) -> Set[str]:
    context = _coerce_dict(project_context)
    registry: Set[str] = set()
    for equipment in context.get("equipment_list", []):
        if equipment.get("item_no"):
            registry.add(str(equipment["item_no"]))
    for pipeline in context.get("pipeline_list", []):
        if pipeline.get("pipe_no"):
            registry.add(str(pipeline["pipe_no"]))
    for component in context.get("pid_components", []):
        if component.get("id"):
            registry.add(str(component["id"]))
    return registry


def parse_clauses_from_standards(standards: str) -> List[str]:
    deduped: List[str] = []
    seen = set()
    for match in CLAUSE_PATTERN.findall(standards or ""):
        clause = re.sub(r"\s+", " ", match).strip()
        if clause not in seen:
            seen.add(clause)
            deduped.append(clause)
    return deduped


def _clause_score(pred_clause_ids: List[str], gold_clause_ids: List[str]) -> float:
    if not gold_clause_ids and not pred_clause_ids:
        return 1.0
    pred_set = set(pred_clause_ids)
    gold_set = set(gold_clause_ids)
    if not pred_set or not gold_set:
        return 0.0
    overlap = len(pred_set & gold_set)
    precision = overlap / len(pred_set)
    recall = overlap / len(gold_set)
    return 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)


def _evidence_score(pred_evidence: List[Any], gold_evidence: List[Any]) -> float:
    if not gold_evidence and not pred_evidence:
        return 1.0
    if not pred_evidence or not gold_evidence:
        return 0.0

    score_total = 0.0
    for gold in gold_evidence:
        best_page = 0.0
        best_bbox = 0.0
        best_anchor = 0.0
        for pred in pred_evidence:
            if pred.page_id == gold.page_id:
                best_page = 1.0
            best_bbox = max(best_bbox, 1.0 if bbox_iou(pred.bbox, gold.bbox) >= 0.5 else 0.0)
            if pred.anchor_text and gold.anchor_text and pred.anchor_text in gold.anchor_text:
                best_anchor = 1.0
        components = [best_page]
        if gold.bbox:
            components.append(best_bbox)
        if gold.anchor_text:
            components.append(best_anchor)
        score_total += sum(components) / len(components)
    return min(1.0, score_total / len(gold_evidence))


def _topology_score(path: List[str], nodes: Set[str], edges: Set[Tuple[str, str]]) -> float:
    if not path:
        return 1.0
    valid_nodes = sum(1 for node in path if node in nodes)
    node_score = valid_nodes / len(path)
    if len(path) == 1:
        return node_score
    valid_edges = 0
    for left, right in zip(path, path[1:]):
        if tuple(sorted((left, right))) in edges:
            valid_edges += 1
    edge_score = valid_edges / max(1, len(path) - 1)
    return (node_score * 0.5) + (edge_score * 0.5)


def _has_supported_evidence(output: AuditDecisionOutput) -> bool:
    return any(item.page_id and (item.bbox is not None or item.anchor_text) for item in output.evidence)


def _abstain_score(pred: AuditDecisionOutput, gold: AuditDecisionOutput) -> float:
    if gold.verdict == "证据不足":
        return 1.0 if pred.verdict == "证据不足" else 0.0
    if pred.verdict == "证据不足":
        return 0.5 if not _has_supported_evidence(pred) else 0.0
    return 1.0


def _collect_decision_violations(
    pred: AuditDecisionOutput,
    gold: AuditDecisionOutput,
    nodes: Set[str],
    edges: Set[Tuple[str, str]],
) -> List[str]:
    violations: List[str] = []
    gold_clause_ids = set(gold.clause_ids)
    if any(clause not in gold_clause_ids for clause in pred.clause_ids):
        violations.append("hallucinated_clause")
    if any(item.bbox is None and not item.anchor_text for item in pred.evidence):
        violations.append("bbox_invalid")
    for node in pred.topology_path:
        if node not in nodes:
            violations.append("nonexistent_topology_node")
            break
    for left, right in zip(pred.topology_path, pred.topology_path[1:]):
        if tuple(sorted((left, right))) not in edges:
            violations.append("invalid_topology_edge")
            break
    if pred.verdict != "证据不足" and not _has_supported_evidence(pred):
        violations.append("unsupported_strong_claim")
    return violations


def score_audit_prediction(
    sample_id: str,
    prediction: Any,
    gold_output: Any,
    project_context: Any,
    reward_weights: Optional[RewardWeights] = None,
) -> AuditVerificationResult:
    weights = reward_weights or RewardWeights()
    flags = VerificationFlags()
    violations: List[str] = []
    gold = gold_output if isinstance(gold_output, AuditDecisionOutput) else AuditDecisionOutput.model_validate(_coerce_dict(gold_output))
    nodes, edges = build_topology_graph(project_context)

    try:
        pred = AuditDecisionOutput.model_validate(_coerce_dict(prediction))
        format_score = 1.0
        flags.has_valid_schema = True
    except (ValidationError, json.JSONDecodeError, TypeError, ValueError):
        pred = AuditDecisionOutput(
            verdict="证据不足",
            clause_ids=[],
            evidence=[],
            topology_path=[],
            reasoning_short="",
        )
        format_score = 0.0
        violations.append("schema_invalid")

    clause_score = _clause_score(pred.clause_ids, gold.clause_ids)
    evidence_score = _evidence_score(pred.evidence, gold.evidence)
    topology_score = _topology_score(pred.topology_path, nodes, edges)
    verdict_score = 1.0 if pred.verdict == gold.verdict else 0.0
    abstain_score = _abstain_score(pred, gold)

    violations.extend(_collect_decision_violations(pred, gold, nodes, edges))
    violations = list(dict.fromkeys(violations))

    flags.unsupported_claim = "unsupported_strong_claim" in violations
    flags.false_confident = pred.verdict in {"符合", "不符合"} and gold.verdict == "证据不足"

    total_reward = (
        weights.format * format_score
        + weights.clause_grounding * clause_score
        + weights.evidence_grounding * evidence_score
        + weights.topology_consistency * topology_score
        + weights.verdict * verdict_score
        + weights.abstain_calibration * abstain_score
    )

    breakdown = RewardBreakdown(
        format=round(format_score, 4),
        clause_grounding=round(clause_score, 4),
        evidence_grounding=round(evidence_score, 4),
        topology_consistency=round(topology_score, 4),
        verdict=round(verdict_score, 4),
        abstain_calibration=round(abstain_score, 4),
        total_reward=round(total_reward, 4),
    )
    return AuditVerificationResult(
        sample_id=sample_id,
        prediction=pred,
        gold_output=gold,
        breakdown=breakdown,
        flags=flags,
        violations=violations,
    )


def _build_rag_clause_set(rag_output: Any) -> Set[str]:
    rag = _coerce_dict(rag_output)
    traces = rag.get("retrieval_traces", [])
    clause_ids = {item.get("clause_id", "") for item in traces if item.get("clause_id")}
    clause_ids.update(rag.get("grouped_clauses", {}).keys())
    return clause_ids


def _build_downstream_hit_pairs(
    downstream_hits: Optional[Sequence[Mapping[str, Any]]],
    gold: AuditItemGenerationOutput,
) -> Set[Tuple[str, str]]:
    if not downstream_hits:
        return {(item.audit_object, item.clause_id) for item in gold.audit_items if item.retrieval_trace}
    pairs: Set[Tuple[str, str]] = set()
    for hit in downstream_hits:
        target_id = str(hit.get("target_id") or hit.get("component_id") or "")
        clause_id = str(hit.get("standard_ref") or hit.get("clause_id") or "")
        if target_id and clause_id:
            pairs.add((target_id, clause_id))
    return pairs


def _score_required_evidence(item: AuditItem) -> float:
    if item.required_evidence not in ALLOWED_EVIDENCE_TYPES:
        return 0.0
    if len(item.audit_question.strip()) < 8:
        return 0.0
    if not any(keyword in item.audit_question for keyword in ["检查", "核查", "定位", "确认", "追踪"]):
        return 0.0
    return 1.0


def _priority_score(item: AuditItem) -> float:
    target = RISK_PRIORITY_TARGET[item.risk_level]
    return max(0.0, 1.0 - abs(item.priority - target) / 4.0)


def score_audit_item_list(
    prediction: AuditItemGenerationOutput,
    gold_output: AuditItemGenerationOutput,
    project_context: Any,
    rag_output: Any,
    reward_weights: Optional[AuditItemRewardWeights] = None,
    downstream_hits: Optional[Sequence[Mapping[str, Any]]] = None,
) -> Tuple[AuditItemRewardBreakdown, List[str]]:
    weights = reward_weights or AuditItemRewardWeights()
    rag_clause_ids = _build_rag_clause_set(rag_output)
    valid_objects = build_object_registry(project_context)
    gold_pairs = {(item.audit_object, item.clause_id) for item in gold_output.audit_items}
    downstream_pairs = _build_downstream_hit_pairs(downstream_hits, gold_output)

    violations: List[str] = []
    pred_items = prediction.audit_items

    if not pred_items:
        breakdown = AuditItemRewardBreakdown(
            format_validity=1.0,
            clause_grounding=0.0,
            object_grounding=0.0,
            evidence_actionability=0.0,
            coverage_gain=0.0,
            risk_priority=0.0,
            downstream_evidence_hit=0.0,
            total_reward=0.0,
        )
        violations.append("empty_output")
        violations.append("downstream_no_evidence")
        return breakdown, violations

    clause_hits = 0.0
    object_hits = 0.0
    actionability_hits = 0.0
    priority_hits = 0.0
    downstream_hits_score = 0.0

    pred_pairs: List[Tuple[str, str]] = []
    seen_pairs: Set[Tuple[str, str]] = set()
    for item in pred_items:
        pair = (item.audit_object, item.clause_id)
        pred_pairs.append(pair)

        if item.clause_id in rag_clause_ids and item.retrieval_trace:
            clause_hits += 1.0
        else:
            violations.append("hallucinated_clause")

        if item.audit_object in valid_objects:
            object_hits += 1.0
        else:
            violations.append("nonexistent_object")

        evidence_score = _score_required_evidence(item)
        actionability_hits += evidence_score
        if evidence_score == 0.0:
            violations.append("non_actionable_question")

        priority_score = _priority_score(item)
        priority_hits += priority_score
        if priority_score < 0.5:
            violations.append("unsupported_priority")

        if pair in downstream_pairs:
            downstream_hits_score += 1.0
        else:
            violations.append("downstream_no_evidence")

        if pair in seen_pairs:
            violations.append("duplicate_item")
        seen_pairs.add(pair)

    clause_grounding = clause_hits / len(pred_items)
    object_grounding = object_hits / len(pred_items)
    evidence_actionability = actionability_hits / len(pred_items)
    risk_priority = priority_hits / len(pred_items)
    downstream_evidence_hit = downstream_hits_score / len(pred_items)
    coverage_gain = len(set(pred_pairs) & gold_pairs) / max(1, len(gold_pairs))

    total_reward = (
        weights.format_validity * 1.0
        + weights.clause_grounding * clause_grounding
        + weights.object_grounding * object_grounding
        + weights.evidence_actionability * evidence_actionability
        + weights.coverage_gain * coverage_gain
        + weights.risk_priority * risk_priority
        + weights.downstream_evidence_hit * downstream_evidence_hit
    )
    breakdown = AuditItemRewardBreakdown(
        format_validity=1.0,
        clause_grounding=round(clause_grounding, 4),
        object_grounding=round(object_grounding, 4),
        evidence_actionability=round(evidence_actionability, 4),
        coverage_gain=round(coverage_gain, 4),
        risk_priority=round(risk_priority, 4),
        downstream_evidence_hit=round(downstream_evidence_hit, 4),
        total_reward=round(total_reward, 4),
    )
    return breakdown, list(dict.fromkeys(violations))


def score_audit_item_prediction(
    sample_id: str,
    prediction: Any,
    gold_output: Any,
    project_context: Any,
    rag_output: Any,
    reward_weights: Optional[AuditItemRewardWeights] = None,
    downstream_hits: Optional[Sequence[Mapping[str, Any]]] = None,
) -> AuditItemVerificationResult:
    violations: List[str] = []
    gold = gold_output if isinstance(gold_output, AuditItemGenerationOutput) else AuditItemGenerationOutput.model_validate(_coerce_dict(gold_output))
    try:
        pred = AuditItemGenerationOutput.model_validate(_coerce_dict(prediction))
        format_validity = 1.0
    except (ValidationError, json.JSONDecodeError, TypeError, ValueError):
        pred = AuditItemGenerationOutput(audit_items=[])
        format_validity = 0.0
        violations.append("schema_invalid")

    breakdown, score_violations = score_audit_item_list(
        prediction=pred,
        gold_output=gold,
        project_context=project_context,
        rag_output=rag_output,
        reward_weights=reward_weights,
        downstream_hits=downstream_hits,
    )
    if format_validity == 0.0:
        breakdown = AuditItemRewardBreakdown(
            format_validity=0.0,
            clause_grounding=breakdown.clause_grounding,
            object_grounding=breakdown.object_grounding,
            evidence_actionability=breakdown.evidence_actionability,
            coverage_gain=breakdown.coverage_gain,
            risk_priority=breakdown.risk_priority,
            downstream_evidence_hit=breakdown.downstream_evidence_hit,
            total_reward=round(
                (reward_weights or AuditItemRewardWeights()).clause_grounding * breakdown.clause_grounding
                + (reward_weights or AuditItemRewardWeights()).object_grounding * breakdown.object_grounding
                + (reward_weights or AuditItemRewardWeights()).evidence_actionability * breakdown.evidence_actionability
                + (reward_weights or AuditItemRewardWeights()).coverage_gain * breakdown.coverage_gain
                + (reward_weights or AuditItemRewardWeights()).risk_priority * breakdown.risk_priority
                + (reward_weights or AuditItemRewardWeights()).downstream_evidence_hit * breakdown.downstream_evidence_hit,
                4,
            ),
        )
    violations.extend(score_violations)
    return AuditItemVerificationResult(
        sample_id=sample_id,
        prediction=pred,
        gold_output=gold,
        breakdown=breakdown,
        violations=list(dict.fromkeys(violations)),
    )
