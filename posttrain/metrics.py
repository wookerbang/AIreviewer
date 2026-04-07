from __future__ import annotations

from typing import Any, Dict, List, Mapping, Sequence

from .schemas import (
    AuditDecisionOutput,
    AuditItemGenerationOutput,
    ContextParseOutput,
    EvidenceGroundingOutput,
    RewardWeights,
)
from .verifier import bbox_iou, score_audit_item_prediction, score_audit_prediction


def _coerce_dict(obj: Any) -> Dict[str, Any]:
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    if isinstance(obj, Mapping):
        return dict(obj)
    raise TypeError(f"Unsupported type: {type(obj)!r}")


def evaluate_context_predictions(gold_samples: List[Any], prediction_map: Dict[str, Any]) -> Dict[str, float]:
    total_samples = len(gold_samples)
    exact_matches = 0
    true_positive = 0
    total_gold = 0
    total_pred = 0

    for sample in gold_samples:
        sample_dict = _coerce_dict(sample)
        gold_output = ContextParseOutput.model_validate(sample_dict["gold_output"])
        pred_output = ContextParseOutput.model_validate(prediction_map[sample_dict["sample_id"]])
        gold_items = {
            (field.name, field.value, field.anchor.page_id, field.anchor.anchor_text or "")
            for field in gold_output.fields
        }
        pred_items = {
            (field.name, field.value, field.anchor.page_id, field.anchor.anchor_text or "")
            for field in pred_output.fields
        }
        if gold_items == pred_items:
            exact_matches += 1
        total_gold += len(gold_items)
        total_pred += len(pred_items)
        true_positive += len(gold_items & pred_items)

    precision = true_positive / total_pred if total_pred else 0.0
    recall = true_positive / total_gold if total_gold else 0.0
    field_f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
    return {
        "field_em": round(exact_matches / total_samples if total_samples else 0.0, 4),
        "field_f1": round(field_f1, 4),
    }


def evaluate_grounding_predictions(gold_samples: List[Any], prediction_map: Dict[str, Any]) -> Dict[str, float]:
    total_gold_boxes = 0
    page_hits = 0
    iou_hits = 0
    grounding_tp = 0
    grounding_pred = 0

    for sample in gold_samples:
        sample_dict = _coerce_dict(sample)
        gold_output = EvidenceGroundingOutput.model_validate(sample_dict["gold_output"])
        pred_output = EvidenceGroundingOutput.model_validate(prediction_map[sample_dict["sample_id"]])
        grounding_pred += len(pred_output.evidence_boxes)
        total_gold_boxes += len(gold_output.evidence_boxes)
        for gold_box in gold_output.evidence_boxes:
            best_page = 0
            best_iou = 0.0
            for pred_box in pred_output.evidence_boxes:
                if pred_box.page_id == gold_box.page_id:
                    best_page = 1
                best_iou = max(best_iou, bbox_iou(pred_box.bbox, gold_box.bbox))
            page_hits += best_page
            if best_iou >= 0.5:
                iou_hits += 1
                grounding_tp += 1

    grounding_precision = grounding_tp / grounding_pred if grounding_pred else 0.0
    grounding_recall = grounding_tp / total_gold_boxes if total_gold_boxes else 0.0
    grounding_f1 = 0.0 if grounding_precision + grounding_recall == 0 else (
        2 * grounding_precision * grounding_recall / (grounding_precision + grounding_recall)
    )
    return {
        "evidence_page_hit": round(page_hits / total_gold_boxes if total_gold_boxes else 0.0, 4),
        "bbox_iou_50": round(iou_hits / total_gold_boxes if total_gold_boxes else 0.0, 4),
        "grounding_f1": round(grounding_f1, 4),
    }


def evaluate_audit_item_predictions(
    gold_samples: List[Any],
    prediction_map: Dict[str, Any],
    project_context: Any,
    rag_output: Dict[str, Any],
    downstream_hits: Sequence[Mapping[str, Any]] | None = None,
) -> Dict[str, float]:
    total = len(gold_samples)
    clause_accuracy = 0.0
    object_accuracy = 0.0
    dedup_rate = 0.0
    actionability_rate = 0.0
    coverage_rate = 0.0
    downstream_rate = 0.0
    macro_reward = 0.0
    recall_at_k = 0.0

    for sample in gold_samples:
        sample_dict = _coerce_dict(sample)
        gold_output = AuditItemGenerationOutput.model_validate(sample_dict["gold_output"])
        pred_output = AuditItemGenerationOutput.model_validate(prediction_map[sample_dict["sample_id"]])

        result = score_audit_item_prediction(
            sample_id=sample_dict["sample_id"],
            prediction=pred_output,
            gold_output=gold_output,
            project_context=project_context,
            rag_output=rag_output,
            downstream_hits=downstream_hits,
        )
        macro_reward += result.breakdown.total_reward
        clause_accuracy += result.breakdown.clause_grounding
        object_accuracy += result.breakdown.object_grounding
        actionability_rate += result.breakdown.evidence_actionability
        coverage_rate += result.breakdown.coverage_gain
        downstream_rate += result.breakdown.downstream_evidence_hit

        pred_pairs = [(item.audit_object, item.clause_id) for item in pred_output.audit_items]
        dedup_rate += len(set(pred_pairs)) / max(1, len(pred_pairs))

        retrieved = sorted(
            sample_dict["inputs"].get("retrieved_clauses", []),
            key=lambda item: float(item.get("best_rerank_score", 0.0)),
            reverse=True,
        )
        top_clauses = {item.get("clause_id") for item in retrieved[:5]}
        gold_clauses = {item.clause_id for item in gold_output.audit_items}
        if gold_clauses:
            recall_at_k += len(gold_clauses & top_clauses) / len(gold_clauses)

    return {
        "clause_recall_at_k": round(recall_at_k / total if total else 0.0, 4),
        "audit_item_clause_accuracy": round(clause_accuracy / total if total else 0.0, 4),
        "audit_item_object_accuracy": round(object_accuracy / total if total else 0.0, 4),
        "audit_item_dedup_rate": round(dedup_rate / total if total else 0.0, 4),
        "audit_item_actionability_rate": round(actionability_rate / total if total else 0.0, 4),
        "coverage_rate": round(coverage_rate / total if total else 0.0, 4),
        "downstream_evidence_hit_rate": round(downstream_rate / total if total else 0.0, 4),
        "audit_item_macro_reward": round(macro_reward / total if total else 0.0, 4),
    }


def evaluate_audit_predictions(
    gold_samples: List[Any],
    prediction_map: Dict[str, Any],
    project_context: Any,
    reward_weights: RewardWeights | None = None,
) -> Dict[str, float]:
    total = len(gold_samples)
    verdict_correct = 0
    unsupported = 0
    false_confident = 0
    abstain_tp = 0
    abstain_fp = 0
    abstain_fn = 0
    macro_total = 0.0

    for sample in gold_samples:
        sample_dict = _coerce_dict(sample)
        gold_output = AuditDecisionOutput.model_validate(sample_dict["gold_output"])
        result = score_audit_prediction(
            sample_id=sample_dict["sample_id"],
            prediction=prediction_map[sample_dict["sample_id"]],
            gold_output=gold_output,
            project_context=project_context,
            reward_weights=reward_weights,
        )
        if result.prediction.verdict == gold_output.verdict:
            verdict_correct += 1
        unsupported += int(result.flags.unsupported_claim)
        false_confident += int(result.flags.false_confident)
        macro_total += result.breakdown.total_reward

        pred_abstain = result.prediction.verdict == "证据不足"
        gold_abstain = gold_output.verdict == "证据不足"
        if pred_abstain and gold_abstain:
            abstain_tp += 1
        elif pred_abstain and not gold_abstain:
            abstain_fp += 1
        elif (not pred_abstain) and gold_abstain:
            abstain_fn += 1

    abstain_precision = abstain_tp / (abstain_tp + abstain_fp) if (abstain_tp + abstain_fp) else 0.0
    abstain_recall = abstain_tp / (abstain_tp + abstain_fn) if (abstain_tp + abstain_fn) else 0.0
    return {
        "verdict_accuracy": round(verdict_correct / total if total else 0.0, 4),
        "decision_macro_reward": round(macro_total / total if total else 0.0, 4),
        "unsupported_claim_rate": round(unsupported / total if total else 0.0, 4),
        "false_confident_rate": round(false_confident / total if total else 0.0, 4),
        "abstain_precision": round(abstain_precision, 4),
        "abstain_recall": round(abstain_recall, 4),
    }


def evaluate_all_tasks(
    bundle: Dict[str, List[Dict[str, Any]]],
    prediction_sets: Dict[str, Dict[str, Any]],
    project_context: Any,
    rag_output: Dict[str, Any],
    downstream_hits: Sequence[Mapping[str, Any]] | None = None,
    reward_weights: RewardWeights | None = None,
) -> Dict[str, float]:
    context_metrics = evaluate_context_predictions(bundle["sft_parse"], prediction_sets["sft_parse"])
    grounding_metrics = evaluate_grounding_predictions(bundle["sft_ground"], prediction_sets["sft_ground"])
    audit_item_metrics = evaluate_audit_item_predictions(
        bundle["sft_audit_item"],
        prediction_sets["sft_audit_item"],
        project_context=project_context,
        rag_output=rag_output,
        downstream_hits=downstream_hits,
    )
    decision_metrics = evaluate_audit_predictions(
        bundle["sft_decision"],
        prediction_sets["sft_decision"],
        project_context=project_context,
        reward_weights=reward_weights,
    )
    return {**context_metrics, **grounding_metrics, **audit_item_metrics, **decision_metrics}
