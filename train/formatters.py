from __future__ import annotations

import json
from typing import Any, Dict


SYSTEM_PROMPT = (
    "你是一个面向工程 PDF / P&ID 审查的专业模型。"
    "你的任务是依据项目上下文、拓扑摘要和法规条款，生成严格 JSON 格式的审查项。"
    "每个审查项都必须可执行、可验证、可追踪。"
)


def _compact_json(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2)


def build_audit_item_prompt(sample: Dict[str, Any]) -> str:
    inputs = sample["inputs"]
    return (
        f"<system>\n{SYSTEM_PROMPT}\n</system>\n"
        f"<instruction>\n{sample['instruction']}\n</instruction>\n"
        f"<project_context>\n{_compact_json(inputs['project_context'])}\n</project_context>\n"
        f"<topology_summary>\n{_compact_json(inputs['topology_summary'])}\n</topology_summary>\n"
        f"<retrieved_clauses>\n{_compact_json(inputs['retrieved_clauses'])}\n</retrieved_clauses>\n"
        f"<document_hints>\n{_compact_json(inputs['document_hints'])}\n</document_hints>\n"
        "<output_format>\n"
        '{"audit_items":[{"item_id":"","audit_object":"","clause_id":"","audit_question":"",'
        '"required_evidence":"","priority":1,"risk_level":"","retrieval_trace":[],"topology_targets":[],"rationale_short":""}]}\n'
        "</output_format>"
    )


def format_sft_record(sample: Dict[str, Any]) -> Dict[str, str]:
    prompt = build_audit_item_prompt(sample)
    completion = _compact_json(sample["gold_output"])
    return {"prompt": prompt, "completion": completion, "text": f"{prompt}\n<answer>\n{completion}\n</answer>"}


def format_dpo_record(record: Dict[str, Any]) -> Dict[str, str]:
    inputs = record.get("inputs") or {}
    prompt = (
        build_audit_item_prompt({"instruction": record["prompt"], "inputs": inputs})
        if inputs
        else record["prompt"]
    )
    return {
        "prompt": prompt,
        "chosen": _compact_json(record["chosen"]["structured_output"]),
        "rejected": _compact_json(record["rejected"]["structured_output"]),
    }


def format_grpo_record(record: Dict[str, Any]) -> Dict[str, Any]:
    prompt = build_audit_item_prompt(
        {
            "instruction": record["prompt"],
            "inputs": record["inputs"],
        }
    )
    return {
        "sample_id": record.get("sample_id", ""),
        "prompt": prompt,
        "gold_output": _compact_json(record["gold_output"]),
        "project_context": _compact_json(record["project_context"]),
        "rag_output": _compact_json(record["rag_output"]),
        "topology_summary": _compact_json(record["topology_summary"]),
        "downstream_hits": _compact_json(record.get("downstream_hits", [])),
    }
