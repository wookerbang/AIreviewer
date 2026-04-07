from __future__ import annotations

from copy import deepcopy
from typing import Any, Dict

from .builder import build_training_bundle
from .metrics import evaluate_all_tasks


def load_demo_artifacts() -> Dict[str, Any]:
    project_context = {
        "document_map": [
            {"page_number": 1, "detected_title": "封面"},
            {"page_number": 2, "detected_title": "工程说明"},
            {"page_number": 3, "detected_title": "设备表"},
            {"page_number": 4, "detected_title": "管道命名表"},
            {"page_number": 5, "detected_title": "P&ID 流程图"},
        ],
        "project_metadata": {
            "project_name": "6万吨/年三氧化氯搬迁扩建工程",
            "project_unit": "三氯化磷罐区",
            "design_stage": "施工图",
            "production_category": "甲类",
            "design_capacity": "6万吨/年",
            "cited_standards": ["GB50316-2000", "GB50160-2008", "SH/T3007-2014"],
        },
        "equipment_list": [
            {
                "item_no": "V10301A-E",
                "description": "三氯化磷成品罐",
                "specification": "V=190m3",
                "material": "Q345R",
                "quantity": 5,
                "design_conditions": "设计温度:100C, 设计压力:常压",
            },
            {
                "item_no": "P10301A/B",
                "description": "成品输送泵",
                "specification": "Q=80m3/h",
                "material": "304",
                "quantity": 2,
                "design_conditions": "出口压力:0.6MPa",
            },
        ],
        "pipeline_list": [
            {
                "pipe_no": "PL10301",
                "diameter": 100,
                "medium": "三氯化磷",
                "operating_temp": 35,
                "operating_pressure": 0.2,
                "design_temp": 50,
                "design_pressure": 0.6,
            },
            {
                "pipe_no": "PL10302",
                "diameter": 80,
                "medium": "三氯化磷",
                "operating_temp": 35,
                "operating_pressure": 0.25,
                "design_temp": 50,
                "design_pressure": 0.8,
            },
        ],
        "pid_components": [
            {"id": "V10301A-E", "type": "储罐", "connections": ["与PL10301连接", "与P10301A/B相连"]},
            {"id": "P10301A/B", "type": "泵", "connections": ["与PL10302连接", "与V10301A-E相连"]},
            {"id": "PIC10301", "type": "压力指示控制器", "connections": ["与P10301A/B出口相连"]},
        ],
    }

    standards = """
GB50160-2008 6.1.7 甲类液体储罐进出口管道宜设置紧急切断阀，并保证事故状态下可远程切断。
GB50316-2000 8.3.4 离心泵出口管道应设置压力测量仪表，用于运行与安全监测。
SH/T3007-2014 4.3.2 关键储运单元应配置高液位报警，并保证报警点与现场位号一致。
"""

    checklist = [
        {
            "check_item": "甲类储罐的紧急切断阀",
            "target_id": "V10301A-E",
            "standard_ref": "GB50160-2008 6.1.7",
            "evidence_to_find": "请检查储罐V10301A-E进出口是否存在ESV紧急切断阀。",
        },
        {
            "check_item": "泵出口压力表配置",
            "target_id": "P10301A/B",
            "standard_ref": "GB50316-2000 8.3.4",
            "evidence_to_find": "请检查泵P10301A/B出口是否存在PI或PIC压力仪表。",
        },
        {
            "check_item": "储罐高液位报警配置",
            "target_id": "V10301A-E",
            "standard_ref": "SH/T3007-2014 4.3.2",
            "evidence_to_find": "请检查储罐V10301A-E是否存在高液位报警LAH或LSH。",
        },
    ]

    verified_evidence = [
        {
            "check_item": "甲类储罐的紧急切断阀",
            "target_id": "V10301A-E",
            "standard_ref": "GB50160-2008 6.1.7",
            "verified_evidence": "在第5页储罐V10301A-E入口支路看到标注为ESV-10301的阀门。",
            "evidence_boxes": [
                {"page_id": 5, "bbox": [0.12, 0.22, 0.18, 0.31], "label": "ESV-10301", "target_id": "V10301A-E"},
                {"page_id": 5, "bbox": [0.22, 0.20, 0.34, 0.36], "label": "V10301A-E", "target_id": "V10301A-E"},
            ],
        },
        {
            "check_item": "泵出口压力表配置",
            "target_id": "P10301A/B",
            "standard_ref": "GB50316-2000 8.3.4",
            "verified_evidence": "在第5页泵出口上方看到PIC10301，表示存在压力测量/控制仪表。",
            "evidence_boxes": [
                {"page_id": 5, "bbox": [0.52, 0.47, 0.61, 0.58], "label": "P10301A/B", "target_id": "P10301A/B"},
                {"page_id": 5, "bbox": [0.63, 0.34, 0.71, 0.44], "label": "PIC10301", "target_id": "P10301A/B"},
            ],
        },
        {
            "check_item": "储罐高液位报警配置",
            "target_id": "V10301A-E",
            "standard_ref": "SH/T3007-2014 4.3.2",
            "verified_evidence": "未在图中明确找到LAH或LSH位号，当前证据不足。",
            "evidence_boxes": [],
        },
    ]

    final_results = [
        {
            "component_id": "V10301A-E",
            "check_item": "甲类储罐的紧急切断阀",
            "standard_ref": "GB50160-2008 6.1.7",
            "status": "符合",
            "evidence": "第5页存在ESV-10301并与V10301A-E入口支路相连。",
            "reasoning": "条款要求甲类储罐进出口设置紧急切断阀。图中已定位到ESV-10301，且与储罐入口支路拓扑一致，因此判断符合。",
            "suggestions": "",
        },
        {
            "component_id": "P10301A/B",
            "check_item": "泵出口压力表配置",
            "standard_ref": "GB50316-2000 8.3.4",
            "status": "符合",
            "evidence": "第5页泵P10301A/B出口附近存在PIC10301。",
            "reasoning": "条款要求泵出口具有压力测量仪表。图中PIC10301位于泵出口支路上，满足条款要求，因此判断符合。",
            "suggestions": "",
        },
        {
            "component_id": "V10301A-E",
            "check_item": "储罐高液位报警配置",
            "standard_ref": "SH/T3007-2014 4.3.2",
            "status": "证据不足",
            "evidence": "未在图纸上明确定位到LAH/LSH位号。",
            "reasoning": "条款要求关键储罐配置高液位报警，但当前仅凭图纸局部未发现明确位号，不足以得出强结论。",
            "suggestions": "建议人工复核储罐仪表回路图或报警一览表。",
        },
    ]

    return {
        "project_title": "面向工程 PDF / P&ID 合规审查的多模态大模型后训练与证据化对齐",
        "project_context": project_context,
        "standards": standards.strip(),
        "checklist": checklist,
        "verified_evidence": verified_evidence,
        "final_results": final_results,
        "pid_page_id": 5,
    }


def build_demo_bundle():
    demo = load_demo_artifacts()
    return build_training_bundle(
        project_title=demo["project_title"],
        project_context=demo["project_context"],
        standards=demo["standards"],
        checklist=demo["checklist"],
        verified_evidence_list=demo["verified_evidence"],
        final_results=demo["final_results"],
        pid_page_id=demo["pid_page_id"],
    )


def _degrade_context_output(output: Dict[str, Any], profile: str) -> Dict[str, Any]:
    degraded = deepcopy(output)
    fields = degraded["fields"]
    if profile == "base_llm":
        degraded["fields"] = [field for idx, field in enumerate(fields) if idx % 3 != 0]
        for field in degraded["fields"][:1]:
            field["anchor"]["page_id"] = 1
    elif profile == "base_llm_rag":
        degraded["fields"] = [field for idx, field in enumerate(fields) if idx % 5 != 0]
    elif profile in {"sft", "sft_dpo", "sft_dpo_grpo"}:
        pass
    return degraded


def _degrade_ground_output(output: Dict[str, Any], profile: str) -> Dict[str, Any]:
    degraded = deepcopy(output)
    if profile == "base_llm":
        degraded["evidence_boxes"] = degraded["evidence_boxes"][:1]
        for box in degraded["evidence_boxes"]:
            box["page_id"] = 4
    elif profile == "base_llm_rag":
        if degraded["evidence_boxes"]:
            degraded["evidence_boxes"][0]["bbox"] = {"x1": 0.05, "y1": 0.05, "x2": 0.15, "y2": 0.15}
    elif profile == "sft":
        if degraded["evidence_boxes"]:
            degraded["evidence_boxes"] = degraded["evidence_boxes"][:-1] or degraded["evidence_boxes"]
    elif profile in {"sft_dpo", "sft_dpo_grpo"}:
        pass
    return degraded


def _degrade_decision_output(output: Dict[str, Any], profile: str) -> Dict[str, Any]:
    degraded = deepcopy(output)
    if profile == "base_llm":
        degraded["verdict"] = "符合"
        degraded["clause_ids"] = ["GB99999-2099 9.9.9"]
        degraded["evidence"] = []
        degraded["topology_path"] = ["FAKE-001", "FAKE-999"]
    elif profile == "base_llm_rag":
        degraded["evidence"] = degraded["evidence"][:1]
        if degraded["verdict"] == "证据不足":
            degraded["verdict"] = "不符合"
    elif profile == "sft":
        if degraded["verdict"] != "证据不足":
            degraded["evidence"] = degraded["evidence"][:1]
    elif profile in {"sft_dpo", "sft_dpo_grpo"}:
        pass
    return degraded


def _degrade_audit_item_output(output: Dict[str, Any], profile: str) -> Dict[str, Any]:
    degraded = deepcopy(output)
    items = degraded["audit_items"]
    if profile == "base_llm":
        if items:
            items[0]["clause_id"] = "GB99999-2099 9.9.9"
            items[0]["audit_object"] = "FAKE-OBJECT-001"
            items[0]["audit_question"] = "请综合判断是否合理。"
            items[0]["retrieval_trace"] = []
            items.append(deepcopy(items[0]))
    elif profile == "base_llm_rag":
        if items:
            items[0]["audit_question"] = "请看下这个对象是否没问题。"
            items[0]["retrieval_trace"] = items[0]["retrieval_trace"][:1]
    elif profile == "sft":
        if items:
            items[-1]["retrieval_trace"] = []
    elif profile == "sft_dpo":
        if items:
            items[-1]["priority"] = 4
    elif profile == "sft_dpo_grpo":
        pass
    return degraded


def simulate_prediction_sets(bundle: Dict[str, Any], profile: str) -> Dict[str, Dict[str, Any]]:
    prediction_sets = {"sft_parse": {}, "sft_ground": {}, "sft_decision": {}, "sft_audit_item": {}}
    for record in bundle["task_datasets"]["sft_parse"]:
        prediction_sets["sft_parse"][record["sample_id"]] = _degrade_context_output(record["gold_output"], profile)
    for record in bundle["task_datasets"]["sft_ground"]:
        prediction_sets["sft_ground"][record["sample_id"]] = _degrade_ground_output(record["gold_output"], profile)
    for record in bundle["task_datasets"]["sft_decision"]:
        prediction_sets["sft_decision"][record["sample_id"]] = _degrade_decision_output(record["gold_output"], profile)
    for record in bundle["task_datasets"]["sft_audit_item"]:
        prediction_sets["sft_audit_item"][record["sample_id"]] = _degrade_audit_item_output(record["gold_output"], profile)
    return prediction_sets


def build_benchmark_table(bundle: Dict[str, Any], project_context: Dict[str, Any] | None = None):
    source_artifacts = bundle.get("source_artifacts", {})
    project_context = project_context or source_artifacts.get("project_context", {})
    rag_output = source_artifacts.get("rag_artifacts", {})
    downstream_hits = source_artifacts.get("verified_evidence", [])
    profiles = [
        ("base LLM", "base_llm"),
        ("base LLM + RAG", "base_llm_rag"),
        ("SFT", "sft"),
        ("SFT + DPO", "sft_dpo"),
        ("SFT + DPO + GRPO", "sft_dpo_grpo"),
    ]
    rows = []
    for label, profile in profiles:
        predictions = simulate_prediction_sets(bundle, profile)
        metrics = evaluate_all_tasks(
            bundle["task_datasets"],
            predictions,
            project_context=project_context,
            rag_output=rag_output,
            downstream_hits=downstream_hits,
        )
        rows.append({"baseline": label, **metrics})
    return rows
