from __future__ import annotations

import random
from copy import deepcopy
from typing import Any, Dict, List

from .builder import build_training_bundle
from .schemas import TrainingBundle


CLAUSE_LIBRARY: Dict[str, Dict[str, str]] = {
    "GB50160-2008 6.1.7": {
        "body": "甲类液体储罐进出口管道宜设置紧急切断阀，并保证事故状态下可远程切断。",
        "check_item": "紧急切断阀配置",
        "question": "请核查{target_id}进出口是否存在ESV紧急切断阀并支持远程切断。",
        "feature_template": "ESV{project:03d}{slot:02d}",
        "evidence_type": "symbol_presence",
    },
    "GB50316-2000 8.3.4": {
        "body": "离心泵出口管道应设置压力测量仪表，用于运行与安全监测。",
        "check_item": "泵出口压力仪表",
        "question": "请核查{target_id}出口是否配置PI或PIC压力仪表。",
        "feature_template": "PIC{project:03d}{slot:02d}",
        "evidence_type": "instrument_config",
    },
    "SH/T3007-2014 4.3.2": {
        "body": "关键储运单元应配置高液位报警，并保证报警点与现场位号一致。",
        "check_item": "高液位报警配置",
        "question": "请核查{target_id}是否配置LAH或LSH高液位报警位号。",
        "feature_template": "LAH{project:03d}{slot:02d}",
        "evidence_type": "tag_text",
    },
    "HG/T20570.14-1995 5.2.1": {
        "body": "反应器应设置温度测量并在高温工况下配置报警或联锁措施。",
        "check_item": "反应器温度报警联锁",
        "question": "请核查{target_id}是否设置温度测点以及高温报警或联锁。",
        "feature_template": "TSH{project:03d}{slot:02d}",
        "evidence_type": "protection_logic",
    },
    "SH/T3019-2016 3.4.6": {
        "body": "换热器入口和出口应设置必要的温度测点，用于运行监测和工艺核对。",
        "check_item": "换热器温度测点",
        "question": "请核查{target_id}入口和出口是否设置TI温度测点。",
        "feature_template": "TI{project:03d}{slot:02d}",
        "evidence_type": "parameter_label",
    },
    "NB/T47003.1-2009 6.3.2": {
        "body": "受压容器及可能形成超压的封闭管段应设置安全泄放装置或等效保护措施。",
        "check_item": "超压泄放保护",
        "question": "请核查{target_id}相关受压段是否设置PSV等泄放保护。",
        "feature_template": "PSV{project:03d}{slot:02d}",
        "evidence_type": "symbol_presence",
    },
}

BLUEPRINTS: List[Dict[str, Any]] = [
    {
        "family": "tank_farm",
        "unit_name": "化工原料罐区",
        "category": "甲类",
        "capacity_range": (4, 12),
        "roles": [
            {"role": "primary", "prefix": "V", "slot": 1, "type": "储罐", "desc": "原料储罐", "spec": "V={cap}m3"},
            {"role": "secondary", "prefix": "P", "slot": 1, "type": "泵", "desc": "输送泵", "spec": "Q={flow}m3/h"},
            {"role": "tertiary", "prefix": "PL", "slot": 1, "type": "管线", "desc": "出料管线", "spec": "DN{dn}"},
        ],
        "audit_roles": [
            ("primary", "GB50160-2008 6.1.7"),
            ("secondary", "GB50316-2000 8.3.4"),
            ("primary", "SH/T3007-2014 4.3.2"),
        ],
    },
    {
        "family": "reaction_unit",
        "unit_name": "聚合反应单元",
        "category": "甲类",
        "capacity_range": (2, 8),
        "roles": [
            {"role": "primary", "prefix": "R", "slot": 1, "type": "反应器", "desc": "聚合反应器", "spec": "V={cap}m3"},
            {"role": "secondary", "prefix": "P", "slot": 2, "type": "循环泵", "desc": "循环泵", "spec": "Q={flow}m3/h"},
            {"role": "tertiary", "prefix": "E", "slot": 1, "type": "换热器", "desc": "冷却器", "spec": "A={area}m2"},
        ],
        "audit_roles": [
            ("primary", "HG/T20570.14-1995 5.2.1"),
            ("secondary", "GB50316-2000 8.3.4"),
            ("primary", "NB/T47003.1-2009 6.3.2"),
        ],
    },
    {
        "family": "heat_exchange_skid",
        "unit_name": "换热橇装单元",
        "category": "乙类",
        "capacity_range": (1, 5),
        "roles": [
            {"role": "primary", "prefix": "E", "slot": 2, "type": "换热器", "desc": "板式换热器", "spec": "A={area}m2"},
            {"role": "secondary", "prefix": "P", "slot": 3, "type": "循环泵", "desc": "热媒循环泵", "spec": "Q={flow}m3/h"},
            {"role": "tertiary", "prefix": "V", "slot": 2, "type": "缓冲罐", "desc": "缓冲罐", "spec": "V={cap}m3"},
        ],
        "audit_roles": [
            ("primary", "SH/T3019-2016 3.4.6"),
            ("secondary", "GB50316-2000 8.3.4"),
            ("tertiary", "NB/T47003.1-2009 6.3.2"),
        ],
    },
    {
        "family": "loading_station",
        "unit_name": "装车与输送站",
        "category": "甲类",
        "capacity_range": (3, 10),
        "roles": [
            {"role": "primary", "prefix": "V", "slot": 3, "type": "装车罐", "desc": "装车缓冲罐", "spec": "V={cap}m3"},
            {"role": "secondary", "prefix": "P", "slot": 4, "type": "装车泵", "desc": "装车泵", "spec": "Q={flow}m3/h"},
            {"role": "tertiary", "prefix": "L", "slot": 1, "type": "装车臂", "desc": "顶部装车臂", "spec": "L={len}m"},
        ],
        "audit_roles": [
            ("primary", "GB50160-2008 6.1.7"),
            ("secondary", "GB50316-2000 8.3.4"),
            ("primary", "SH/T3007-2014 4.3.2"),
        ],
    },
]


def _make_tag(prefix: str, project_index: int, slot: int, suffix: str = "") -> str:
    body = f"{project_index:03d}{slot:02d}"
    if prefix == "P":
        return f"{prefix}{body}A/B"
    return f"{prefix}{body}{suffix}"


def _make_pipeline_tag(project_index: int, slot: int) -> str:
    return f"PL{project_index:03d}{slot:02d}"


def _make_box(project_index: int, item_index: int, variant: int) -> List[float]:
    base_x = 0.08 + ((project_index * 0.07 + item_index * 0.11 + variant * 0.05) % 0.55)
    base_y = 0.12 + ((project_index * 0.05 + item_index * 0.09 + variant * 0.04) % 0.48)
    width = 0.08 + 0.01 * (variant % 3)
    height = 0.08 + 0.01 * ((variant + 1) % 3)
    return [round(base_x, 3), round(base_y, 3), round(min(base_x + width, 0.96), 3), round(min(base_y + height, 0.94), 3)]


def _status_for(project_index: int, item_index: int) -> str:
    return ["符合", "不符合", "证据不足"][(project_index + item_index) % 3]


def _build_project_context(project_index: int, blueprint: Dict[str, Any], rng: random.Random) -> Dict[str, Any]:
    capacity = rng.randint(*blueprint["capacity_range"])
    flow = rng.randint(20, 120)
    area = rng.randint(18, 80)
    length = rng.randint(8, 20)
    dn = rng.choice([50, 80, 100, 150, 200])

    role_map: Dict[str, str] = {}
    equipment_list: List[Dict[str, Any]] = []
    pipeline_list: List[Dict[str, Any]] = []
    pid_components: List[Dict[str, Any]] = []

    page_titles = ["封面", "工程说明", "设备表", "管道命名表", "P&ID 流程图"]
    document_map = [{"page_number": index + 1, "detected_title": title} for index, title in enumerate(page_titles)]

    for role_spec in blueprint["roles"]:
        role = role_spec["role"]
        prefix = role_spec["prefix"]
        slot = role_spec["slot"]
        tag = _make_tag(prefix, project_index, slot)
        role_map[role] = tag

        if prefix == "PL":
            pipeline_list.append(
                {
                    "pipe_no": tag,
                    "diameter": dn,
                    "medium": rng.choice(["甲醇", "乙酸乙酯", "氨水", "热媒油", "工艺液"]),
                    "operating_temp": rng.randint(20, 90),
                    "operating_pressure": round(rng.uniform(0.1, 1.2), 2),
                    "design_temp": rng.randint(40, 140),
                    "design_pressure": round(rng.uniform(0.5, 1.8), 2),
                }
            )
        else:
            equipment_list.append(
                {
                    "item_no": tag,
                    "description": role_spec["desc"],
                    "specification": role_spec["spec"].format(cap=capacity * 10, flow=flow, area=area, len=length, dn=dn),
                    "material": rng.choice(["Q345R", "304", "316L", "20#"]),
                    "quantity": 1 if prefix != "P" else 2,
                    "design_conditions": f"设计温度:{rng.randint(40, 180)}C, 设计压力:{round(rng.uniform(0.2, 1.6), 2)}MPa",
                }
            )
            pid_components.append({"id": tag, "type": role_spec["type"], "connections": []})

    pipe_a = _make_pipeline_tag(project_index, 1)
    pipe_b = _make_pipeline_tag(project_index, 2)
    pipeline_list.extend(
        [
            {
                "pipe_no": pipe_a,
                "diameter": dn,
                "medium": rng.choice(["物料液", "循环液", "热媒", "原料气"]),
                "operating_temp": rng.randint(25, 120),
                "operating_pressure": round(rng.uniform(0.15, 1.3), 2),
                "design_temp": rng.randint(60, 180),
                "design_pressure": round(rng.uniform(0.5, 2.0), 2),
            },
            {
                "pipe_no": pipe_b,
                "diameter": max(40, dn - 20),
                "medium": rng.choice(["回流液", "冷却液", "出料液"]),
                "operating_temp": rng.randint(20, 100),
                "operating_pressure": round(rng.uniform(0.1, 1.0), 2),
                "design_temp": rng.randint(40, 150),
                "design_pressure": round(rng.uniform(0.4, 1.6), 2),
            },
        ]
    )

    if pid_components:
        pid_components[0]["connections"] = [f"与{pipe_a}连接", f"与{role_map.get('secondary', pipe_b)}相连"]
    if len(pid_components) > 1:
        pid_components[1]["connections"] = [f"与{pipe_b}连接", f"与{role_map.get('primary', pipe_a)}相连"]
    if len(pid_components) > 2:
        pid_components[2]["connections"] = [f"与{role_map.get('primary', pipe_a)}相连", f"与{role_map.get('secondary', pipe_b)}相连"]

    metadata = {
        "project_name": f"{rng.choice(['绿色化工', '精细化学', '新材料', '能源化工'])}{project_index:03d}号扩建项目",
        "project_unit": blueprint["unit_name"],
        "design_stage": rng.choice(["方案设计", "初步设计", "施工图"]),
        "production_category": blueprint["category"],
        "design_capacity": f"{capacity}万吨/年",
        "project_family": blueprint["family"],
    }
    return {
        "document_map": document_map,
        "project_metadata": metadata,
        "equipment_list": equipment_list,
        "pipeline_list": pipeline_list,
        "pid_components": pid_components,
        "_role_map": role_map,
    }


def _build_artifacts_for_project(project_index: int, rng: random.Random) -> Dict[str, Any]:
    blueprint = deepcopy(rng.choice(BLUEPRINTS))
    context = _build_project_context(project_index, blueprint, rng)
    role_map = context.pop("_role_map")

    checklist: List[Dict[str, Any]] = []
    verified_evidence: List[Dict[str, Any]] = []
    final_results: List[Dict[str, Any]] = []
    standards_lines: List[str] = []

    for item_index, (role, clause_id) in enumerate(blueprint["audit_roles"], start=1):
        clause = CLAUSE_LIBRARY[clause_id]
        target_id = role_map[role]
        check_item = f"{context['project_metadata']['project_unit']}-{clause['check_item']}"
        status = _status_for(project_index, item_index)
        standards_lines.append(f"{clause_id} {clause['body']}")

        checklist.append(
            {
                "check_item": check_item,
                "target_id": target_id,
                "standard_ref": clause_id,
                "evidence_to_find": clause["question"].format(target_id=target_id),
            }
        )

        feature_id = clause["feature_template"].format(project=project_index, slot=item_index)
        evidence_boxes = []
        if status == "符合":
            evidence_boxes = [
                {"page_id": 5, "bbox": _make_box(project_index, item_index, 0), "label": target_id, "target_id": target_id},
                {"page_id": 5, "bbox": _make_box(project_index, item_index, 1), "label": feature_id, "target_id": target_id},
            ]
            verified_text = f"第5页可见{target_id}附近存在{feature_id}，与条款要求一致。"
            reasoning = f"条款要求{target_id}配置相关安全或监测要素。图中已定位到{feature_id}，且与目标对象拓扑位置一致，因此判断符合。"
            suggestions = ""
        elif status == "不符合":
            evidence_boxes = [
                {"page_id": 5, "bbox": _make_box(project_index, item_index, 0), "label": target_id, "target_id": target_id}
            ]
            verified_text = f"第5页仅定位到{target_id}本体，未发现满足条款要求的{feature_id}。"
            reasoning = f"条款要求{target_id}具备对应配置，但当前图纸仅见目标对象本体，未见{feature_id}或等效措施，因此判断不符合。"
            suggestions = f"建议补充{feature_id}相关设计并在P&ID中明确标注。"
        else:
            verified_text = f"第5页未能明确识别{feature_id}，当前证据不足。"
            reasoning = f"条款要求{target_id}满足对应配置，但当前图纸未提供足够证据确认{feature_id}是否存在，只能给出证据不足。"
            suggestions = f"建议补充回路图或设备表以核实{feature_id}。"

        verified_evidence.append(
            {
                "check_item": check_item,
                "target_id": target_id,
                "standard_ref": clause_id,
                "verified_evidence": verified_text,
                "evidence_boxes": evidence_boxes,
            }
        )
        final_results.append(
            {
                "component_id": target_id,
                "check_item": check_item,
                "standard_ref": clause_id,
                "status": status,
                "evidence": verified_text,
                "reasoning": reasoning,
                "suggestions": suggestions,
            }
        )

    return {
        "project_title": f"{context['project_metadata']['project_name']}-{context['project_metadata']['project_unit']}",
        "project_context": context,
        "standards": "\n".join(dict.fromkeys(standards_lines)),
        "checklist": checklist,
        "verified_evidence": verified_evidence,
        "final_results": final_results,
        "pid_page_id": 5,
    }


def _prefix_bundle_records(bundle: TrainingBundle, prefix: str) -> Dict[str, List[Dict[str, Any]]]:
    prefixed: Dict[str, List[Dict[str, Any]]] = {}
    for dataset_name, records in bundle.task_datasets.items():
        dataset_records: List[Dict[str, Any]] = []
        for record in deepcopy(records):
            if "sample_id" in record:
                record["sample_id"] = f"{prefix}-{record['sample_id']}"
            dataset_records.append(record)
        prefixed[dataset_name] = dataset_records
    return prefixed


def build_synthetic_bundle(num_projects: int = 64, seed: int = 42) -> TrainingBundle:
    rng = random.Random(seed)
    bundles: List[TrainingBundle] = []
    projects: List[Dict[str, Any]] = []

    for project_index in range(1, num_projects + 1):
        artifacts = _build_artifacts_for_project(project_index, rng)
        bundle = build_training_bundle(
            project_title=artifacts["project_title"],
            project_context=artifacts["project_context"],
            standards=artifacts["standards"],
            checklist=artifacts["checklist"],
            verified_evidence_list=artifacts["verified_evidence"],
            final_results=artifacts["final_results"],
            pid_page_id=artifacts["pid_page_id"],
        )
        bundles.append(bundle)
        projects.append(
            {
                "project_title": artifacts["project_title"],
                "project_context": artifacts["project_context"],
                "standards": artifacts["standards"],
                "checklist": artifacts["checklist"],
                "verified_evidence": artifacts["verified_evidence"],
                "final_results": artifacts["final_results"],
                "pid_page_id": artifacts["pid_page_id"],
            }
        )

    if not bundles:
        raise ValueError("num_projects must be >= 1")

    merged_task_datasets = {name: [] for name in bundles[0].task_datasets.keys()}
    for index, bundle in enumerate(bundles, start=1):
        prefixed = _prefix_bundle_records(bundle, f"syn{index:04d}")
        for dataset_name, records in prefixed.items():
            merged_task_datasets[dataset_name].extend(records)

    first_bundle = bundles[0]
    return TrainingBundle(
        project_title=f"合成审查项训练包 ({num_projects} projects)",
        summary=(
            "Synthetic multi-project training bundle for experiencing text SFT/DPO/GRPO on "
            "audit-item generation with balanced comply/non-comply/insufficient evidence cases."
        ),
        task_datasets=merged_task_datasets,
        source_artifacts={
            **first_bundle.source_artifacts,
            "projects": projects,
            "synthetic_meta": {"num_projects": num_projects, "seed": seed, "blueprints": [item["family"] for item in BLUEPRINTS]},
        },
        defaults=first_bundle.defaults,
        reward_weights=first_bundle.reward_weights,
        audit_item_reward_weights=first_bundle.audit_item_reward_weights,
        notes=first_bundle.notes
        + [
            "This bundle is synthetic and intended for workflow validation, distributed training smoke tests, and reward debugging.",
            "Project-level contexts, evidence, and compliance statuses are generated from domain-specific templates with controlled perturbations.",
        ],
    )
