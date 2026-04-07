import json
from typing import Any, Dict, List

import streamlit as st

from posttrain import (
    TrainingBundle,
    build_benchmark_table,
    build_demo_bundle,
    bundle_to_jsonl,
    score_audit_item_prediction,
    score_audit_prediction,
)
from train.formatters import build_audit_item_prompt


st.set_page_config(
    page_title="RAG + 微调 + 后训练统一工作台",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="expanded",
)


PROJECT_SUMMARY = """
这个版本把项目重构为一个 `RAG、微调、后训练并重` 的统一工作台。
项目主线不再是直接输出最终审查结论，而是围绕“审查项生成与调度”构建完整闭环：
`RAG -> 审查项生成 -> 证据定位 -> 最终判断`。
"""

KEY_MESSAGES = [
    "RAG 负责法规条款召回、重排和引用链追踪，为审查项生成提供 grounded constraints。",
    "SFT 微调负责让文本 LLM 稳定生成结构化、可执行、可验证的审查项。",
    "DPO/GRPO 后训练继续优化审查项质量，压制重复、空泛、不可核验的问题。",
    "VLM + 图谱执行层负责证据定位与下游验证，用执行反馈回流 reward。",
]


def _load_bundle_from_upload(uploaded_file) -> TrainingBundle:
    payload = json.load(uploaded_file)
    return TrainingBundle.model_validate(payload)


def _bundle_has_required_datasets(bundle: TrainingBundle) -> bool:
    required = {"sft_parse", "sft_ground", "sft_decision", "sft_audit_item", "dpo_audit_item", "grpo_audit_item"}
    return required.issubset(bundle.task_datasets.keys())


def _dataset_counts(bundle: TrainingBundle) -> List[Dict[str, Any]]:
    return [{"dataset": name, "num_samples": len(records)} for name, records in bundle.task_datasets.items()]


def _json_download(label: str, payload: str, filename: str) -> None:
    st.download_button(label, data=payload, file_name=filename, mime="application/json", use_container_width=True)


def _split_benchmark_rows(rows: List[Dict[str, Any]]) -> tuple[list[Dict[str, Any]], list[Dict[str, Any]]]:
    item_rows = []
    decision_rows = []
    for row in rows:
        item_rows.append(
            {
                "baseline": row["baseline"],
                "clause_recall_at_k": row["clause_recall_at_k"],
                "audit_item_clause_accuracy": row["audit_item_clause_accuracy"],
                "audit_item_object_accuracy": row["audit_item_object_accuracy"],
                "audit_item_dedup_rate": row["audit_item_dedup_rate"],
                "audit_item_actionability_rate": row["audit_item_actionability_rate"],
                "coverage_rate": row["coverage_rate"],
                "downstream_evidence_hit_rate": row["downstream_evidence_hit_rate"],
            }
        )
        decision_rows.append(
            {
                "baseline": row["baseline"],
                "field_f1": row["field_f1"],
                "grounding_f1": row["grounding_f1"],
                "verdict_accuracy": row["verdict_accuracy"],
                "unsupported_claim_rate": row["unsupported_claim_rate"],
                "abstain_precision": row["abstain_precision"],
                "abstain_recall": row["abstain_recall"],
            }
        )
    return item_rows, decision_rows


with st.sidebar:
    st.markdown("## 数据源")
    source_mode = st.radio("选择工作模式", options=["内置 Demo", "上传 bundle.json"], help="推荐先用内置 Demo 预览完整项目闭环。")
    uploaded_bundle = None
    if source_mode == "上传 bundle.json":
        uploaded_bundle = st.file_uploader("上传 Training Bundle", type=["json"])

    st.markdown("---")
    st.markdown("## 默认配置")
    st.code(
        "\n".join(
            [
                "text_model = Qwen/Qwen2.5-14B-Instruct",
                "vlm = Qwen/Qwen2.5-VL-7B-Instruct",
                "peft = qlora",
                "stages = SFT -> DPO -> GRPO",
                "rag = dense retrieval + rerank",
            ]
        ),
        language="ini",
    )

    st.markdown("---")
    st.markdown("## 快速导出")


if source_mode == "上传 bundle.json" and uploaded_bundle:
    try:
        bundle = _load_bundle_from_upload(uploaded_bundle)
        if not _bundle_has_required_datasets(bundle):
            st.sidebar.warning("上传的 bundle.json 缺少新工作台所需的数据集，已回退到内置 Demo。")
            bundle = build_demo_bundle()
    except Exception as exc:
        st.sidebar.error(f"bundle.json 解析失败: {exc}")
        bundle = build_demo_bundle()
else:
    bundle = build_demo_bundle()

bundle_dict = bundle.model_dump()
source_artifacts = bundle.source_artifacts
rag_artifacts = source_artifacts.get("rag_artifacts", {})
project_context = source_artifacts.get("project_context", {})
benchmark_rows = build_benchmark_table(bundle_dict)
item_benchmark_rows, decision_benchmark_rows = _split_benchmark_rows(benchmark_rows)


st.title("面向工程 PDF / P&ID 合规审查的统一工作台")
st.caption("RAG + 微调 + 后训练并重 | 审查项生成与调度为主线")
st.write(PROJECT_SUMMARY)
for line in KEY_MESSAGES:
    st.markdown(f"- {line}")

hero_cols = st.columns(5)
hero_cols[0].metric("RAG Queries", len(rag_artifacts.get("queries", [])))
hero_cols[1].metric("Retrieved Clauses", len(rag_artifacts.get("grouped_clauses", {})))
hero_cols[2].metric("SFT Audit Items", len(bundle.task_datasets["sft_audit_item"]))
hero_cols[3].metric("DPO Pairs", len(bundle.task_datasets["dpo_audit_item"]))
hero_cols[4].metric("GRPO Records", len(bundle.task_datasets["grpo_audit_item"]))

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    ["项目定位", "RAG", "SFT 微调", "DPO/GRPO 后训练", "执行闭环", "Benchmark"]
)

with tab1:
    st.subheader("项目定位")
    st.markdown("核心链路：`RAG -> 审查项生成 -> 证据定位 -> 最终判断`")
    st.markdown(
        """
这个项目不再把“最终报告生成”当作唯一亮点，而是把审查问题分解为机器可执行的结构化审查项。
RAG、微调、后训练三条主线围绕同一个中间表示协同工作。
"""
    )
    st.subheader("Bundle 概览")
    st.dataframe(_dataset_counts(bundle), use_container_width=True, hide_index=True)
    st.json(
        {
            "source_artifacts": list(source_artifacts.keys()),
            "topology_summary_keys": list(source_artifacts.get("topology_summary", {}).keys()),
            "audit_item_reward_weights": bundle.audit_item_reward_weights.model_dump(),
            "decision_reward_weights": bundle.reward_weights.model_dump(),
        }
    )

with tab2:
    st.subheader("RAG 检索与重排")
    rag_cols = st.columns(3)
    rag_cols[0].markdown("**Queries**")
    rag_cols[0].json(rag_artifacts.get("queries", []))
    rag_cols[1].markdown("**Coverage Stats**")
    rag_cols[1].json(rag_artifacts.get("coverage_stats", {}))
    rag_cols[2].markdown("**Top Grouped Clauses**")
    rag_cols[2].json(list(rag_artifacts.get("grouped_clauses", {}).values())[:3])

    st.subheader("Retrieval Trace")
    st.dataframe(rag_artifacts.get("retrieval_traces", []), use_container_width=True, hide_index=True)

with tab3:
    st.subheader("SFT 微调目标：审查项生成")
    sample = bundle.task_datasets["sft_audit_item"][0]
    sft_cols = st.columns(2)
    sft_cols[0].markdown("**Prompt Preview**")
    sft_cols[0].code(build_audit_item_prompt(sample), language="markdown")
    sft_cols[1].markdown("**Gold Output**")
    sft_cols[1].json(sample["gold_output"])

    st.subheader("训练配置")
    st.json(bundle.defaults.model_dump())

    st.subheader("下载训练数据")
    dl_cols = st.columns(4)
    with dl_cols[0]:
        _json_download("下载 bundle.json", bundle.model_dump_json(indent=2), "bundle.json")
    with dl_cols[1]:
        _json_download("下载 sft_audit_item.jsonl", bundle_to_jsonl(bundle.task_datasets["sft_audit_item"]), "sft_audit_item.jsonl")
    with dl_cols[2]:
        _json_download("下载 sft_ground.jsonl", bundle_to_jsonl(bundle.task_datasets["sft_ground"]), "sft_ground.jsonl")
    with dl_cols[3]:
        _json_download("下载 sft_decision.jsonl", bundle_to_jsonl(bundle.task_datasets["sft_decision"]), "sft_decision.jsonl")

with tab4:
    st.subheader("DPO/GRPO：优化审查项质量")
    preference = bundle.task_datasets["dpo_audit_item"][0]
    pref_cols = st.columns(2)
    pref_cols[0].markdown("**Chosen**")
    pref_cols[0].json(preference["chosen"])
    pref_cols[1].markdown("**Rejected**")
    pref_cols[1].json(preference["rejected"])

    st.subheader("审查项 Reward Verifier")
    audit_item_sample = bundle.task_datasets["sft_audit_item"][0]
    default_candidate = json.dumps(preference["rejected"]["structured_output"], ensure_ascii=False, indent=2)
    candidate_text = st.text_area("输入待打分的审查项 JSON", value=default_candidate, height=260)
    if st.button("运行审查项 Verifier", type="primary"):
        try:
            candidate = json.loads(candidate_text)
        except json.JSONDecodeError as exc:
            st.error(f"候选输出不是合法 JSON: {exc}")
        else:
            result = score_audit_item_prediction(
                sample_id=audit_item_sample["sample_id"],
                prediction=candidate,
                gold_output=audit_item_sample["gold_output"],
                project_context=project_context,
                rag_output=rag_artifacts,
                downstream_hits=source_artifacts.get("verified_evidence", []),
            )
            result_cols = st.columns(2)
            result_cols[0].markdown("**Reward Breakdown**")
            result_cols[0].json(result.breakdown.model_dump())
            result_cols[1].markdown("**Violations**")
            result_cols[1].json(result.violations)

    grpo_cols = st.columns(2)
    with grpo_cols[0]:
        _json_download("下载 dpo_audit_item.jsonl", bundle_to_jsonl(bundle.task_datasets["dpo_audit_item"]), "dpo_audit_item.jsonl")
    with grpo_cols[1]:
        _json_download("下载 grpo_audit_item.jsonl", bundle_to_jsonl(bundle.task_datasets["grpo_audit_item"]), "grpo_audit_item.jsonl")

with tab5:
    st.subheader("执行闭环")
    exec_cols = st.columns(2)
    exec_cols[0].markdown("**Evidence Grounding Sample**")
    exec_cols[0].json(bundle.task_datasets["sft_ground"][0])
    exec_cols[1].markdown("**Decision Sample**")
    exec_cols[1].json(bundle.task_datasets["sft_decision"][0])

    st.subheader("Decision-level Verifier")
    decision_sample = bundle.task_datasets["sft_decision"][0]
    decision_candidate = json.dumps(decision_sample["gold_output"], ensure_ascii=False, indent=2)
    decision_text = st.text_area("输入待打分的最终判断 JSON", value=decision_candidate, height=240)
    if st.button("运行最终判断 Verifier"):
        try:
            candidate = json.loads(decision_text)
        except json.JSONDecodeError as exc:
            st.error(f"候选输出不是合法 JSON: {exc}")
        else:
            result = score_audit_prediction(
                sample_id=decision_sample["sample_id"],
                prediction=candidate,
                gold_output=decision_sample["gold_output"],
                project_context=project_context,
                reward_weights=bundle.reward_weights,
            )
            result_cols = st.columns(3)
            result_cols[0].markdown("**Reward Breakdown**")
            result_cols[0].json(result.breakdown.model_dump())
            result_cols[1].markdown("**Flags**")
            result_cols[1].json(result.flags.model_dump())
            result_cols[2].markdown("**Violations**")
            result_cols[2].json(result.violations)

with tab6:
    st.subheader("审查项主指标")
    st.dataframe(item_benchmark_rows, use_container_width=True, hide_index=True)

    st.subheader("最终审查指标")
    st.dataframe(decision_benchmark_rows, use_container_width=True, hide_index=True)

    st.subheader("对外口径")
    st.markdown(
        """
- RAG 不是附属功能，而是审查项生成的 grounded constraints 提供者。
- 微调和后训练都围绕 `AuditItemGeneration` 展开，而不是泛化地“调一个 LLM”。
- VLM 和图谱执行层的价值，在于把审查项真正执行下去，并把 evidence hit 反馈回 reward。
"""
    )
