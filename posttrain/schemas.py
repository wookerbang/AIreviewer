from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field, model_validator

from rag.schemas import RetrievalTrace

EvidenceType = Literal[
    "symbol_presence",
    "tag_text",
    "connection_path",
    "instrument_config",
    "protection_logic",
    "cross_page_ref",
    "parameter_label",
]
RiskLevel = Literal["low", "medium", "high", "critical"]


class NormalizedBBox(BaseModel):
    x1: float = Field(ge=0.0, le=1.0)
    y1: float = Field(ge=0.0, le=1.0)
    x2: float = Field(ge=0.0, le=1.0)
    y2: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_order(self) -> "NormalizedBBox":
        if self.x2 <= self.x1 or self.y2 <= self.y1:
            raise ValueError("bbox must satisfy x2 > x1 and y2 > y1")
        return self


class SourceAnchor(BaseModel):
    page_id: int = Field(ge=1)
    bbox: Optional[NormalizedBBox] = None
    anchor_text: Optional[str] = None
    source_type: Literal["ocr", "visual", "topology", "synthetic"] = "synthetic"

    @model_validator(mode="after")
    def validate_support(self) -> "SourceAnchor":
        if not self.bbox and not self.anchor_text:
            raise ValueError("anchor must include bbox or anchor_text")
        return self


class ContextField(BaseModel):
    name: str
    value: str
    anchor: SourceAnchor


class ContextParseOutput(BaseModel):
    fields: List[ContextField] = Field(default_factory=list)


class GroundedObject(BaseModel):
    object_id: str
    label: str
    anchor: SourceAnchor


class EvidenceBox(BaseModel):
    page_id: int = Field(ge=1)
    bbox: NormalizedBBox
    label: str
    target_id: Optional[str] = None


class MissingEvidence(BaseModel):
    label: str
    reason: str


class EvidenceGroundingOutput(BaseModel):
    objects: List[GroundedObject] = Field(default_factory=list)
    evidence_boxes: List[EvidenceBox] = Field(default_factory=list)
    missing_evidence: List[MissingEvidence] = Field(default_factory=list)


class AuditEvidence(BaseModel):
    page_id: int = Field(ge=1)
    bbox: Optional[NormalizedBBox] = None
    anchor_text: Optional[str] = None
    label: str
    clause_id: Optional[str] = None

    @model_validator(mode="after")
    def validate_support(self) -> "AuditEvidence":
        if not self.bbox and not self.anchor_text:
            raise ValueError("audit evidence must include bbox or anchor_text")
        return self


class AuditDecisionOutput(BaseModel):
    verdict: Literal["符合", "不符合", "证据不足"]
    clause_ids: List[str] = Field(default_factory=list)
    evidence: List[AuditEvidence] = Field(default_factory=list)
    topology_path: List[str] = Field(default_factory=list)
    reasoning_short: str = ""


class AuditItem(BaseModel):
    item_id: str
    audit_object: str
    clause_id: str
    audit_question: str
    required_evidence: EvidenceType
    priority: int = Field(ge=1, le=5)
    risk_level: RiskLevel
    retrieval_trace: List[RetrievalTrace] = Field(default_factory=list)
    topology_targets: List[str] = Field(default_factory=list)
    rationale_short: str = ""


class AuditItemGenerationOutput(BaseModel):
    audit_items: List[AuditItem] = Field(default_factory=list)


class TaskSampleBase(BaseModel):
    sample_id: str
    instruction: str
    inputs: Dict[str, Any] = Field(default_factory=dict)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class ContextParseSample(TaskSampleBase):
    task_type: Literal["context_parse"] = "context_parse"
    gold_output: ContextParseOutput


class EvidenceGroundingSample(TaskSampleBase):
    task_type: Literal["evidence_grounding"] = "evidence_grounding"
    gold_output: EvidenceGroundingOutput


class AuditDecisionSample(TaskSampleBase):
    task_type: Literal["audit_decision"] = "audit_decision"
    gold_output: AuditDecisionOutput


class AuditItemGenerationSample(TaskSampleBase):
    task_type: Literal["audit_item_generation"] = "audit_item_generation"
    gold_output: AuditItemGenerationOutput


class RewardBreakdown(BaseModel):
    format: float = Field(ge=0.0, le=1.0)
    clause_grounding: float = Field(ge=0.0, le=1.0)
    evidence_grounding: float = Field(ge=0.0, le=1.0)
    topology_consistency: float = Field(ge=0.0, le=1.0)
    verdict: float = Field(ge=0.0, le=1.0)
    abstain_calibration: float = Field(ge=0.0, le=1.0)
    total_reward: float


class AuditItemRewardBreakdown(BaseModel):
    format_validity: float = Field(ge=0.0, le=1.0)
    clause_grounding: float = Field(ge=0.0, le=1.0)
    object_grounding: float = Field(ge=0.0, le=1.0)
    evidence_actionability: float = Field(ge=0.0, le=1.0)
    coverage_gain: float = Field(ge=0.0, le=1.0)
    risk_priority: float = Field(ge=0.0, le=1.0)
    downstream_evidence_hit: float = Field(ge=0.0, le=1.0)
    total_reward: float


class VerificationFlags(BaseModel):
    unsupported_claim: bool = False
    false_confident: bool = False
    has_valid_schema: bool = False


class AuditVerificationResult(BaseModel):
    sample_id: str
    prediction: AuditDecisionOutput
    gold_output: AuditDecisionOutput
    breakdown: RewardBreakdown
    flags: VerificationFlags
    violations: List[str] = Field(default_factory=list)


class AuditItemVerificationResult(BaseModel):
    sample_id: str
    prediction: AuditItemGenerationOutput
    gold_output: AuditItemGenerationOutput
    breakdown: AuditItemRewardBreakdown
    violations: List[str] = Field(default_factory=list)


class PreferenceCandidate(BaseModel):
    text: str
    structured_output: Dict[str, Any]
    reward: Dict[str, Any]
    violations: List[str] = Field(default_factory=list)


class PreferenceRecord(BaseModel):
    sample_id: str
    prompt: str
    inputs: Dict[str, Any] = Field(default_factory=dict)
    chosen: PreferenceCandidate
    rejected: PreferenceCandidate
    metadata: Dict[str, Any] = Field(default_factory=dict)


class TrainingDefaults(BaseModel):
    base_model: str = "Qwen/Qwen2.5-14B-Instruct"
    base_vlm: str = "Qwen/Qwen2.5-VL-7B-Instruct"
    peft: Literal["lora", "qlora"] = "qlora"
    retrieval_strategy: str = "dense retrieval + rerank + structured trace"
    training_stages: List[str] = Field(default_factory=lambda: ["SFT", "DPO", "GRPO"])


class RewardWeights(BaseModel):
    format: float = 0.15
    clause_grounding: float = 0.20
    evidence_grounding: float = 0.25
    topology_consistency: float = 0.15
    verdict: float = 0.15
    abstain_calibration: float = 0.10


class AuditItemRewardWeights(BaseModel):
    format_validity: float = 0.10
    clause_grounding: float = 0.20
    object_grounding: float = 0.15
    evidence_actionability: float = 0.20
    coverage_gain: float = 0.15
    risk_priority: float = 0.10
    downstream_evidence_hit: float = 0.10


class TrainingBundle(BaseModel):
    project_title: str
    summary: str
    task_datasets: Dict[str, List[Dict[str, Any]]] = Field(default_factory=dict)
    source_artifacts: Dict[str, Any] = Field(default_factory=dict)
    defaults: TrainingDefaults = Field(default_factory=TrainingDefaults)
    reward_weights: RewardWeights = Field(default_factory=RewardWeights)
    audit_item_reward_weights: AuditItemRewardWeights = Field(default_factory=AuditItemRewardWeights)
    notes: List[str] = Field(default_factory=list)
