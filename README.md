# 面向工程 PDF / P&ID 合规审查的统一工作台

## 项目定位
这个版本将仓库收敛为一个以 `审查项生成与调度` 为核心的统一项目，三条主线并重：

- `RAG`：召回和重排法规条款，输出可追溯的 `RetrievalTrace`
- `SFT 微调`：让文本 LLM 稳定生成结构化、可执行的 `AuditItem`
- `DPO / GRPO 后训练`：继续优化条款 grounding、对象 grounding、证据可执行性和下游 evidence hit

核心链路固定为：

`RAG -> 审查项生成 -> 证据定位 -> 最终判断`

## 当前目录结构
```text
.
├── app.py
├── README.md
├── requirements.txt
├── docs/
│   └── reference/
├── examples/
├── posttrain/
├── rag/
├── scripts/
├── standards/
├── tests/
└── train/
```

目录职责如下：

- `app.py`
  Streamlit 主入口，展示统一工作台的 6 个 tab
- `rag/`
  法规切分、索引、检索、重排和 trace 输出
- `posttrain/`
  schema、bundle 构建、reward verifier、benchmark
- `train/`
  `SFT / DPO / GRPO` 训练与离线评测脚本
- `scripts/`
  demo bundle 和项目 bundle 导出脚本
- `standards/`
  法规 markdown 语料
- `docs/reference/`
  专利、流程图和历史参考材料
- `examples/`
  示例 PDF 与图片资产

## 审查项生成的理论定义
一个高质量审查项必须同时满足：

- 条款真实存在并来自 RAG trace
- 审查对象存在于项目上下文或图纸拓扑中
- 审查问题能映射到明确证据类型
- 同一对象下不重复
- 可被 VLM 或规则执行层验证

因此，审查项生成不是“写 checklist”，而是把法规约束转成可执行、可调度、可评测的中间任务。

## 训练流程
- `rag/` 负责 grounded clause retrieval
- `posttrain/` 负责训练样本构造和 reward 拆解
- `train/` 提供 `SFT / DPO / GRPO` 的可运行入口

默认训练目标：

- 文本 LLM：审查项生成与后训练
- VLM：证据定位与核验，不纳入本版训练主线

## 快速启动
Python 版本要求：

- 文本训练主线要求 `Python 3.10+`
- 推荐直接使用 `Python 3.10` 或 `Python 3.11`
- 不建议在 `conda base` 的 `Python 3.8` 环境里运行

安装依赖：

```bash
pip install -r requirements.txt
```

如果你当前只是想体验文本侧 `SFT -> DPO -> GRPO`，优先安装训练专用依赖：

```bash
pip install -r requirements-train.txt
```

说明：

- [requirements.txt](/home/booker/AIreviewer/requirements.txt) 是完整项目依赖，包含 `chromadb / paddleocr / streamlit` 等
- [requirements-train.txt](/home/booker/AIreviewer/requirements-train.txt) 是训练机最小依赖，不包含 UI、OCR、RAG 索引等可选模块

启动工作台：

```bash
streamlit run app.py
```

导出内置 demo bundle：

```bash
python scripts/build_demo_bundle.py --output-dir outputs/demo_bundle
```

导出用于训练流程体验的合成 bundle：

```bash
python scripts/build_synthetic_bundle.py \
  --output-dir outputs/synthetic_bundle \
  --num-projects 128 \
  --seed 42
```

导出项目训练 bundle：

```bash
python scripts/build_project_bundle.py --output-dir outputs/project_bundle
```

一键运行文本后训练流水线：

```bash
python scripts/run_text_posttrain.py --output-root outputs/text_posttrain --dry-run
```

真实训练时移除 `--dry-run`，并按需要覆盖模型与训练参数：

```bash
python scripts/run_text_posttrain.py \
  --output-root outputs/text_posttrain \
  --bundle-type synthetic \
  --num-projects 128 \
  --model-name-or-path Qwen/Qwen2.5-14B-Instruct \
  --peft qlora \
  --batch-size 1 \
  --gradient-accumulation-steps 8 \
  --max-steps 200 \
  --report-to tensorboard \
  --run-name audit-posttrain
```

如果要用多卡：

```bash
python scripts/run_text_posttrain.py \
  --output-root outputs/text_posttrain \
  --launcher accelerate \
  --num-processes 7 \
  --bundle-type synthetic \
  --num-projects 256 \
  --model-name-or-path Qwen/Qwen2.5-14B-Instruct \
  --peft qlora \
  --report-to tensorboard \
  --run-name audit-posttrain
```

分阶段体验训练时，建议按下面的顺序分别运行：

```bash
python scripts/build_synthetic_bundle.py --output-dir outputs/synthetic_bundle --num-projects 128 --seed 42
accelerate launch --num_processes 7 train/sft_train.py --bundle outputs/synthetic_bundle/bundle.json --output-dir outputs/sft_stage --model-name-or-path Qwen/Qwen2.5-7B-Instruct --peft qlora --batch-size 1 --gradient-accumulation-steps 8 --max-steps 30 --report-to tensorboard --run-name audit-sft
accelerate launch --num_processes 7 train/dpo_train.py --bundle outputs/synthetic_bundle/bundle.json --output-dir outputs/dpo_stage --model-name-or-path outputs/sft_stage --peft qlora --batch-size 1 --gradient-accumulation-steps 8 --max-steps 30 --max-prompt-length 1536 --report-to tensorboard --run-name audit-dpo
accelerate launch --num_processes 7 train/grpo_train.py --bundle outputs/synthetic_bundle/bundle.json --output-dir outputs/grpo_stage --model-name-or-path outputs/dpo_stage --peft qlora --batch-size 1 --gradient-accumulation-steps 8 --max-steps 20 --max-prompt-length 1536 --max-completion-length 256 --num-generations 2 --report-to tensorboard --run-name audit-grpo
```

## 训练可视化
训练脚本支持 `TensorBoard` 和 `W&B` 两类可视化：

- `--report-to tensorboard`
  将 Trainer 指标写到 `output_dir/logs/`
- `--report-to wandb`
  将 Trainer 指标和 GRPO reward 聚合指标写到 W&B
- `--report-to tensorboard,wandb`
  同时启用两者

如果使用 `W&B`，可选参数如下：

```bash
--wandb-project ai-reviewer-posttrain
--wandb-entity your-team
--run-name audit-grpo
```

启动 TensorBoard：

```bash
tensorboard --logdir outputs
```

## 同步到训练机
推荐做法是：

- 代码用 `git` 管版本
- 当前工作区快速同步用 `rsync`
- `bundle / checkpoint / logs` 在训练机上生成或单独回传

仓库已经附带同步脚本：

```bash
bash scripts/sync_to_server.sh user@your-server:/path/to/AIreviewer
```

先看会同步什么，可以加 `--dry-run`：

```bash
bash scripts/sync_to_server.sh user@your-server:/path/to/AIreviewer --dry-run
```

如果你明确希望远端和本地保持完全一致，再加 `--delete`：

```bash
bash scripts/sync_to_server.sh user@your-server:/path/to/AIreviewer --delete
```

这个脚本默认不会同步以下内容：

- `.git`
- `outputs/`
- `wandb/`
- `local_models/`
- `__pycache__/`
- 常见 checkpoint 和日志文件

第一次上训练机后，建议执行：

```bash
pip install -r requirements.txt
python scripts/build_synthetic_bundle.py --output-dir outputs/synthetic_bundle --num-projects 128 --seed 42
```

## GRPO Reward Logging
`GRPO` 除了 Trainer 自带日志，还会额外输出细粒度 reward 明细：

- 默认位置：
  `outputs/grpo_stage/reward_metrics.rank0.jsonl`
- 多卡时每个 rank 各写一份：
  `reward_metrics.rank{rank}.jsonl`
- 可通过 `--reward-log-path` 覆盖默认路径

每条 `reward_sample` 日志会记录：

- `sample_id`
- `total_reward`
- `format_validity / clause_grounding / object_grounding / evidence_actionability / coverage_gain / risk_priority / downstream_evidence_hit`
- `violations`
- `predicted_item_count`
- `completion_chars`
- `completion_preview`

每个 reward batch 还会额外写一条 `reward_batch` 聚合日志，并同步到 TensorBoard / W&B，便于追踪：

- `reward/total_mean`
- `reward/clause_grounding_mean`
- `reward/object_grounding_mean`
- `reward/evidence_actionability_mean`
- `reward/coverage_gain_mean`
- `reward/risk_priority_mean`
- `reward/downstream_evidence_hit_mean`
- `violations/*_rate`

训练脚本 dry-run：

```bash
python train/sft_train.py --bundle outputs/demo_bundle/bundle.json --dry-run
python train/dpo_train.py --bundle outputs/demo_bundle/bundle.json --dry-run
python train/grpo_train.py --bundle outputs/demo_bundle/bundle.json --dry-run
python train/eval.py --bundle outputs/demo_bundle/bundle.json --dry-run
```

阶段串联关系如下：

- `SFT` 默认从 `--model-name-or-path` 指定的基座模型启动
- `DPO` 默认从 `outputs/text_posttrain/sft` 接着训
- `GRPO` 默认从 `outputs/text_posttrain/dpo` 接着训

如果使用 `qlora`，需要确保环境中已安装 `bitsandbytes / peft / trl / datasets / accelerate`。

## Benchmark
工作台默认比较：

- `base LLM`
- `base LLM + RAG`
- `SFT`
- `SFT + DPO`
- `SFT + DPO + GRPO`

主指标分两层：

- 审查项主指标：
  `clause_recall_at_k`
  `audit_item_clause_accuracy`
  `audit_item_object_accuracy`
  `audit_item_dedup_rate`
  `audit_item_actionability_rate`
  `coverage_rate`
  `downstream_evidence_hit_rate`
- 最终审查指标：
  `field_f1`
  `grounding_f1`
  `verdict_accuracy`
  `unsupported_claim_rate`

## 当前实现边界
- 这是一个统一工作台和训练骨架，不是完整生产产线
- `train/*.py --dry-run` 可在不装齐训练依赖时验证数据链路
- 真实训练默认针对文本 LLM，不包含 VLM 微调
- RAG 当前固定采用“向量检索 + 重排”，不包含 GraphRAG / Neo4j
