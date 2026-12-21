# Qwen3.5-9B PTQ 实验暂停与续跑 Checkpoint

- 暂停时间：2026-12-21 15:07 CST
- 项目目录：`/home/zhouk/qwen-quant`
- Git 分支：`test`
- 远端：`git@github.com:crazy-ub/qwen-quant.git`
- 当前阶段：阶段 1 BF16 基线评测，**已暂停**
- 当前没有本项目 tmux 会话或后台计算任务，不要自动启动新任务，直到用户明确要求续跑。
- 下次开始：先读本文件，再读 `AGENTS.md` 和 `docs/` 三份文档；检查 `git status`、tmux 和 GPU2 后从“续跑清单”继续。

## 1. 当前环境与存储

- 模型：`/nas_data/models/Qwen/Qwen3.5-9B`
- 模型架构：`Qwen3_5ForConditionalGeneration`，文本评测使用 `language_model_only=true`。
- 推理环境：项目内 `.venv`，vLLM 0.29.0、Transformers 5.27.0、PyTorch 2.13.0+cu130、lm-eval 0.4.13。
- PTQ 环境：项目内 `.venv-ptq`，LLM Compressor 0.15.0、Transformers 5.21.0、compressed-tensors 0.20.1。
- 完整环境：`environment/inference-requirements.txt`、`environment/ptq-requirements.txt`。
- 模型及 tokenizer 哈希：`environment/model_sha256.txt`。
- 已下载评测数据哈希：`environment/eval_data_sha256.txt`。
- 大型数据、原始结果和后续 checkpoint 统一放 `/nas_data/zhouk/qwen-quant`。
- 只使用物理 2 号卡；不要使用物理 3 号卡。
- 暂停时 GPU2 被其他进程占用约 18GB，GPU3 空闲。续跑前必须重新检查。

## 2. 已完成结果

| 项目 | 状态 | 结果/说明 | 主要产物 |
|---|---|---|---|
| 阶段 0 环境冻结 | 完成 | 配置、版本、哈希和层清单已冻结 | `stage_report/stage0.md`、`configs/phase0.json` |
| 六类固定 prompt | 完成 | 中文、英文、数学、代码、长文本、JSON；失败 0、截断 0、空回答 0 | NAS `evaluation/accuracy_raw/bf16_fixed_prompts_run2.json` |
| WikiText2 完整测试集 | 完成 | word PPL **9.6059** | NAS `evaluation/accuracy_raw/bf16_wikitext_full` |
| C4 固定子集 | 完成 | validation 第 0 分片前 1024 条；word PPL **24.7503** | NAS `evaluation/accuracy_raw/bf16_c4_1024` |
| C-Eval | 完成 | 52 学科；acc/acc_norm **78.45%** | NAS `evaluation/accuracy_raw/bf16_ceval_full` |
| GSM8K | 完成，需分析 | strict-match **61.71%**；flexible-extract **42.00%** | NAS `evaluation/accuracy_raw/bf16_gsm8k_full_run2` |
| MATH-500 | 完成 | math_verify **38.40%**；exact_match **16.80%** | NAS `evaluation/accuracy_raw/bf16_math500_full_run2` |
| IFEval | 完成 | prompt strict **26.06%**；prompt loose **26.80%**；instruction strict **40.41%**；instruction loose **40.77%** | NAS `evaluation/accuracy_raw/bf16_ifeval_full_run5` |
| MMLU-Pro | 首轮完成但基线异常 | chat+thinking 12.43%；chat+非思考 13.28%；无 chat template 对照 40.62%（128 条） | NAS `evaluation/accuracy_raw/bf16_mmlu_pro_*` |
| CMMLU | 未完成 | 数据修复后重跑仍在模型初始化时因显存不足退出，没有有效分数 | `logs/bf16_cmmlu_full_run2.log` |

注意：GSM8K 两种提取器差异较大；MMLU-Pro 的 few-shot 对话格式是主要异常来源。正式 loglikelihood 基线后续不使用 chat template。当前分数均为 BF16 原始评测结果，不是量化结果。

## 3. 数据与校准状态

已下载并绑定固定 revision 的评测数据：

- WikiText2、C4、MMLU-Pro、C-Eval、CMMLU、GSM8K、MATH-500、HumanEval、MBPP、IFEval。
- 固定任务配置位于 `configs/lm_eval_frozen/`；本地路径已写入对应 YAML。
- CMMLU 67 个学科已显式声明 CSV 字段类型，全部 11582 条测试样本已验证可加载。

校准集状态：

- 正式 512×2048 tokens 校准集尚未生成。
- 代码域使用 ModelScope `AI-ModelScope/starcoderdata`，revision `5c1ad710131b19be86884837b03d3bca390df768`。
- Python 第 0 分片 SHA256 已验证为 `407cf6628d01fe2da72ac301d669fc99a75b223a1defe71a48ab583dcb047c70`。
- 只有代码小样本实际保存到 `/nas_data/zhouk/qwen-quant/calibration_code_smoke/seed42/`，长度 2048 tokens。
- 中文、英文、数学小样本曾在运行中生成，但代码域失败导致整组没有写盘；续跑时应重新生成统一四域小样本。

## 4. 量化与监测现状

**正式 PTQ 尚未启动，没有任何量化 checkpoint。** `/nas_data/zhouk/qwen-quant/checkpoints` 和正式 `monitoring` 产物尚未形成。

已实现代码：

- `src/qwen_quant/ptq.py`：Q1～Q5 统一 GPTQ 配置和运行入口。
- `src/qwen_quant/gptq_monitor.py`：逐层配置、scale 健康度、权重 Relative L2/Cosine、激活分位数、Hessian、耗时和显存记录。
- `src/qwen_quant/paired_diagnostics.py`：BF16/量化模型 block、logits 和激活配对诊断。
- `src/qwen_quant/checkpoint_audit.py`：保存后覆盖率、dtype、scale/zero-point 和数值检查。
- `src/qwen_quant/monitor.py`：GPU/主机资源采样。
- `src/qwen_quant/reporting.py`：SVG 图表生成。

已有监测图位于 `stage_report/stage1_*.svg`，原始资源样本位于 `logs/*monitor.jsonl`。

量化监测“停止”的实际原因是：正式量化从未启动；已有资源监测器随对应基线任务完成或失败而结束。CMMLU 的最新监测器已在本次暂停时停止。没有后台自动监测 cron。

## 5. 失败与修复记录

保留所有原始日志，主要包括：

- FlashInfer 系统 NVCC 12.4 不支持参数；项目 NVCC 13.5 与 Runtime 13.0 头文件不匹配。最终所有组固定 `VLLM_USE_FLASHINFER_SAMPLER=0`。
- lm-eval 固定数据字段应使用 `dataset_kwargs.revision`，部分任务随后改为本地文件输入。
- 校准替换字符过滤错误导致全文本过滤，已修复。
- `bigcode/the-stack-smol` 无访问权限，代码校准源切换为 StarCoder 固定分片。
- MATH-500 缺少 math 依赖，已安装 `math-verify` 和 `antlr4-python3-runtime==4.11.0`。
- IFEval 缺少 `langdetect`、临时显存不足、缺少 NLTK `punkt_tab`，均已处理，最终 run5 成功。
- CMMLU CSV 类型推断失败已修复；run2 随后因 GPU2 可用显存 58.98GiB 小于 vLLM 目标 67.36GiB 而在初始化时退出。

## 6. 续跑清单

按以下顺序继续，不重复已完成项目：

1. 检查 GPU2 空闲且没有其他进程；确认 Git、tmux 和 NAS 产物可读取。
2. 重跑 CMMLU，成功后保存结果、监测图并更新 `AGENTS.md`。`configs/cmmlu_raw.yaml` 的输出已预设为 run3：

   ```bash
   tmux new-session -d -s qwen-quant-bf16-cmmlu-run3 'cd /home/zhouk/qwen-quant && HF_HOME=/nas_data/zhouk/qwen-quant/hf_cache HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=2 VLLM_USE_FLASHINFER_SAMPLER=0 PYTHONHASHSEED=42 CUBLAS_WORKSPACE_CONFIG=:4096:8 uv run lm-eval run --config configs/cmmlu_raw.yaml > logs/bf16_cmmlu_full_run3.log 2>&1'
   ```

   同时启动 GPU2 资源监测，使用新文件 `logs/bf16_cmmlu_full_run3_monitor.jsonl`。
3. 用无 chat template 的口径运行完整 MMLU-Pro，替换当前异常基线。
4. 运行 HumanEval、MBPP；保存 Pass@1、可执行率和原始输出。
5. 运行 RULER 或固定长文检索任务；先固定 RULER 外部 QA 数据和生成参数。
6. 完成 BF16 性能冒烟、常驻/峰值显存记录，生成 `stage_report/stage1.md`。
7. 阶段 2：生成统一四域小样本及正式 512×2048 tokens 校准集，完成去重、评测集重叠检查、manifest 和哈希，输出阶段报告。
8. 阶段 3：按 Q1、Q2、Q3、Q4、Q5、T1 顺序做 8～16 条小样本 PTQ；执行量化—保存—重载—推理，开启逐层监测和配对诊断，输出阶段报告。
9. 阶段 4～5：正式全量 PTQ、统一精度评测。
10. 阶段 6～8：Q1/Q3/Q4/T1 多种子复核、独占 GPU2 性能测试、消融和最终报告。

每个完成部分都更新 `AGENTS.md`，提交并 SSH push 到 `test`；长任务用 tmux，大文件放 NAS。正式性能测试关闭诊断 hook 和额外监测，避免影响结果。

## 7. Git 与工作区注意事项

- 本 checkpoint 创建前最近提交为 `ffbb02c`。
- 工作区已有 README、dashboard 相关未提交改动：`README.md`、`src/qwen_quant/reporting.py`、`src/qwen_quant/dashboard.py`、`src/qwen_quant/dashboard.html`。这些内容在本次暂停前已存在，续跑时先确认用途，不要覆盖或随意提交。
- 暂停提交完成后，以 `git log -1` 和远端 `test` 分支为准确状态。
