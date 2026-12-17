# 阶段 0：环境与配置冻结报告

- 日期：2026-12-17
- 状态：完成，配置已冻结
- 冻结配置：`configs/phase0.json`
- 评测配置：`configs/evaluation.json`

## 模型与硬件

- 模型：`/nas_data/models/Qwen/Qwen3.5-9B`
- 架构：`Qwen3_5ForConditionalGeneration`，多模态模型；主实验使用文本模式并跳过视觉编码器。
- 权重总字节数：19,306,216,416 bytes。
- 本地 revision 标记：`master`；实际复现以完整文件 SHA256 为准。
- 模型、tokenizer 和 chat template 哈希：`environment/model_sha256.txt`。
- GPU：4 张 NVIDIA A100 80GB PCIe；物理 0、1 号卡被其他 vLLM 任务占用，物理 2、3 号卡空闲。
- 主实验：物理 2、3 号卡，单卡 TP=1。

![初始 GPU 占用](stage0_environment_gpu.svg)

## 冻结环境

| 环境 | 用途 | 关键版本 |
|---|---|---|
| `/home/zhouk/qwen-quant/.venv` | 推理、精度评测、数据处理 | Python 3.12.15；vLLM 0.29.0；Transformers 5.27.0；PyTorch 2.13.0+cu130；lm-eval 0.4.13 |
| `/home/zhouk/qwen-quant/.venv-ptq` | PTQ | Python 3.12.15；LLM Compressor 0.15.0；Transformers 5.21.0；PyTorch 2.13.0+cu130；compressed-tensors 0.20.1 |

两个环境均位于项目内并通过 uv 创建。分离原因是 vLLM 0.29.0 固定 `compressed-tensors==0.17.0`，LLM Compressor 0.15.0 固定 `0.20.1`，无法在同一环境解析。

完整依赖：

- `environment/inference-requirements.txt`
- `environment/ptq-requirements.txt`
- `environment/nvidia-smi.txt`
- `environment/kernel.txt`

CUDA 验证：A100 计算能力 8.0，支持 BF16；PyTorch CUDA Runtime 为 13.0。系统 NVCC 为 12.4，项目 NVCC 为 13.5。首次 BF16 启动因系统 NVCC 不支持 FlashInfer 参数而失败；第二次预编译又发现 NVCC 13.5 与 Runtime 13.0 头文件不匹配。最终固定 `VLLM_USE_FLASHINFER_SAMPLER=0`，贪心实验不依赖该采样 JIT。原始失败日志均保留：

- `logs/bf16_vllm_gpu2.log`
- `logs/flashinfer_sampling_build.log`

## 量化范围

`configs/layer_manifest.json` 保存精确到张量名的清单：

- 待量化语言模型 Linear 权重：248 个。
- 跳过权重：527 个。
- 待量化部分：96 个 MLP 投影、32 个全注意力投影、120 个 Gated DeltaNet 投影。
- 跳过部分：视觉编码器、Embedding、LM Head、Norm、KV Cache、GDN/Mamba 状态和 MTP。

Q1～Q5 统一使用 GPTQ；W4 权重 group-size=128，W8 权重 per-channel；激活按矩阵使用 per-token dynamic INT8/INT4。T1 单独实现并说明算法差异。

## 校准与评测口径

- 校准集：512×2048 tokens，中文 154、英文 154、数学 102、代码 102。
- 主种子：42；分域种子：4201～4204；全局 shuffle：42。
- 使用同一 chat template，`enable_thinking=true`，不使用 PAD。
- 校准数据源及 commit 已固定在 `src/qwen_quant/calibration.py`。
- 评测任务均已在 lm-eval 0.4.13 注册表中验证；MATH-500 使用任务名 `minerva_math500`。
- 公开评测数据集 commit 和 RULER 生成器版本已固定在 `configs/evaluation.json`。
- 主评测使用贪心解码；业务测试集尚未提供，状态为 `not_provided`。

## 监测与产物

- 系统资源监测器：`src/qwen_quant/monitor.py`；GPTQ 逐层监测：`gptq_monitor.py`；配对 block/logits 诊断：`paired_diagnostics.py`。
- 逐层 JSONL 包含配置、scale 健康度、权重误差、激活分位数、Hessian、耗时和显存；Top 5 异常层另存分布数据。
- 已用真实 `nvidia-smi` 采样验证，样本：`logs/monitor_smoke.jsonl`。
- 每 5 秒记录 GPU 显存、利用率、功耗、温度、SM 时钟，以及主机内存、负载和磁盘空间。
- 大型 checkpoint、校准数据和原始评测结果保存到 `/nas_data/zhouk/qwen-quant`。
- 每阶段报告保存到 `stage_report/`，失败日志不覆盖。

## 验收结论

阶段 0 的配置可以明确回答模型、版本、量化层、参数、数据、解码方式、GPU 和监测口径，满足进入阶段 1 的条件。阶段 1 的 BF16 固定 prompt 首轮发现输出预算不足，已统一提高预算并保留首轮截断结果；该问题属于阶段 1 的基线修正，不影响环境冻结。
