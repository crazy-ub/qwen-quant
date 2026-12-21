# AGENTS.md

> 续跑入口：先阅读根目录 `CHECKPOINT.md`。项目当前处于暂停状态；未经用户明确要求，不要启动新的计算任务。

## 项目定位

本项目用于 Qwen3.5-9B 的训练后量化（PTQ）实验，目标是在统一模型版本、校准数据、量化流程、评测口径和硬件环境下，比较 BF16 基线与 INT4、INT8、三元权重配置的模型大小、精度、推理性能和稳定性。

当前项目**暂停于阶段 1 BF16 基线评测**：

- `docs/` 中的三份文档是实验设计、执行和检测依据。
- `baseline.py` 实现固定 prompt 基线，`calibration.py` 实现校准集生成，`ptq.py` 和 `gptq_monitor.py` 实现带逐层监测的 GPTQ，`paired_diagnostics.py` 实现 BF16/量化模型配对诊断；主 CLI 仍是占位函数。
- 模型路径、文件哈希、推理与 PTQ 工具版本已写入 `configs/phase0.json`，环境验证完成后才能将状态改为冻结。
- 不要根据方案中的目标值或理论值编造实验结果；尚未测量的结果统一标记为“未测试”，不支持的能力标记为“不支持”。

## 当前执行状态

- 阶段 0 已完成，报告为 `stage_report/stage0.md`。
- 阶段 1 正在进行：固定 prompt 和完整 WikiText2 已完成；完整 WikiText2 word PPL 为 9.6059。C-Eval 完整 52 学科已完成，acc/acc_norm 均为 78.45%。CMMLU 的 CSV 字段问题已修复，但 run2 因显存不足退出，没有有效分数；当前任务已停止，项目暂停，续跑入口为 `CHECKPOINT.md`。
- GSM8K 已完成：strict-match 61.71%，flexible-extract 42.00%；解析差异待分析。
- MMLU-Pro 首轮 acc 12.43%，非思考对照 13.28%，无 chat template 对照 40.62%；few-shot 对话格式是主要异常来源，完整 loglikelihood 基线后续不使用 chat template。C4 固定 1024 条子集已完成，word PPL 为 24.7503。
- 正式校准集尚未生成。代码域使用 ModelScope `AI-ModelScope/starcoderdata` 固定 revision，分片 SHA256 已验证，代码小样本已落盘；中文、英文、数学小样本曾生成但未落盘，续跑时统一重新生成。
- MATH-500 已完成：math_verify 38.40%，exact_match 16.80%；首次缺少 math 依赖的失败日志已保留，tmux 重跑成功。
- IFEval 第五次运行完成：prompt-level strict 26.06%，prompt-level loose 26.80%，instruction-level strict 40.41%，instruction-level loose 40.77%。历史依赖、显存和 NLTK 故障日志均已保留。当前只使用物理 2 号卡，不使用物理 3 号卡。
- Git 使用 `test` 分支，完成每个阶段或独立部分后提交并通过 SSH 推送。

本文件是持续更新的项目状态入口。每完成一个阶段、重要子任务或关键故障修复，都更新当前状态、产物路径和下一步，不要只更新阶段报告。

开始实现或实验前，先阅读：

1. `docs/Qwen3.5-9B_PTQ量化实验完整方案.md`：术语、实验矩阵、控制变量、指标及验收目标。
2. `docs/Qwen3.5-9B_PTQ量化实验执行流程.md`：阶段顺序、阶段门槛、产物、目录建议和排障流程。
3. `docs/Qwen3.5-9B_PTQ量化过程检测指南.md`：逐层、逐 block、输出、资源监测及核心图表。

这些文档内容不一致时，先指出差异并确认口径，不要静默选择其一。实现导致既定流程或约束变化时，同步更新相关文档和本文件。

## 项目结构与工具链

```text
qwen-quant/
├── docs/                       # 实验完整方案与执行流程
├── src/qwen_quant/             # Python 源码，src 布局
│   └── __init__.py             # 当前 CLI 入口
├── pyproject.toml              # 项目元数据、依赖与构建配置
├── .python-version             # Python 3.12
└── AGENTS.md
```

- 使用 Python `>=3.12`，当前 `.python-version` 固定为 `3.12`。
- 使用 `uv_build` 构建，控制台命令为 `qwen-quant`，入口是 `qwen_quant:main`。
- 推理环境固定为项目内 `.venv`，使用 vLLM `0.29.0`、Transformers `5.27.0`、PyTorch `2.13.0+cu130`；PTQ 环境为项目内 `.venv-ptq`，使用 LLM Compressor `0.15.0`、Transformers `5.21.0`。两个环境因 `compressed-tensors` 固定版本冲突而分离，均通过 uv 管理。
- 当前没有自动化测试或已选定的格式化、类型检查工具。引入新框架前确认其必要性、版本和 CUDA 兼容性，并更新依赖清单。
- 遵循现有代码的命名和结构；后续功能按校准、量化、评测、性能、结果汇总等职责拆分，避免把所有逻辑堆进入口函数。

常用命令：

```bash
uv run qwen-quant
uv run python <script-or-module>
uv build
```

`uv run qwen-quant` 当前只打印占位信息，不代表量化流程已经实现。新增功能后，应使用真实的小样本端到端运行验证“量化—保存—重载—推理”，不能只验证导入或编译。

## 核心实验口径

### 配置矩阵

| 编号 | 配置 | 主要设置 | 用途 |
|---|---|---|---|
| B0 | W16A16 | BF16／FP16，不量化 | 精度、显存和性能基线 |
| Q1 | W8A8 | INT8 per-channel 权重，INT8 per-token dynamic 激活 | 8bit 工程参照 |
| Q2 | W4A16 | INT4 group-size=128 权重，高精度激活 | 权重量化基线 |
| Q3 | W4A8 | INT4 group-size=128 权重，INT8 per-token dynamic 激活 | 核心均衡候选 |
| Q4 | W4A4 | INT4 group-size=128 权重，INT4 per-token dynamic 激活 | 激进量化压力测试 |
| Q5 | W8A4 | INT8 per-channel 权重，INT4 per-token dynamic 激活 | 隔离 A4 影响 |
| T1 | Ternary-A16 | 三元 per-group，group-size=128，高精度激活 | 极限压缩研究 |

W 指 Linear 层权重位宽，A 指 Linear 层输入激活位宽。W8A16 仅作为可选补充。

主实验默认只量化预先列入清单的 Attention、GDN、MLP 相关 Linear 层。Embedding、LM Head、Norm、KV Cache、GDN／Mamba 状态保持 FP16／BF16；多模态版本的视觉编码器也保持高精度。每个 checkpoint 必须保存已量化层和跳过层清单。

主实验不加入 QAT、蒸馏、敏感层回退、混合精度修复、KV Cache 量化或单组专属优化。这些属于后续独立消融实验，不能与主表混为同一算法条件。

### 必须保持一致的变量

- 同一模型与 tokenizer revision、chat template、思考模式和输出预算。
- 同一份已 tokenize 的校准集；各量化组不得自行重新抽样或 tokenize。
- 同一量化层清单、跳过层清单和固定量化参数。
- 同一精度评测 prompt、任务版本、贪心解码参数及最大输出长度。
- 同一性能引擎、启动参数和负载；主实验关闭投机解码、MTP、Prefix Cache 等仅部分组可用的优化。
- 精度和性能评测都读取保存后的 checkpoint，不在评测时重新量化。

中途修改实现、算法、引擎或配置时，新建运行批次并重跑所有受影响配置，不覆盖旧结果。

## 校准数据约定

主校准集为 512 条、每条 2048 tokens，共 1,048,576 tokens；主种子为 42，不使用 PAD 补齐。

| 领域 | 序列数 | 建议分域抽样种子 |
|---|---:|---:|
| 中文通用 | 154 | 4201 |
| 英文通用 | 154 | 4202 |
| 数学与推理 | 102 | 4203 |
| 代码 | 102 | 4204 |

全局 shuffle 和量化过程 seed 均为 42。长文档按固定随机规则裁剪，短文档用 EOS 拼接，forward 使用真实 attention mask。输入格式与目标部署一致。

数据处理必须包含清洗、去重、乱码过滤以及与评测集的精确／n-gram 重叠检查。保存处理后的文本、token IDs、样本顺序、manifest 和文件哈希；manifest 至少记录数据源及 revision、领域样本数、tokenizer revision、序列长度、种子、chat template 哈希、过滤统计和文件哈希。

多种子复核只针对 Q1、Q3、Q4、T1，使用 42、3407、2026。每个新种子都要完整重跑“抽样—tokenize—PTQ—保存 checkpoint—精度评测”，异常种子也进入均值和标准差，不能挑选最高分。

## 执行顺序与阶段门槛

严格按以下主线推进，每阶段通过验收后再进入下一阶段：

0. **冻结环境与配置**：确定模型、软件版本、量化范围、解码和性能口径。
1. **建立 BF16 基线**：固定 prompt、小型 PPL、完整精度、性能冒烟及显存数据；基线异常时先修复。
2. **生成并冻结校准集**：完成数据抽查、污染检查和哈希记录。
3. **小样本跑通量化链路**：取冻结校准集前 8～16 条，仅验证流程，依次尝试 Q1、Q2、Q3、Q4、Q5、T1。
4. **正式全量 PTQ**：使用 seed=42 的 512×2048 tokens 校准集，保存并重载 checkpoint，执行 sanity check。
5. **统一全量精度评测**：按 B0 基线、Q1、Q2、Q3、Q4、Q5、T1 的结果顺序汇总。
6. **关键配置多种子复核**：完成 Q1、Q3、Q4、T1 的均值与标准差。
7. **正式性能评测**：独占单卡，预热后至少 3 轮，确认真实计算路径。
8. **消融与报告**：主实验完成后再执行，生成汇总表、三张核心分析图及配置建议。

每个量化配置至少要完成一次“量化—保存—重载—推理”，并检查：

- checkpoint 可独立重载，固定 prompt 和小型 PPL 无未解释异常。
- 目标层确实量化，跳过层保持高精度。
- scale、zero-point 和权重无 NaN／Inf。
- 存储是真低比特还是 FP16 模拟量化，实际磁盘大小和量化覆盖率是多少。
- 推理使用真实低比特 kernel，还是反量化后高精度计算。

失败运行、异常输出和原始日志必须保留。工具链不支持属于支持性结论，不能直接解释为位宽精度差。

## GPU 与性能测试规则

目标硬件为 NVIDIA A100 80GB，可用物理 2、3 号卡；主实验单卡 TP=1。

```bash
export CUDA_VISIBLE_DEVICES=2  # 使用物理 2 号卡，进程内为 cuda:0
export CUDA_VISIBLE_DEVICES=3  # 使用物理 3 号卡
```

量化和精度评测可在两卡并行处理不同配置。正式性能测试只使用一张独占 GPU，另一张卡不得同时运行重任务。TP=2 仅用于独立扩展实验。

性能负载：

- S1：512 输入／512 输出，并发 1。
- S2：4096 输入／1024 输出，并发 1、8、32。
- S3：16384 输入／512 输出，并发 1、8。
- S4：2048 输入／512 输出，逐步增加并发至 SLO 边界或 OOM。

初始 SLO 为 P95 TTFT < 2s、P95 TPOT < 100ms，如需修改必须在测试前统一替换。记录 TTFT、TPOT／ITL、端到端 P50／P95、Decode 与总吞吐、常驻与峰值显存、最大并发、OOM 边界、加载时间及轮间波动。

只有真实低比特计算 kernel 才能形成“量化加速”结论。模拟量化或反量化后高精度计算标记为“仅精度评测／无原生加速路径”。

## 结果计算与解释

对分数越高越好的任务：

```text
Retention = Score_quant / Score_BF16 × 100%
```

PPL 单独报告绝对值和相对增幅，不套用保持率。业务测试集单独报告，不并入公开榜单平均分。除精度外，还要记录平均输出 token 数、截断率、空回答率、重复循环率、乱码率，以及代码可执行率、JSON 合法率等任务相关指标。

模型大小必须报告实际字节数，包括权重、scale、zero-point、必要元数据和未量化层，并计算有效权重位宽。理论纯权重大小只用于检查数量级，最终报告使用实测值。

结论必须区分：

1. 模拟量化精度。
2. 实际磁盘与显存压缩。
3. 真实部署性能。

不要仅凭低位宽推断加速，也不要把后端、kernel、输出预算或并发差异全部归因于量化位宽。最终按“稳定工程基线、综合均衡候选、极限压缩研究组、不推荐配置”分类，不以位宽或单一平均分直接排名。

## 产物与运行记录

代码、配置、环境清单、日志和报告放在项目目录。模型 checkpoint、校准数据、评测数据集和大型原始结果统一放在 `/nas_data/zhouk/qwen-quant`，其下按执行文档使用 `calibration/`、`checkpoints/`、`evaluation/` 和 `performance_raw/` 等子目录。只有产生对应实验产物时才创建目录，不要只建立空目录冒充进度。

校准文件建议命名：

```text
calibration_qwen35_seed42_n512_len2048.jsonl
calibration_qwen35_seed42_n512_len2048.tokens
calibration_qwen35_seed42_n512_len2048.manifest.json
```

每次运行使用唯一 run ID。配置、日志、原始输出、checkpoint、manifest 和哈希应能通过 run ID 关联。量化与推理任务持续记录 GPU 显存、利用率、功耗、温度和关键进程状态，保存原始监测数据及相应图表。每个阶段完成后在 `stage_report/` 输出独立报告，列明配置、命令、产物、监测结果、验收条件、异常和下一阶段结论。修复实现后创建新目录，不覆盖旧日志和 checkpoint。大模型、数据集、原始输出及其他大体积产物不要直接提交到 Git，除非项目后续明确规定了存储方式。

## Agent 工作约定

- 先确认用户要求属于文档修改、代码实现还是实际 GPU 实验；不要只凭方案文档声称实验已完成。
- 实现功能时优先提供可配置、可复现、可保存原始结果的流程，并记录软件版本、模型 revision、seed、量化层和实际计算路径。
- 涉及随机性时同时设置 Python、NumPy、PyTorch、Transformers 等实际使用的随机源；`PYTHONHASHSEED` 和 `CUBLAS_WORKSPACE_CONFIG=:4096:8` 必须在 Python 进程启动前设置。
- 修改公共实验口径时，检查对所有组的影响，并同步修改两份文档、配置和结果模板。
- 当前没有测试框架，不要虚构测试命令。新增代码至少运行适用的 `uv build`、CLI 检查和小样本端到端验证；若以后引入测试，运行项目统一测试命令并确保相关测试通过。
- 后续所有长时任务使用 tmux 后台运行，会话名使用 `qwen-quant-<run_id>`，启动前用 `tmux has-session` 检查避免重复；日志仍保存到项目 `logs/`，大型结果写 NAS。短命令继续使用 uv 前台执行。
- 每个完成部分执行 Git 提交和 SSH push；推送失败时保留本地提交并明确报告。
- 最终汇报要区分已验证事实、工具链限制和未执行项目，给出实际运行的命令与结果，不填造分数或性能数字。
