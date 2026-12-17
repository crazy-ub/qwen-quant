# Qwen3.5-9B PTQ 量化过程检测指南

- 适用实验：W8A8、W4A16、W4A8、W4A4、W8A4、Ternary-A16
- 检测目标：确认量化配置正确，定位异常层，解释精度变化，区分压缩收益与真实加速
- 配套文档：《Qwen3.5-9B_PTQ量化实验完整方案.md》《Qwen3.5-9B_PTQ量化实验执行流程.md》

## 1. 检测原则

PTQ 通常没有持续的训练 loss，检测重点应放在量化参数、权重误差、激活范围、输出漂移和资源占用上。

从冻结校准集中固定选取 8～16 条作为监控子集，并准备约 20 条固定 prompt。BF16 与量化模型必须使用相同样本、层名和输入顺序。所有监控均在 `no_grad()` 下运行，不保留完整激活或计算图。

## 2. 必检指标

| 类别 | 核心指标 | 主要用途 |
|---|---|---|
| 配置与覆盖率 | 层名、层类型、W/A 位宽、group-size、量化／跳过状态、权重与 scale 形状 | 确认实际量化范围符合配置 |
| 参数健康度 | scale 最小值／最大值、NaN／Inf、非正 scale、zero-point、全零 group | 发现数值和序列化错误 |
| 权重误差 | Relative L2、Cosine、RMSE；可选 SQNR | 衡量原权重与反量化权重的差异 |
| 激活分布 | absmax、std、P99／P99.9／P99.99、clip ratio、saturation ratio | 分析 A4／A8 的离群值和截断风险 |
| 输出漂移 | 层／block 输出 Relative L2 与 Cosine、logits KL、top-1 token 一致率 | 定位误差放大位置 |
| 模型级检查 | 监控子集 PPL、固定 prompt、输出长度、乱码／重复／空回答 | 发现整体功能异常 |
| 过程与资源 | 当前层、单层耗时、GPU allocated／peak memory、CPU 内存、异常日志 | 定位卡顿、显存突增和失败位置 |
| 存储与计算 | 磁盘大小、storage dtype、compute dtype、kernel 类型 | 区分真实压缩、模拟量化与真实低比特计算 |

权重误差计算：

```text
Relative L2 = ||W - W_dequant||₂ / (||W||₂ + ε)
Cosine      = <W, W_dequant> / (||W||₂ ||W_dequant||₂ + ε)
```

Relative L2 越低越好，Cosine 越接近 1 越好。权重误差大不等于该层一定是精度问题根因，还需结合激活分布和输出漂移判断。

## 3. 特殊配置补充项

- GPTQ 类：记录 Hessian 对角线统计、damping、求逆／Cholesky 失败及层重建误差。
- AWQ／SmoothQuant 类：记录 salience、smoothing scale 及平滑前后的分布变化。
- Ternary-A16：记录零／正／负值比例、group scale、打包方式、理论大小与实际大小。
- 动态激活量化：仍记录固定监控子集上的激活范围，用于解释不同配置的精度差异。

## 4. 检测顺序

### 4.1 建立 BF16 对照

保存以下内容：

- 各层权重统计及抽样直方图。
- 各层输入激活范围和分位数。
- 各 block 输出、最终 logits 和固定 prompt 输出。
- 监控子集 PPL、模型大小和常驻显存。

### 4.2 逐层轻量检测

量化每一层时记录：

```text
配置与覆盖率 → scale 健康度 → 权重误差 → 单层耗时与显存 → 异常状态
```

所有层均记录上述轻量指标，完整直方图只保留给异常层，避免监控开销过大。

### 4.3 逐 block 配对检测

每完成一个 block，在监控子集上比较 BF16 与量化模型：

- 输入激活分布。
- block 输出 Relative L2 和 Cosine。
- 最终 logits KL 和 top-1 token 一致率。

不必每层都计算 PPL；可按 block 或每若干层检查一次，观察误差是否突然放大。

### 4.4 异常层复核

对权重误差、激活 absmax 或输出漂移排名靠前的层补充：

- 原权重与反量化权重直方图。
- 激活尾部分布及 group scale 热力图。
- 单层量化／跳过量化对照。

单层回退仅用于诊断，不纳入统一 PTQ 主结果。

### 4.5 保存与重载检查

重新加载 checkpoint 后复测固定 prompt、小型 PPL、量化参数和磁盘大小。保存前正常而重载后异常时，优先检查序列化与加载逻辑。

## 5. 告警规则

### 直接失败

- 权重或 scale 出现 NaN／Inf，scale 非正。
- 权重、scale 或 group 数量形状不匹配。
- 量化层覆盖率与配置不符。
- checkpoint 无法重载，或重载后量化参数发生变化。

### 重点排查

- 固定 prompt 出现乱码、语义崩溃或异常重复。
- 监控子集 PPL 相对 BF16 异常飙升。
- 某一 block 后输出漂移突然增大。
- 某些层的权重误差、激活 absmax 或 scale 明显偏离同组其他层。
- logits top-1 一致率显著低于同批其他配置。

不同位宽不宜共用统一的权重误差阈值。优先在同一配置内部用中位数和 MAD 找出离群层，再结合输出漂移判断。告警用于暂停和排查，不替代最终精度评测。

## 6. 核心可视化

第一版保留四类图即可：

| 图表 | 横轴／展示方式 | 纵轴 | 用途 |
|---|---|---|---|
| 逐层误差热力图 | 指标类型 | 模型层 | 定位权重或输出误差集中区域 |
| 异常层 Top 20 | 指标值 | 层名 | 找出权重误差、激活 absmax、scale 异常层 |
| block 漂移曲线 | 已量化 block 数 | 输出漂移、logits KL、小型 PPL | 定位误差开始放大的 block |
| 过程资源曲线 | layer index | 单层耗时、GPU allocated／peak memory | 发现耗时和显存突增 |

对 Top 5 异常层额外生成：

- 原权重／反量化权重叠加直方图。
- 激活绝对值直方图，纵轴使用 log。
- group scale 分布或热力图。

多种子复核时增加“种子—指标”箱线图；最终报告再使用“模型大小—精度”和“吞吐—精度”散点图。

## 7. 日志与图表产物

逐层指标使用 JSONL，每行一层：

```json
{
  "run_id": "w4a8_seed42",
  "layer_idx": 12,
  "layer_name": "model.layers.12.mlp.down_proj",
  "w_bits": 4,
  "a_bits": 8,
  "group_size": 128,
  "weight_relative_l2": null,
  "weight_cosine": null,
  "input_absmax": null,
  "input_abs_p999": null,
  "output_relative_l2": null,
  "scale_min": null,
  "scale_max": null,
  "elapsed_seconds": null,
  "gpu_peak_mb": null,
  "status": "ok"
}
```

`null` 表示待填写，不能用 0 代替缺失值。建议目录：

```text
monitoring/
├── layers.jsonl       # 逐层指标
├── blocks.jsonl       # block输出漂移
├── probes.jsonl       # PPL、logits、固定prompt
├── histograms/        # 异常层分布数据
└── figures/           # 可视化图表
```

## 8. 最小落地版本

先实现以下五项：

1. 每层记录配置、scale 健康度、权重 Relative L2、耗时和峰值显存。
2. 每个 block 记录输出 Relative L2、Cosine 和 logits top-1 一致率。
3. 每组量化后记录小型 PPL、固定 prompt 和重载结果。
4. 自动生成误差热力图、异常层 Top 20、block 漂移曲线和资源曲线。
5. 只对 Top 5 异常层保存权重与激活直方图。

诊断运行开启 hook 和分布采样；正式性能测试关闭全部监控，避免影响时延、吞吐和显存结果。
