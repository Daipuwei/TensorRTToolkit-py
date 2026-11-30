# TensorRT 模型转换精度支持与硬件要求

> 记录时间：2026-11-30
> 说明：本文档梳理 FP32 / FP16 / INT8 / INT4 / BF16 / FP8 六种精度的本质、量化方式、校准要求、硬件与 TensorRT 版本要求，以及各自的正确实现路线。

---

## 一、六种精度总览

| 精度 | 本质 | 量化方式 | 需校准 | 硬件最低要求 | TensorRT 版本 | 实现方式 |
|------|------|---------|:---:|------------|-------------|---------|
| **FP32** | 32 位浮点 | 无 | 否 | 所有 GPU | 所有版本 | 默认，无特殊设置 |
| **FP16** | 16 位浮点 | 无（直接降精度） | 否 | Turing+（有快速 FP16） | 所有版本 | `BuilderFlag.FP16` |
| **INT8** | 8 位整数 | W8A8 | 是 | Turing+（Tensor Core） | 所有版本 | `BuilderFlag.INT8` + calibrator |
| **INT4** | 4 位整数 | W4A16 / W4A4 | 是 | Ampere+（W4A16 计算仍 FP16） | TensorRT-LLM / ModelOpt | 非普通 flag |
| **BF16** | 16 位浮点（bfloat16） | 无（类型重标注） | 否 | Ampere+（sm_80+） | 类型重标注（非 flag） | 改模型权重类型 |
| **FP8** | 8 位浮点（E4M3/E5M2） | W8A8 | 是 | Ada（sm_89）/ Hopper | 8.6+（flag 但需校准） | `BuilderFlag.FP8` + 校准 |

---

## 二、各精度详解

### 1. FP32（单精度浮点）

- **本质**：32 位浮点，训练/推理的基准精度。
- **量化**：无。
- **校准**：无需。
- **硬件**：所有 GPU。
- **TensorRT**：所有版本，默认精度，无特殊设置。
- **实现**：`mode='fp32'` 时什么都不设。

### 2. FP16（半精度浮点）

- **本质**：16 位浮点（1 符号 + 5 指数 + 10 尾数）。
- **量化**：无，直接把 FP32 降到 FP16。
- **校准**：无需。
- **硬件**：Turing（sm_75）起有快速 FP16 Tensor Core；更老 GPU 也能跑但无加速。
- **TensorRT**：所有版本。
- **实现**：`config.flags |= BuilderFlag.FP16`（v8+）或 `builder.fp16_mode = True`（v7），需 `builder.platform_has_fast_fp16` 判断。

### 3. INT8（8 位整数量化）

- **本质**：8 位整数，把 FP32 权重/激活量化到 int8。
- **量化**：W8A8（权重 8bit + 激活 8bit）。
- **校准**：**需要**——用 `IInt8EntropyCalibrator2` 跑校准集，生成量化 scale。
- **硬件**：Turing（sm_75）起有 INT8 Tensor Core。
- **TensorRT**：所有版本。
- **实现**：`BuilderFlag.INT8` + calibrator（本项目的 `TensorRTInt8Calibrator`）。

### 4. INT4（4 位整数量化）

- **本质**：4 位整数，极致压缩（相对 FP32 缩小 8 倍）。
- **量化**：两种主流方案——
  - **W4A16**（权重 4bit + 激活 FP16）：AWQ / GPTQ 量化，LLM 标准做法；
  - **W4A4**（权重 4bit + 激活 4bit）：更激进，需 4bit Tensor Core。
- **校准**：需要（AWQ/GPTQ 量化过程）。
- **硬件**：
  - W4A16：Ampere（sm_80+）可运行（**计算仍用 FP16**，仅权重存储 4bit）；
  - W4A4：需更新的硬件。
- **TensorRT 版本**：
  - W4A16 → **TensorRT-LLM**（英伟达 LLM 推理框架），不走普通 ONNX+trtexec；
  - W4A4 → **ModelOpt**（`--quantize_mode int4`）+ trtexec；
  - 普通 `BuilderFlag.INT4`（实测 8.6.1/10.16.1 均无 `IInt4EntropyCalibrator2` 校准器），无法走本项目的 calibrator 路线。
- **实现**：**不是**「int4 calibrator 一个 flag」，要走 TensorRT-LLM 或 ModelOpt 专用路线。

### 5. BF16（Brain Float 16）

- **本质**：16 位浮点（1 符号 + 8 指数 + 7 尾数），**指数位和 FP32 一样宽**，动态范围大、精度低。
- **量化**：无（直接降精度到 BF16）。
- **校准**：无需。
- **硬件**：Ampere（sm_80+，如 A100 / RTX 30 / Jetson Orin）。
- **TensorRT 版本**：
  - TensorRT 8.x：**没有** `BuilderFlag.BF16`，需「类型重标注」（onnx_graphsurgeon 插 Cast / ModelOpt autocast 改权重类型）；
  - TensorRT 10+：**有** `BuilderFlag.BF16`，直接设 flag 即可（实测 10.16.1 + RTX 3090 转换成功）。
- **实现**：TensorRT 10+ 用 `config.flags |= BuilderFlag.BF16`（简单 flag）；TensorRT 8.x 需改 ONNX 模型做类型重标注。

### 6. FP8（8 位浮点）

- **本质**：8 位浮点，两种子格式 E4M3（精度高）/ E5M2（范围大）。
- **量化**：W8A8（权重 8bit + 激活 8bit）。
- **校准**：**需要**——算每层的 scale。
- **硬件**：Ada（sm_89，RTX 40）/ Hopper（sm_90，H100）才有 FP8 Tensor Core；**A100 / Jetson Orin（Ampere）不支持**。
- **TensorRT 版本**：8.6+ 有 `BuilderFlag.FP8`，但需校准；10.2+ 推荐 ModelOpt `--quantize_mode fp8`。
- **实现**：`BuilderFlag.FP8` + 校准（W8A8 的 scale），且需 SM≥8.9 硬件。

---

## 三、GPU 架构 → 精度支持对照

| 架构 | 计算能力 | 代表设备 | FP16 | INT8 | BF16 | FP8 | INT4(W4A16) |
|------|:---:|---------|:---:|:---:|:---:|:---:|:---:|
| Volta | sm_70/72 | V100 / Jetson Xavier | ✅ | ✅ | ❌ | ❌ | ❌ |
| Turing | sm_75 | T4 | ✅ | ✅ | ❌ | ❌ | ❌ |
| Ampere | sm_80/86 | A100 / RTX 30 | ✅ | ✅ | ✅ | ❌ | ✅ |
| Ampere(边缘) | sm_87 | **Jetson Orin** | ✅ | ✅ | ✅ | ❌ | ✅ |
| Ada | sm_89 | RTX 40 / L40S | ✅ | ✅ | ✅ | ✅ | ✅ |
| Hopper | sm_90 | H100 | ✅ | ✅ | ✅ | ✅ | ✅ |

> 注：INT4 的 W4A16 在 Ampere 可运行是因为「计算仍用 FP16」，只需权重反量化，不需要 4bit Tensor Core。

---

## 四、边缘 Jetson 特别说明

| 精度 | Jetson Xavier（Volta） | Jetson Orin（Ampere） |
|------|:---:|:---:|
| FP16 | ✅ | ✅ |
| INT8 | ✅ | ✅ |
| BF16 | ❌ | ✅（TRT 10+ 走 flag / 8.x 走类型重标注） |
| FP8 | ❌ | ❌（需 Ada/Hopper 硬件） |
| INT4(W4A16) | ❌ | ✅（走 TensorRT-LLM） |

**核心结论**：边缘 Jetson（Orin 及以前）**不支持 FP8**（硬件架构限制）；BF16 和 INT4 需用「类型重标注」和「TensorRT-LLM」这类专用路线，不是普通 BuilderFlag。

---

## 五、实现方式总结（关键）

| 精度 | 正确实现路线 | 是否简单 flag |
|------|------------|:---:|
| FP32 | 默认 | — |
| FP16 | `BuilderFlag.FP16` | ✅ 是 |
| INT8 | `BuilderFlag.INT8` + int8 calibrator | ✅ 是 |
| BF16 | TRT 10+：`BuilderFlag.BF16`；TRT 8.x：类型重标注 | ⚠️ 版本相关 |
| FP8 | `BuilderFlag.FP8` + 校准（W8A8 scale），需 Ada/Hopper | ❌ 否（要校准） |
| INT4 | TensorRT-LLM（W4A16）/ ModelOpt（W4A4） | ❌ 否 |

**一句话**：FP32 / FP16 / INT8 是「一个 flag +（int8 加个 calibrator）」就能用的老牌精度；BF16 / FP8 / INT4 都依赖「类型重标注 / 校准 / 专用工具链」，不是简单 flag 能搞定的。

---

## 六、当前项目代码的定位

本项目 `converter/model_convert.py` 的 `mode` 已扩展为 `['fp32','fp16','int8','bf16','fp8']`，但：

- **fp32 / fp16 / int8**：✅ 正确完整（int8 有 `TensorRTInt8Calibrator`）；
- **bf16**：✅ TensorRT 10+ 已可用（`BuilderFlag.BF16` 直接 flag，实测 RTX 3090 成功，且已加 `min_sm:(8,0)` 硬件检查）；TensorRT 8.x 仍占位（需类型重标注）；
- **fp8**：⚠️ 占位（`hasattr` 防御 + flag + `min_sm` 硬件检查），缺 W8A8 校准；
- **int4**：❌ 已移除——`IInt4EntropyCalibrator2` 在 8.6.1/10.16.1 均不存在，而 `BuilderFlag.INT4` 无 Q/DQ 节点时会被 TensorRT 静默忽略（实测产出 FP32 假 int4），故从代码中删除；正确路线是 TensorRT-LLM/ModelOpt 的 Q/DQ 方案（见第四节）。
