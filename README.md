# TensorRTToolkit-py

这是 TensorRT 相关工具的项目，代码全部使用 Python 实现，核心功能为
ONNX → TensorRT 模型转换与 INT8 量化校准。

---

# 快速开始

- 快速上手：[docs/QuickStart.md](docs/QuickStart.md)
- 环境安装：[docs/INSTALL.md](docs/INSTALL.md)
- 架构说明与扩展指南：[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- 各精度支持与硬件要求：[docs/PRECISION.md](docs/PRECISION.md)

---

# TODO

- [ ] fp8/int4/fp4 量化（Q/DQ + ModelOpt 路线，非 flag）：需 ModelOpt（Python 3.11+，与本项目 3.8 冲突）+ Q/DQ 节点；fp8 需 sm_89+、int4 AWQ 需 sm_80+、fp4/NVFP4 需 sm_100+
- [ ] bf16 TensorRT 8.x 兼容：8.x 无 BuilderFlag.BF16 需类型重标注（TRT 10+ 已可直接 flag）
- [ ] TensorRT 11+ 适配：v11+ 移除 BuilderFlag，flag 路线（fp16/int8/bf16）失效，需改为强类型 + ModelOpt Q/DQ
- [ ] LLM 转换支持：普通 ONNX→TRT 复用 converter；TensorRT-LLM/ModelOpt 走 converter 新子模块

---

# 版本更新日志
- **[2026.12.01]**：删除 int4 支持（无对应 calibrator 且 flag 静默失效）、修复 bf16 硬件检查、验证 TensorRT 10.16 + Python 3.13 环境，补两套安装环境文档，版本为 `v0.3`；
- **[2026.11.30]**：整体重构（calibration 参数化基类+映射表、converter 版本合并+精度配置表、Registry 注册器升级、Logger 重构为 loguru 单例），补依赖文件与文档，实测 fp32/fp16/int8 转换通过，版本为 `v0.3`；
- **[2026.05.13]**: 新增对 TensorRT10 API 接口的支持，版本为 `v0.2`；
- **[2025.12.16]**: 对代码结构进行重构，尽可能实现代码复用，yolov5 和 yolov7 使用同一校准类，yolov6,yolov8-yolov13,ppyoloe 模型校准类合并成统一校准类，并完成 `onnx2tensorrt.py` 转换脚本对 TensorRT10 新 API 的集成，版本为 `v0.2`；
- **[2025.09.24]**: 实现 yolov12 和 yolov13 校准集类，并在校准集类中加入是否使用归一化的选项，版本为 `v0.1`；
- **[2025.05.23]**：实现 yolov6、yolov7、yolov9、yolov10、yolov11、yolox 和 ppyoloe 的 INT8 校准集类，并利用注册机制完成对应接口封装，完成单例模式的日志类实现，版本为 `v0.1`；
- **[2025.03.20]**：完成 ONNX 转 TensorRT 脚本，实现 yolov5、yolov8 和 yolos 的 INT8 校准集类，并利用注册机制完成对应接口封装，版本为 `v0.1`；
