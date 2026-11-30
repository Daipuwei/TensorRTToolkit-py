# TensorRTToolkit-py

这是 TensorRT 相关工具的项目，代码全部使用 Python 实现，核心功能为
ONNX → TensorRT 模型转换与 INT8/INT4 量化校准。

---

# 快速开始

- 快速上手：[docs/QuickStart.md](docs/QuickStart.md)
- 环境安装：[docs/INSTALL.md](docs/INSTALL.md)
- 架构说明与扩展指南：[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- 各精度支持与硬件要求：[docs/PRECISION.md](docs/PRECISION.md)

---

# TODO

- [ ] fp8 完整实现：ModelOpt 校准 + W8A8 scale（需 sm_89+ 硬件，当前仅 hasattr 防御 + flag）
- [ ] int4 完整实现：TensorRT-LLM（W4A16）/ ModelOpt（W4A4），当前仅 hasattr 防御
- [ ] bf16 完整实现：类型重标注（onnx_graphsurgeon 插 Cast / ModelOpt autocast），当前无 BuilderFlag.BF16
- [ ] TensorRT 11+ 模型路线：强类型 + ModelOpt（无 BuilderFlag），现仅覆盖 v7/v8-v10
- [ ] v11+ 的 Q/DQ 节点校准集路线（取代 IInt8EntropyCalibrator2 的 flag 校准）
- [ ] LLM 转换支持：普通 ONNX→TRT 直接复用 converter；TensorRT-LLM/ModelOpt 走 converter 新子模块

---

# 版本更新日志
- **[2026.11.30]**：整体重构（calibration 参数化基类+映射表、converter 版本合并+精度配置表、Registry 注册器升级、Logger 重构为 loguru 单例），补依赖文件与文档，实测 fp32/fp16/int8 转换通过，版本为 `v0.3`；
- **[2026.05.13]**: 新增对 TensorRT10 API 接口的支持，版本为 `v0.2`；
- **[2025.12.16]**: 对代码结构进行重构，尽可能实现代码复用，yolov5 和 yolov7 使用同一校准类，yolov6,yolov8-yolov13,ppyoloe 模型校准类合并成统一校准类，并完成 `onnx2tensorrt.py` 转换脚本对 TensorRT10 新 API 的集成，版本为 `v0.2`；
- **[2025.09.24]**: 实现 yolov12 和 yolov13 校准集类，并在校准集类中加入是否使用归一化的选项，版本为 `v0.1`；
- **[2025.05.23]**：实现 yolov6、yolov7、yolov9、yolov10、yolov11、yolox 和 ppyoloe 的 INT8 校准集类，并利用注册机制完成对应接口封装，完成单例模式的日志类实现，版本为 `v0.1`；
- **[2025.03.20]**：完成 ONNX 转 TensorRT 脚本，实现 yolov5、yolov8 和 yolos 的 INT8 校准集类，并利用注册机制完成对应接口封装，版本为 `v0.1`；
