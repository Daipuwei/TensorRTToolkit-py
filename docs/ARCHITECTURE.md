# 项目架构与模块调用关系

本文档归纳 TensorRTToolkit-py 的代码结构、模块间调用关系与解耦机制，
并给出新增模型类型/精度/转换脚本的即插即用扩展指南。
（文档与代码同步于 2026-11-30；后续架构变更请同步更新本文档。）

## 1. 总体架构

项目采用「库/脚本二分 + 参数化基类 + 映射表 + 配置表数据驱动」架构，
核心是一条 ONNX → TensorRT 转换管线：

```
tools/onnx2tensorrt.py（脚本层：解析命令行参数）
        │
        ├── logger.configure()                  # loguru 单例（utils/logger_utils.py）
        ├── int8/int4：build_calibration_dataloader(input_shape, ...)   # 校准链
        │       └── _CALIBRATOR_CLASS_MAP[model_type]  # 映射表 → 具名薄子类
        │               └── CalibrationDataloader（参数化基类）→ TensorRTInt8/Int4Calibrator
        │
        └── onnx2tensorrt_engine(onnx_path, trt_path, mode, calibrator) # 转换链
                ├── 版本分派：trt.__version__ >= 8 ? v8_plus : v7
                ├── apply_precision(config, builder, mode, calibrator)  # 精度配置表
                └── 解析 ONNX → build engine → serialize 落盘
```

核心思想：**各模型类型的校准差异（缩放/颜色/归一化）收敛为三个参数**
（`resize_mode`/`to_rgb`/`normalize_mode`）；**各精度的 flag 差异收敛为一张配置表**
（`_PRECISION_CONFIG`）；**各 TensorRT 版本的 API 差异用 `hasattr` 运行时检测**，
避免为每个版本/模型/精度复制一份转换流程。

## 2. 包结构

```
TensorRTToolkit-py/
├── tensorrt_toolkit/                    # 库（唯一库入口，pip 包）
│   ├── calibration/                # INT8/INT4 量化校准
│   │   ├── base.py                 #   CalibrationDataloader（参数化基类，preprocess_image
│   │   │                           #   由 resize_mode/to_rgb/normalize_mode 驱动）
│   │   │                           #   + CalibratorBase（get_batch/读写缓存公共逻辑）
│   │   │                           #   + TensorRTInt8Calibrator / TensorRTInt4Calibrator
│   │   ├── dataloader/             #   具名薄子类（仅绑定预处理配置）
│   │   │   ├── yolov5.py           #     letterbox + BGR→RGB + ÷255（yolov5/v7/v6~v13/ppyoloe）
│   │   │   ├── yolox.py            #     letterbox + 不转RGB + 不归一化
│   │   │   └── yolos.py            #     stretch + BGR→RGB + ImageNet标准化
│   │   └── build.py                #   _CALIBRATOR_CLASS_MAP + build_calibration_dataloader
│   ├── converter/                  # ONNX → TensorRT 转换
│   │   ├── __init__.py
│   │   └── model_convert.py        #   onnx2tensorrt_engine（v7/v8_plus 版本分派）
│   │                               #   + apply_precision + _PRECISION_CONFIG（精度配置表）
│   └── utils/                      # 通用工具（无业务依赖）
│       ├── registry_utils.py       #   Registry 注册器（双模式注册/开闭原则）
│       ├── logger_utils.py         #   loguru 单例 Logger（配置/轮转/等级/生命周期）
│       └── detection_utils.py      #   letterbox 等预处理纯函数
├── tools/                          # 脚本层（仅依赖库）
│   └── onnx2tensorrt.py            #   转换入口（ArgumentParser + 校准/转换调用）
├── script/                         # .sh 包装脚本（fp32/fp16/int8 单/多输出版本）
├── docs/                           # 文档（INSTALL/QuickStart/精度支持/本文件）
├── requirements.txt                # 依赖声明（pip）
├── pyproject.toml                  # 依赖声明（打包）
└── ARCHITECTURE.md                 # 架构决策记录（重构历史，根目录版）
```

> 注：根目录 `ARCHITECTURE.md` 记录**架构决策历史**（重构过程与理由），
> 本文档（`docs/ARCHITECTURE.md`）归纳**当前架构与扩展指南**，二者分工不同。

## 3. 模块调用关系

### 3.1 转换链路（运行时）

```
tools/onnx2tensorrt.py
    → logger.configure(log_path)                          # loguru 单例，无 logger 参数贯穿
    → mode ∈ {int8, int4} ?
        ├── 是：build_calibration_dataloader(input_shape, image_dir, table_path,
        │            use_normalize, data_type, model_type, calibration_type)
        │        → _CALIBRATOR_CLASS_MAP[model_type]      # 如 "yolov5" → YOLOv5CalibrationDataloader
        │            → CalibrationDataloader.__init__      # 参数化预处理骨架
        │        → TensorRTInt8Calibrator(dataloader, table_path)   # 或 Int4（None 检查）
        └── 否：calibrator = None
    → onnx2tensorrt_engine(onnx_path, trt_path, mode, calibrator)
        → trt_version >= 8 ? v8_plus : v7
        → apply_precision(config, builder, mode, calibrator)  # 精度 flag（fp16/int8/bf16/fp8/int4）
        → parse ONNX → build engine → serialize → 落盘 .trt.<mode>
```

### 3.2 精度设置数据流（apply_precision）

```
mode（fp16/int8/bf16/fp8/int4；fp32 直接返回）
    → _PRECISION_CONFIG[mode]      # {flag, hw_check?, min_sm?, calibrator_attr?, also_fp16?}
        ├── hw_check: builder.platform_has_fast_<fp16|int8>     # 硬件快路径检查
        ├── min_sm: cuda.Device(0).compute_capability() 比对     # fp8 需 sm_89+
        ├── hasattr(trt.BuilderFlag, flag_name)                 # 版本差异防御（bf16/fp8/int4）
        ├── config.flags |= 1 << int(flag)                      # 设 flag（int8 附 also_fp16）
        └── calibrator_attr: setattr(config, 'int8/int4_calibrator', calibrator)
```

### 3.3 依赖方向规则（解耦约束）

```
tools ──► converter ──► utils
  │          │
  └──► calibration ──► utils（letterbox + logger）
             │
             └──► converter（复用其产物，但校准本身不依赖转换）
```

- `utils` 不依赖任何业务模块（注册器/日志/letterbox 均为纯工具）；
- `calibration` 只依赖 `utils`（letterbox 预处理、logger 单例）；
- `converter` 只依赖 `utils`（logger 单例），是转换主链；
- `tools` 是唯一脚本层，依赖 `calibration` + `converter` + `utils`。

## 4. 解耦机制

1. **参数化基类 + 具名薄子类 + 映射表**（calibration）：`CalibrationDataloader` 把
   `get_batch_data` 写成通用实现，`preprocess_image` 由 `resize_mode`/`to_rgb`/
   `normalize_mode` 三个参数驱动；三个薄子类只绑定配置，`_CALIBRATOR_CLASS_MAP`
   把模型名映射到薄子类——新增模型类型只加「一个薄子类 + 一行映射」，不改通用逻辑。
2. **配置表数据驱动**（converter/apply_precision）：fp16/int8/bf16/fp8/int4 的
   flag/硬件检查/校准器属性/是否附 FP16 全部收敛进 `_PRECISION_CONFIG`，
   新增精度只加一行，消除散落的 5 个 `if mode == ...`。
3. **版本差异 hasattr 检测**：workspace（`set_memory_pool_limit` vs
   `max_workspace_size`）、build（`build_serialized_network` vs `build_engine` +
   serialize）、int4 校准器（`IInt4EntropyCalibrator2` 是否存在）均用 `hasattr`
   运行时判断，不硬编码版本号（v8/v9/v10 共用 `onnx2tensorrt_engine_v8_plus`）。
4. **Registry 注册器**（utils/registry_utils.py）：名称→对象映射，装饰器/函数调用
   双模式注册，支持别名与 keys/unregister/in/len，重名显式抛错（不用 assert）。
5. **loguru 单例 Logger**（utils/logger_utils.py）：双检锁 `__new__` 单例，
   configure/reconfigure/complete/shutdown/reset/set_level 生命周期，轮转/保留、
   文件/控制台/全局三级过滤；`from tensorrt_toolkit.utils import logger` 单例直调，
   全项目无 logger 参数贯穿。

## 5. 扩展指南（即插即用）

以下扩展场景，**现有模块的逻辑内容均无需修改**；仅标注「触点」处需追加一行。

### 5.1 新增模型类型的校准（int8/int4）

1. 在 `tensorrt_toolkit/calibration/dataloader/` 新建 `<类型>.py`，继承
   `CalibrationDataloader`，只绑定预处理配置（`resize_mode`/`to_rgb`/`normalize_mode`）；
2. 在 `tensorrt_toolkit/calibration/build.py` 的 `_CALIBRATOR_CLASS_MAP` 加一行
   `"<model_type>": <类型>CalibrationDataloader`。
3. **触点**：仅映射表加一行；薄子类三参数即可表达绝大多数预处理差异。

### 5.2 新增精度（flag 路线，v8-v10）

1. 在 `_PRECISION_CONFIG` 加一行，声明 `flag`（BuilderFlag 名）及可选
   `hw_check`/`min_sm`/`calibrator_attr`/`also_fp16`；
2. 若需专用校准器，在 `calibration/base.py` 按 `CalibratorBase` 模式新增子类，
   并扩展 `build_calibration_dataloader` 的 `calibration_type` 分支。
3. **触点**：配置表加一行（+ 可选校准器子类）。

### 5.3 新增转换脚本（如 LLM 转换）

- 复用现有 `onnx2tensorrt_engine`：直接在 `tools/` 加脚本（如 `onnx2llm.py`），
  不改 converter；
- 走 TensorRT-LLM / ModelOpt 等专用流程：在 `converter/` 下新增子模块
  （如 `llm_convert.py`），不触碰现有 `model_convert.py`。

### 5.4 新增共享工具

- 注册器/日志已有独立文件；图像预处理纯函数追加到 `utils/detection_utils.py`；
- **零触点**：纯追加，不改既有函数。

## 6. 新增模块约定清单

| 项 | 约定 |
|----|------|
| 命名 | 具名薄子类命名为 `<模型族>CalibrationDataloader`，注册名/映射键全小写 |
| 参数 | 家族差异参数化（配置驱动），不为单一模型写死；缺省值与基类一致 |
| 注释 | docstring 采用「这是…的函数/类」句式 + Args/Returns 分节；文件头统一 6 行 |
| 依赖 | 新模块只依赖 `utils`，不反向依赖上层；`utils` 不依赖任何业务模块 |
| 版本 | 跨版本 API 差异用 `hasattr` 运行时检测，不硬编码 TensorRT 版本号 |
| 报错 | 用 `raise`（ValueError/RuntimeError/KeyError），不用 assert（-O 下失效） |
| 日志 | 统一 `from tensorrt_toolkit.utils import logger` 单例，不新增 logger 参数 |
