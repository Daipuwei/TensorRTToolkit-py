# QuickStart

这是 TensorRTToolkit-py 的快速开始说明，覆盖环境安装、转换入口参数、
模型类型与预处理、各精度转换示例与校准数据集准备。
各精度（FP32/FP16/INT8/INT4/BF16/FP8）的量化本质、校准要求、硬件与
TensorRT 版本要求详见 [PRECISION.md](./PRECISION.md)。

---

# 1. 环境安装

按 [INSTALL.md](./INSTALL.md) 流程执行：创建虚拟环境 → 安装基础依赖
（numpy/opencv/loguru）→ 安装 TensorRT/pycuda → 设置 LD_LIBRARY_PATH。

安装完成后可用以下命令验证：

```bash
export LD_LIBRARY_PATH=/opt/3rdparty/tensorrt/lib:$LD_LIBRARY_PATH
python -c "import tensorrt; print(tensorrt.__version__)"   # 应打印 8.6.1
python tools/onnx2tensorrt.py --help                         # 转换入口
python tensorrt_toolkit/utils/logger_utils.py                     # 日志单例自检
```

---

# 2. 转换入口与命令行参数

转换统一通过 `tools/onnx2tensorrt.py` 完成，参数如下：

| 参数 | 必填 | 缺省值 | 说明 |
|:---:|:---:|:---:|:---|
| `--onnx_model_path` | 是 | `./model_data/v2x_yolov6s.onnx` | ONNX 模型路径 |
| `--input_shape` | 是 | - | 输入 shape，`nargs='+'` 空格分隔。NHWC 如 `1 640 640 3`；NCHW 如 `1 3 640 640`（按 `input_shape[1]` 是否 > 3 自动判定布局） |
| `--model_type` | 否 | `yolov5` | 模型类型，决定 int8/int4 校准的预处理（见第 3 节） |
| `--mode` | 否 | `fp32` | 精度：`fp32/fp16/int8/bf16/fp8/int4` |
| `--calibrator_image_dir` | int8/int4 时 | `''` | 校准图片集目录（仅 int8/int4 使用） |
| `--calibrator_table_path` | 否 | `''` | 校准表路径（缺省按 `mode` 自动推导为 `<模型>.int8.table` / `.int4.table`） |
| `--use_normalize` | 否 | `False` | 校准预处理是否归一化（开关型，命令行出现即启用；div255 已融入 ONNX 时不加） |
| `--data_type` | 否 | `float32` | 校准数据类型：`float32`/`float16` |

产物命名规则：`<onnx_model_path>.onnx` 替换为 `.trt.<mode>`，如
`yolov5n.trt.fp32`、`yolov5n.trt.int8`；int8/int4 校准表落在模型同目录
（`yolov5n.int8.table` / `yolov5n.int4.table`）。

> `--model_type` 仅在 `--mode int8/int4` 时生效（决定校准预处理）；fp32/fp16
> 直接转换、不经过校准，`model_type` 可忽略。

---

# 3. 模型类型与预处理对应

int8/int4 校准的数据预处理由 `model_type` 决定，映射表见
`tensorrt_toolkit/calibration/build.py` 的 `_CALIBRATOR_CLASS_MAP`：

| model_type | 预处理 | 对应校准加载器 |
|:---|:---|:---|
| `yolov5/yolov7/yolov6/yolov8/yolov9/yolov10/yolov11/yolov12/yolov13/ppyoloe` | letterbox 等比缩放 + BGR→RGB + ÷255 | `YOLOv5CalibrationDataloader` |
| `yolox` | letterbox 等比缩放 + 不转 RGB + 不归一化 | `YOLOXCalibrationDataloader` |
| `yolos` | 拉伸缩放 + BGR→RGB + ImageNet 标准化(÷255−均值÷标准差) | `YOLOSCalibrationDataloader` |

三个预处理差异由 `resize_mode` / `to_rgb` / `normalize_mode` 三个参数表达，
收敛到参数化基类 `CalibrationDataloader`，新增模型类型只需往映射表加一行。

---

# 4. 转换示例

仓库根目录 `script/` 提供 `.sh` 包装脚本（fp32/fp16/int8 的单/多输出版本），
可直接复制其中命令块。以下命令均在 `LD_LIBRARY_PATH` 生效后执行。

## 4.1 FP32（默认，无需校准）

```bash
python tools/onnx2tensorrt.py \
    --onnx_model_path /path/to/yolov5n_coco_640x640_nhwc_div255_singleoutput.onnx \
    --input_shape 1 640 640 3 \
    --model_type yolov5 \
    --mode fp32
```

## 4.2 FP16（无需校准）

```bash
python tools/onnx2tensorrt.py \
    --onnx_model_path /path/to/yolov5n_coco_640x640_nhwc_div255_singleoutput.onnx \
    --input_shape 1 640 640 3 \
    --model_type yolov5 \
    --mode fp16
```

## 4.3 INT8（需校准图片集）

```bash
python tools/onnx2tensorrt.py \
    --onnx_model_path /path/to/yolov5n_coco_640x640_nhwc_div255_singleoutput.onnx \
    --input_shape 1 640 640 3 \
    --model_type yolov5 \
    --mode int8 \
    --calibrator_image_dir /path/to/coco_calib
```

div255 已融入 ONNX（模型名含 `_div255`）时，校准不做二次归一化，不加 `--use_normalize`；
若 ONNX 未内置归一化，则加 `--use_normalize`。

## 4.4 INT4（需 TensorRT 9.0+，8.6.1 会报「当前 TensorRT 版本不支持」）

```bash
python tools/onnx2tensorrt.py \
    --onnx_model_path /path/to/model.onnx \
    --input_shape 1 640 640 3 \
    --model_type yolov5 \
    --mode int4 \
    --calibrator_image_dir /path/to/coco_calib
```

## 4.5 BF16 / FP8

BF16 在 TensorRT 8.6.1 无 `BuilderFlag.BF16`（需类型重标注）、FP8 需
sm_89+（Ada/Hopper）硬件，二者在当前代码里仅 `hasattr` 防御性报错，语义不完整，
详见 [PRECISION.md](./PRECISION.md)。

---

# 5. 校准数据集准备

int8/int4 校准需要一组代表性图片（通常 500~1000 张），放置在一个目录下：

```bash
calib/
├── img_000001.jpg
├── img_000002.jpg
└── ...
```

- 图片会按 `os.listdir` 顺序读取，逐张 `cv2.imread` + 预处理后喂给校准器；
- 校准器为 `TensorRTInt8Calibrator`（int8，`IInt8EntropyCalibrator2`）或
  `TensorRTInt4Calibrator`（int4，`IInt4EntropyCalibrator2`，需 TensorRT 9.0+）；
- 校准完成后生成 `<模型>.int8.table`（int8）或 `<模型>.int4.table`（int4）
  量化表，再次转换时可直接复用缓存（`read_calibration_cache` 命中即跳过重算）。

---

# 6. 日志说明

日志基于 loguru 单例（`tensorrt_toolkit/utils/logger_utils.py`），默认输出到
`./logs/tensorrt_toolkit.log`（轮转 50MB、保留 7 份），`tools/onnx2tensorrt.py`
显式指定为 `./log.log`。日志统一通过 `from tensorrt_toolkit.utils import logger`
单例直调，无 logger 参数贯穿；等级可用 `set_global_level('ERROR')` 动态调整。
