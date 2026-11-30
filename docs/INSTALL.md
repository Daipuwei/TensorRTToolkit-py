# INSTALL

本指南从零开始：**创建虚拟环境 → 安装依赖 → 安装 TensorRT/pycuda → 验证**。
本工具集的核心是 ONNX → TensorRT 转换，因此 **TensorRT 是主流程依赖**（非可选）。

全部命令已在 TensorRT 8.6.1 + CUDA 11.8 + RTX 3090 环境实测通过。

> 若使用现成的 Docker 镜像（含 CUDA/cuDNN 预装环境），可跳过第 2 节的系统依赖
> 部分，容器启动方式见 `docker/init_docker.sh`。

## 1. 环境要求

| 项目 | 要求 |
|---|---|
| 操作系统 | Ubuntu 20.04+ |
| GPU | NVIDIA GPU + 驱动 ≥ 525 |
| CUDA | 11.8（需与 TensorRT 版本匹配） |
| cuDNN | 8.x |
| TensorRT | 8.6+（建议 8.6.1；INT4/FP8/BF16 需更高版本，见「PRECISION.md」） |
| Python | 3.8+（建议 3.8.19） |
| pip | ≥ 21.3（支持 PEP 660 可编辑安装） |

## 2. 从零安装流程

### 2.1 创建虚拟环境

```bash
# 方式一：conda（推荐，与已验证环境一致）
conda create -n deploy python=3.8 -y
conda activate deploy

# 方式二：venv（无 conda 时）
python3 -m venv deploy_env
source deploy_env/bin/activate
```

### 2.2 安装本工具集基础依赖

```bash
cd TensorRTToolkit-py
pip install -e . --trusted-host mirrors.aliyun.com
```

该命令以可编辑方式安装 `tensorrt_toolkit` 包并自动安装基础依赖
（numpy/opencv-python/loguru，清单见 `pyproject.toml` 的 `dependencies`），
**不安装 TensorRT/pycuda**。可编辑安装指向源码目录，日常修改代码无需重新安装。

### 2.3 安装 TensorRT 与 pycuda（主流程）

TensorRT 的 python 包不发布在 PyPI，需从
[TensorRT 官网](https://developer.nvidia.com/tensorrt) 下载与 CUDA 版本匹配的
安装包（本环境为 TensorRT 8.6.1 + CUDA 11.8）并解压：

```bash
# 1) 解压安装包（以 8.6.1 为例，按实际文件名调整）
tar -zxvf /path/to/TensorRT-8.6.1.6.Linux.x86_64-gnu.cuda-11.8.tar.gz
cd /path/to/TensorRT-8.6.1.6/

# 2) 安装 pycuda 与 TensorRT python 包（wheel 在解压目录内，不走 pip 镜像）
conda activate deploy
pip install pycuda==2020.1
pip install python/tensorrt-8.6.1-cp38-none-linux_x86_64.whl
pip install graphsurgeon/graphsurgeon-0.4.6-py2.py3-none-any.whl
pip install onnx_graphsurgeon/onnx_graphsurgeon-0.3.12-py2.py3-none-any.whl

# 3) 设置环境变量（写入 ~/.bashrc 持久生效，按实际解压路径调整）
export TENSORRT_ROOT=/path/to/TensorRT-8.6.1.6/
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/path/to/TensorRT-8.6.1.6/lib
source ~/.bashrc
```

本容器内 TensorRT 已按上述流程安装（库位于 `/opt/3rdparty/tensorrt/lib`），
直接使用即可。

### 2.4 环境变量与 .bashrc 陷阱

- TensorRT 库路径：`export LD_LIBRARY_PATH=/opt/3rdparty/tensorrt/lib:$LD_LIBRARY_PATH`；
- 交互式终端会加载 `.bashrc`：若其中含 3rdparty 编译库路径（如
  `/opt/3rdparty/onnxruntime/lib`、`cvcuda`、`opencv` 等），其同名 `.so` 会被
  动态链接器优先加载，与 pip 版引擎 ABI 冲突导致段错误（已踩坑）。
  保持 `.bashrc` 干净，3rdparty 路径按进程在启动脚本内设置。

## 3. 验证安装

```bash
# 1) 环境变量生效后导入 TensorRT（应打印 8.6.1）
export LD_LIBRARY_PATH=/opt/3rdparty/tensorrt/lib:$LD_LIBRARY_PATH
python -c "import tensorrt; print(tensorrt.__version__)"

# 2) 包导入（loguru 单例 logger 可正常装配）
python -c "from tensorrt_toolkit.utils import logger; logger.configure(log_path='./logs/check.log'); logger.info('ok')"

# 3) 转换入口参数
python tools/onnx2tensorrt.py --help

# 4) 日志单例自检（6 项：单例/幂等/多线程/多进程/轮转/等级）
python tensorrt_toolkit/utils/logger_utils.py
```

## 4. 常见问题

| 现象 | 原因与处置 |
|---|---|
| `import tensorrt` 报 libnvinfer.so.8 找不到 | 未设置 TensorRT 库路径，见 2.3/2.4 |
| `import pycuda` 报错 | pycuda 未安装或与 CUDA 版本不匹配，重装 `pip install pycuda==2020.1` |
| `import loguru` 报 ModuleNotFoundError | 基础依赖未装，`pip install -e .` 或 `pip install loguru` |
| 转换启动即 Segmentation fault | 交互式终端 LD_LIBRARY_PATH 被 3rdparty 库污染，检查 .bashrc |
| pip 安装超时/无候选版本 | 镜像为 http 需加 `--trusted-host mirrors.aliyun.com` |
| INT4/FP8/BF16 转换报「当前 TensorRT 版本不支持」 | 8.6.1 无 INT4/BF16、FP8 需 sm_89+ 硬件，见「PRECISION.md」 |

## 5. 卸载与升级

```bash
pip uninstall tensorrt-toolkit                                   # 卸载包（源码保留）
pip install -U -e ".[gpu]" --trusted-host mirrors.aliyun.com # 升级（变更依赖时）
```

可编辑安装（`-e`）指向源码目录，日常修改代码无需重装；仅在新增/变更依赖
或更换环境时重跑安装命令。
