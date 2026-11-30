# -*- coding: utf-8 -*-
# @Time    : 2026/11/30
# @Author  : DaiPuWei
# @Email   : daipuwei@qq.com
# @File    : __init__.py
# @Software: PyCharm

"""
    tensorrt_toolkit：TensorRT 工具集（库）。

    子模块：
    - calibration：INT8 量化校准（校准数据加载器 + 校准器）
    - converter：ONNX → TensorRT 引擎转换
    - utils：通用工具（注册器/日志/yaml/letterbox）
"""

from . import calibration
from . import converter
from . import utils
