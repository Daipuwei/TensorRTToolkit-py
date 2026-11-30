# -*- coding: utf-8 -*-
# @Time    : 2026/11/30
# @Author  : DaiPuWei
# @Email   : daipuwei@qq.com
# @File    : __init__.py
# @Software: PyCharm

"""
    这是校准集数据加载器实现层的包（薄子类，按预处理风格分层）。

    各薄子类仅绑定预处理配置（resize_mode/to_rgb/normalize_mode），
    通用逻辑（get_batch_data/preprocess_image骨架）由基类 CalibrationDataloader 提供。
"""

from .yolov5 import YOLOv5CalibrationDataloader
from .yolox import YOLOXCalibrationDataloader
from .yolos import YOLOSCalibrationDataloader
