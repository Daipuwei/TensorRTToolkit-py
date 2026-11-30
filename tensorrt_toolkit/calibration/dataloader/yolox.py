# -*- coding: utf-8 -*-
# @Time    : 2026/11/30
# @Author  : DaiPuWei
# @Email   : daipuwei@qq.com
# @File    : yolox.py
# @Software: PyCharm

"""
    这是定义YOLOX校准集数据加载器的脚本（薄封装）。

    预处理：letterbox等比例缩放 + 不转RGB + 不归一化（div255等已融入模型）。
"""

from ..base import CalibrationDataloader


class YOLOXCalibrationDataloader(CalibrationDataloader):
    """
    这是YOLOX校准集数据加载器（薄封装：仅绑定预处理配置，逻辑由基类参数化提供）。
    """

    def __init__(self, input_shape, calibrator_image_dir, use_normalize=False, data_type='float32'):
        """
        这是YOLOX校准集数据加载器的初始化函数（薄封装，仅绑定预处理配置）
        Args:
            input_shape: 输入尺度
            calibrator_image_dir: 校准图像文件夹路径
            use_normalize: 预处理是否加入归一化，默认为False
            data_type: 数据类型，默认为"float32"
        """
        super(YOLOXCalibrationDataloader, self).__init__(
            input_shape, calibrator_image_dir, use_normalize, data_type,
            resize_mode="letterbox", to_rgb=False, normalize_mode=None)
