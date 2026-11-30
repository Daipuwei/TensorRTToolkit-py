# -*- coding: utf-8 -*-
# @Time    : 2026/11/30
# @Author  : DaiPuWei
# @Email   : daipuwei@qq.com
# @File    : yolov5.py
# @Software: PyCharm

"""
    这是定义YOLOv5家族校准集数据加载器的脚本（薄封装）。

    预处理：letterbox等比例缩放 + BGR转RGB + 除255归一化。
    yolov5/v7 与 dfl_yolo 家族(yolov6/8/9/10/11/12/13/ppyoloe)共享本类。
"""

from ..base import CalibrationDataloader


class YOLOv5CalibrationDataloader(CalibrationDataloader):
    """
    这是YOLOv5家族校准集数据加载器（薄封装：仅绑定预处理配置，逻辑由基类参数化提供）。
    """

    def __init__(self, input_shape, calibrator_image_dir, use_normalize=False, data_type='float32'):
        """
        这是YOLOv5家族校准集数据加载器的初始化函数（薄封装，仅绑定预处理配置）
        Args:
            input_shape: 输入尺度
            calibrator_image_dir: 校准图像文件夹路径
            use_normalize: 预处理是否加入归一化，默认为False
            data_type: 数据类型，默认为"float32"
        """
        super(YOLOv5CalibrationDataloader, self).__init__(
            input_shape, calibrator_image_dir, use_normalize, data_type,
            resize_mode="letterbox", to_rgb=True, normalize_mode="div255")
