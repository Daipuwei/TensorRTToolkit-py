# -*- coding: utf-8 -*-
# @Time    : 2024/4/14 上午1:54
# @Author  : DaiPuWei
# @Email   : daipuwei@qq.com
# @File    : build.py
# @Software: PyCharm

"""
    这是定义TensorRT校准集加载器构建函数的脚本（映射表 + 具名子类方案）。

    模型类型 → 校准类的映射表，替代原有的"每个模型一个校准类 + 注册函数"：
    1. 预处理逻辑统一收敛到参数化基类 CalibrationDataloader（见 base.py），
       get_batch_data 通用实现、preprocess_image 由 resize_mode/to_rgb/normalize_mode
       三个参数驱动，消除各模型间的重复代码；
    2. 具名子类（YOLOv5/YOLOX/YOLOS CalibrationDataloader）仅绑定预处理配置，
       保留"模型名专属加载器"的语义，映射表一眼可见各模型属于哪类预处理；
    3. _CALIBRATOR_CLASS_MAP：模型名 → 校准类；
    4. build_calibration_dataloader：查映射表构造校准器，未知模型报 ValueError。
"""

from .base import TensorRTInt8Calibrator
from .base import TensorRTInt4Calibrator
from .dataloader import YOLOv5CalibrationDataloader
from .dataloader import YOLOXCalibrationDataloader
from .dataloader import YOLOSCalibrationDataloader

# 模型类型 → 校准类（具名子类，一眼可见预处理类型）
_CALIBRATOR_CLASS_MAP = {
    # yolov5/v7 与 dfl_yolo 家族(yolov6/8/9/10/11/12/13/ppyoloe)共享
    # YOLOv5CalibrationDataloader：letterbox + BGR2RGB + /255
    "yolov5":  YOLOv5CalibrationDataloader,
    "yolov7":  YOLOv5CalibrationDataloader,
    "yolov6":  YOLOv5CalibrationDataloader,
    "yolov8":  YOLOv5CalibrationDataloader,
    "yolov9":  YOLOv5CalibrationDataloader,
    "yolov10": YOLOv5CalibrationDataloader,
    "yolov11": YOLOv5CalibrationDataloader,
    "yolov12": YOLOv5CalibrationDataloader,
    "yolov13": YOLOv5CalibrationDataloader,
    "ppyoloe": YOLOv5CalibrationDataloader,
    # yolox：letterbox + 不转RGB + 不归一化
    "yolox":   YOLOXCalibrationDataloader,
    # yolos：拉伸 + BGR2RGB + ImageNet标准化
    "yolos":   YOLOSCalibrationDataloader,
}


def build_calibration_dataloader(input_shape, calibrator_image_dir,
                                 calibrator_table_path, use_normalize, data_type, model_type,
                                 calibration_type='int8'):
    """
    这是构建TensorRT校准集加载器的函数（映射表 + 具名子类方案）
    Args:
        input_shape: 模型输入尺度
        calibrator_image_dir: 校准集文件夹路径
        calibrator_table_path: 校准表路径
        use_normalize: 是否使用归一化预处理
        data_type: 数据类型
        model_type: 模型类型
        calibration_type: 校准类型，'int8'或'int4'，默认'int8'
    Returns:
        TensorRTInt8Calibrator 或 TensorRTInt4Calibrator 实例
    """
    calibrator_cls = _CALIBRATOR_CLASS_MAP.get(model_type)
    if calibrator_cls is None:
        raise ValueError("未知的模型类型 '{0}'，可用模型：{1}"
                         .format(model_type, sorted(_CALIBRATOR_CLASS_MAP)))
    dataloader = calibrator_cls(input_shape, calibrator_image_dir,
                                use_normalize, data_type)
    if calibration_type == 'int4':
        if TensorRTInt4Calibrator is None:
            raise RuntimeError("当前 TensorRT 版本不支持 int4 量化（需要 TensorRT 9.0+）")
        return TensorRTInt4Calibrator(dataloader, calibrator_table_path)
    return TensorRTInt8Calibrator(dataloader, calibrator_table_path)
