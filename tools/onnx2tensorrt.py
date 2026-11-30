# -*- coding: utf-8 -*-
# @Time    : 2024/1/15 下午9:39
# @Author  : DaiPuWei
# @Email   : daipuwei@qq.com
# @File    : onnx2tensorrt.py
# @Software: PyCharm

"""
    这是ONNX转TensorRT模型的脚本
"""

import os
import sys

# 将项目根目录加入 sys.path，使得脚本位于 tools/ 子目录时仍能导入顶层包
# （tensorrt_toolkit 包在项目根目录）
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from argparse import ArgumentParser
from tensorrt_toolkit.utils import logger
from tensorrt_toolkit.calibration import build_calibration_dataloader
from tensorrt_toolkit.converter import onnx2tensorrt_engine

parser = ArgumentParser()
parser.add_argument('--onnx_model_path', type=str, default='./model_data/v2x_yolov6s.onnx', help='onnx model path')
parser.add_argument('--input_shape', type=int, nargs='+',help='input shape')
parser.add_argument('--model_type', type=str, default="yolov5",
                    help='model type: [yolov5,yolov7,yolov6,yolov8,yolov9,yolov10,yolov11,yolov12,yolov13,ppyoloe,yolox,yolos]')
parser.add_argument('--mode', type=str, default='fp32', help='tensorrt model mode: [fp32, fp16, int8, bf16, fp8, int4]')
parser.add_argument('--calibrator_image_dir', type=str, default='', help='calibrator imageset directory')
parser.add_argument('--calibrator_table_path', type=str, default='',
                    help='calibrator table path (default: auto-derived from onnx path)')
parser.add_argument('--use_normalize', action='store_true', help='use normalize')
parser.add_argument('--data_type', type=str, default='float32', help='data type')
opt = parser.parse_args()

def onnx2tensorrt(opt):
    """
    这是ONNX转TensorRT的函数
    Args:
        opt: 命令行解析类实例
    Returns:
    """
    # 初始化模型相关变量
    mode = opt.mode
    model_type = opt.model_type
    input_shape = opt.input_shape
    onnx_model_path = os.path.abspath(opt.onnx_model_path)
    tensorrt_model_path = onnx_model_path.replace(".onnx",".trt.{0}".format(mode))
    calibrator_image_dir = os.path.abspath(opt.calibrator_image_dir)
    calibrator_table_path = (opt.calibrator_table_path or
                             onnx_model_path.replace(".onnx", ".int4.table" if mode == 'int4' else ".int8.table"))
    use_normalize = opt.use_normalize
    data_type = opt.data_type
    logger.configure(log_path="./log.log")
    if mode in ['int8', 'int4']:
        calibration_type = 'int8' if mode == 'int8' else 'int4'
        trt_calibrator = build_calibration_dataloader(input_shape,calibrator_image_dir,
                                                      calibrator_table_path,use_normalize,data_type,model_type,
                                                      calibration_type=calibration_type)
    else:
        trt_calibrator = None

    # 解析ONNX生成TensorRT模型
    onnx2tensorrt_engine(onnx_model_path,tensorrt_model_path,mode,trt_calibrator)

def run_main():
    """
    这是主函数
    """
    onnx2tensorrt(opt)

if __name__ == '__main__':
    run_main()
