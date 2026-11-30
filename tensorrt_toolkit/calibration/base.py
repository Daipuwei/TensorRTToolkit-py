# -*- coding: utf-8 -*-
# @Time    : 2024/4/14 上午1:57
# @Author  : DaiPuWei
# @Email   : daipuwei@qq.com
# @File    : base.py
# @Software: PyCharm

import os
import cv2
import numpy as np
import pycuda.autoinit
import pycuda.driver as cuda
import tensorrt as trt

from ..utils import letterbox, logger

TRT_LOGGER = trt.Logger(trt.Logger.VERBOSE)

class CalibratorBase:
    """
    int8/int4 calibrator 的公共逻辑（get_batch/get_batch_size/read/write cache），
    由 TensorRTInt8Calibrator(int8) 与 TensorRTInt4Calibrator(int4) 复用，避免重复实现。
    """

    def __init__(self, calibration_dataloader, calibrator_table_path):
        """
        这是校准器公共逻辑的初始化函数
        Args:
            calibration_dataloader: 校准数据集加载器
            calibrator_table_path: 校准量化表文件路径
        """
        self.calibrator_table = os.path.abspath(calibrator_table_path)
        self.calibration_dataloader = calibration_dataloader
        self.device_input = cuda.mem_alloc(self.calibration_dataloader.get_calibration_data_size())

    def get_batch(self, names, p_str=None):
        """
        这是获取一个小批量数据的函数
        Args:
            names:
            p_str:
        Returns:
        """
        batch_input_tensor = self.calibration_dataloader.get_batch_data()
        if not batch_input_tensor.size:
            return None
        cuda.memcpy_htod(self.device_input, batch_input_tensor)
        return [int(self.device_input)]

    def get_batch_size(self):
        """
        这是获取batch_size的函数
        Returns:
        """
        return self.calibration_dataloader.get_batch_size()

    def read_calibration_cache(self):
        """
        这是读取校准表的函数
        Returns:
        """
        # If there is a cache, use it instead of calibrating again. Otherwise, implicitly return None.
        if os.path.exists(self.calibrator_table):
            with open(self.calibrator_table, "rb") as f:
                return f.read()

    def write_calibration_cache(self, cache):
        """
        这是将校准缓存写入校准表
        Args:
            cache:
        Returns:
        """
        with open(self.calibrator_table, "wb") as f:
            f.write(cache)


class TensorRTInt8Calibrator(CalibratorBase, trt.IInt8EntropyCalibrator2):
    """
    这是TensorRT模型INT8量化校准类
    """

    def __init__(self, calibration_dataloader, calibrator_table_path):
        """
        这是TensorRT模型INT8量化校准类的初始化函数
        Args:
            calibration_dataloader: 量化数据集加载器
            calibrator_table_path: 校准量化表文件路径
        """
        trt.IInt8EntropyCalibrator2.__init__(self)
        CalibratorBase.__init__(self, calibration_dataloader, calibrator_table_path)


if hasattr(trt, 'IInt4EntropyCalibrator2'):
    class TensorRTInt4Calibrator(CalibratorBase, trt.IInt4EntropyCalibrator2):
        """
        这是TensorRT模型INT4量化校准类（需要TensorRT 9.0+，IInt4EntropyCalibrator2才存在）
        """

        def __init__(self, calibration_dataloader, calibrator_table_path):
            """
            这是TensorRT模型INT4量化校准类的初始化函数
            Args:
                calibration_dataloader: 量化数据集加载器
                calibrator_table_path: 校准量化表文件路径
            """
            trt.IInt4EntropyCalibrator2.__init__(self)
            CalibratorBase.__init__(self, calibration_dataloader, calibrator_table_path)

        def get_quantization_tensors(self):
            """
            这是获取需要做INT4量化的张量名列表的函数
            Returns:
                张量名列表（空列表表示由TensorRT自动决定量化张量）
            """
            return []
else:
    # TensorRT < 9.0 无 IInt4EntropyCalibrator2，int4 量化不可用
    TensorRTInt4Calibrator = None


class CalibrationDataloader(object):
    """
    这是校准数据集加载器的参数化基类。
    get_batch_data 通用实现；preprocess_image 由 resize_mode/to_rgb/normalize_mode
    三个参数驱动，各模型预处理差异通过这三个参数表达，无需子类覆写。
    """

    def __init__(self, input_shape, calibrator_image_dir,
                 use_normalize=False, data_type='float32',
                 resize_mode='letterbox', to_rgb=True, normalize_mode='div255'):
        """
        这是校准数据集加载器的初始化函数
        Args:
            input_shape: 输入尺度
            calibrator_image_dir: 校准图像文件夹路径
            use_normalize: 预处理是否加入归一化，默认为False
            data_type: 数据类型，默认为"float32"
            resize_mode: 缩放方式，'letterbox'等比例缩放或'stretch'拉伸，默认'letterbox'
            to_rgb: 是否BGR转RGB，默认True
            normalize_mode: 归一化方式，'div255'除255或'imagenet'ImageNet标准化，
                            None表示不归一化，默认'div255'
        """
        self.logger = logger
        # 初始化相关变量
        if input_shape[1] > 3:
            self.is_nchw = False
            self.batch_size, self.height, self.width, self.channel = input_shape
            self.input_shape = (self.batch_size, self.height, self.width, self.channel)
        else:
            self.is_nchw = True
            self.batch_size, self.channel, self.height, self.width = input_shape
            self.input_shape = (self.batch_size, self.channel, self.height, self.width)
        self.calibrator_image_dir = os.path.abspath(calibrator_image_dir)
        self.use_normalize = use_normalize
        # 预处理配置（参数化：各模型差异由这三个参数表达，不再需要子类）
        self.resize_mode = resize_mode
        self.to_rgb = to_rgb
        self.normalize_mode = normalize_mode
        # ImageNet标准化均值与标准差（normalize_mode='imagenet'时使用）
        self.mean = np.array([0.485, 0.456, 0.406])
        self.std = np.array([0.229, 0.224, 0.225])

        # 初始化校准图片路径
        self.image_paths = []
        for image_name in os.listdir(self.calibrator_image_dir):
            self.image_paths.append(os.path.join(self.calibrator_image_dir, image_name))
        self.image_paths = np.array(self.image_paths)
        self.logger.info("Find {} images in Calibration Dataset".format(len(self.image_paths)))

        # 初始化相关变量
        self.batch_idx = 0
        self.max_batch_idx = len(self.image_paths) // self.batch_size
        self.image_num = self.max_batch_idx * self.batch_size
        self.data_type = data_type
        if self.data_type == 'float32':
            self.calibration_data = np.zeros(self.input_shape, dtype=np.float32)
        else:
            self.calibration_data = np.zeros(self.input_shape, dtype=np.float16)
        self.calibration_data_size = self.calibration_data.nbytes

    def preprocess_image(self, image):
        """
        这是对单张图像进行预处理的函数（参数化骨架：缩放/颜色/归一化/布局
        由resize_mode/to_rgb/normalize_mode三个配置驱动，各模型差异不再需要子类）
        Args:
            image: 图像，opencv格式
        Returns:
            预处理后的图像张量
        """
        # 缩放
        if self.resize_mode == 'letterbox':
            image_tensor = letterbox(image, (self.height, self.width))
        elif self.resize_mode == 'stretch':
            image_tensor = cv2.resize(image, (self.width, self.height), interpolation=cv2.INTER_LINEAR)
        else:
            raise ValueError("未知的缩放方式'{}'，候选：letterbox/stretch".format(self.resize_mode))
        image_tensor = image_tensor.astype(np.float32)
        # 颜色转换
        if self.to_rgb:
            image_tensor = cv2.cvtColor(image_tensor, cv2.COLOR_BGR2RGB)
        # 归一化
        if self.use_normalize:
            if self.normalize_mode == 'div255':
                image_tensor = image_tensor / 255.0
            elif self.normalize_mode == 'imagenet':
                image_tensor = image_tensor / 255.0
                image_tensor = (image_tensor - self.mean) / self.std
        # hwc->chw
        if self.is_nchw:
            image_tensor = np.transpose(image_tensor, (2, 0, 1))
        return np.ascontiguousarray(image_tensor)

    def __len__(self):
        """
        这是获取校准集批次数量的函数
        Returns:
            校准集批次数量
        """
        return self.max_batch_idx

    def get_batch_data(self):
        """
        这是获取一个batch数据的函数（通用实现：批量加载+逐图预处理，
        各模型差异由preprocess_image参数化表达，无需子类覆写）
        Returns:
            一个batch的校准数据
        """
        if self.batch_idx == self.max_batch_idx:
            self.batch_idx = 0
            return np.array([])
        else:
            batch_image_paths = self.image_paths[self.batch_idx*self.batch_size:(self.batch_idx+1)*self.batch_size]
            for i, image_path in enumerate(batch_image_paths):
                image = cv2.imread(image_path)
                image_tensor = self.preprocess_image(image)
                self.calibration_data[i] = image_tensor
            self.logger.info("batch:[{}/{}]".format(self.batch_idx, self.max_batch_idx))
            self.batch_idx += 1
            return self.calibration_data

    def get_batch_size(self):
        """
        这是获取batch_size的函数
        Returns:
        """
        return self.batch_size

    def get_calibration_data_size(self):
        """
        这是获取校准数据张量大小的函数
        Returns:
        """
        return self.calibration_data_size
