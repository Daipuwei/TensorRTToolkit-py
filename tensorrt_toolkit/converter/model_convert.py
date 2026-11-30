# -*- coding: utf-8 -*-
# @Time    : 2025/3/20 14:26
# @Author  : DaiPuWei
# @Email   : puwei.dai@vitalchem.com
# @File    : model_convert.py
# @Software: PyCharm

"""
    这是定义TensorRT模型转换的脚本
"""

import pycuda.autoinit
import pycuda.driver as cuda
import tensorrt as trt

from tensorrt_toolkit.utils import logger

TRT_LOGGER = trt.Logger(trt.Logger.VERBOSE)

# 精度 → 配置：flag名 + 硬件检查 + calibrator属性 + 是否附带FP16
# 注：int4 量化需 IInt4EntropyCalibrator2 类型 calibrator（区别于 int8 的 IInt8EntropyCalibrator2）
_PRECISION_CONFIG = {
    'fp16': {'flag': 'FP16', 'hw_check': 'platform_has_fast_fp16'},
    'int8': {'flag': 'INT8', 'hw_check': 'platform_has_fast_int8',
             'calibrator_attr': 'int8_calibrator', 'also_fp16': True},
    'bf16': {'flag': 'BF16'},
    'fp8':  {'flag': 'FP8', 'min_sm': (8, 9)},   # FP8 需 Ada(sm_89)/Hopper
    'int4': {'flag': 'INT4', 'calibrator_attr': 'int4_calibrator'},
}


def apply_precision(config, builder, mode, calibrator=None):
    """
    按精度设置 BuilderFlag（flag 路线专用，v8-v10）。
    用配置表数据驱动，新增精度只需往 _PRECISION_CONFIG 加一行。
    Args:
        config: TensorRT builder config 对象
        builder: TensorRT builder 对象
        mode: 精度类型（fp16/int8/bf16/fp8/int4；fp32 直接返回）
        calibrator: 校准器（int8/int4 时使用），默认为None
    """
    if mode == 'fp32':
        return

    cfg = _PRECISION_CONFIG[mode]
    flag_name = cfg['flag']

    # 硬件检查（fp16/int8 有 platform_has_fast_xxx）
    if 'hw_check' in cfg and not getattr(builder, cfg['hw_check']):
        raise RuntimeError("硬件不支持 {}".format(mode))

    # 硬件检查（最小 compute capability，如 fp8 需 Ada(sm_89)/Hopper）
    if 'min_sm' in cfg:
        major, minor = cuda.Device(0).compute_capability()
        if (major, minor) < cfg['min_sm']:
            raise RuntimeError("{} 需要 sm_{}{} 及以上硬件，当前 sm_{}{}".format(
                mode, cfg['min_sm'][0], cfg['min_sm'][1], major, minor))

    # flag 存在性检查（bf16/fp8/int4 各版本支持不同，用 hasattr）
    if not hasattr(trt.BuilderFlag, flag_name):
        raise RuntimeError("当前 TensorRT 版本不支持 {}".format(mode))

    # 设 flag
    config.flags |= 1 << int(getattr(trt.BuilderFlag, flag_name))

    # int8 额外附 FP16
    if cfg.get('also_fp16'):
        config.flags |= 1 << int(trt.BuilderFlag.FP16)

    # calibrator 注入
    if calibrator is not None and 'calibrator_attr' in cfg:
        setattr(config, cfg['calibrator_attr'], calibrator)


def onnx2tensorrt_engine(onnx_model_path, tensorrt_model_path, mode, calibrator=None):
    """
    这是ONNX转TensorRT的函数
    Args:
        onnx_model_path: ONNX模型路径
        tensorrt_model_path: TensorRT模型路径
        mode: TensorRT模型类型，候选值有['fp32','fp16','int8','bf16','fp8','int4']
        calibrator: INT8校准类实例，默认为None
    Returns:
    """
    trt_version = int(trt.__version__.split(".")[0])
    if trt_version >= 8:
        onnx2tensorrt_engine_v8_plus(onnx_model_path, tensorrt_model_path, mode, calibrator)
    else:
        onnx2tensorrt_engine_v7(onnx_model_path, tensorrt_model_path, mode, calibrator)


def onnx2tensorrt_engine_v7(onnx_model_path, tensorrt_model_path, mode, calibrator=None):
    """
    这是ONNX转TensorRT的函数,支持TensorRT7.x及其更低版本
    Args:
        onnx_model_path: ONNX模型路径
        tensorrt_model_path: TensorRT模型路径
        mode: TensorRT模型类型，候选值有['fp32','fp16','int8']
        calibrator: INT8校准类实例，默认为None
    Returns:
    """
    if mode not in ['fp32', 'fp16', 'int8']:
        raise ValueError("mode should be in ['fp32', 'fp16', 'int8'], but got {}".format(mode))
    # 初始化相关变量
    network_flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    with trt.Builder(TRT_LOGGER) as builder, builder.create_network(flags=network_flags) as network, \
            trt.OnnxParser(network, TRT_LOGGER) as parser:
        with open(onnx_model_path, 'rb') as model:
            # 解析ONNX
            logger.info("Loading ONNX file from path {}...".format(onnx_model_path))
            if not parser.parse(model.read()):
                logger.info('ERROR: ONNX Parse Failed')
                for error in range(parser.num_errors):
                    logger.error(parser.get_error(error))
                    return
            logger.info("Completed parsing of ONNX file.")

            # 设置生成TensorRT模型的相关配置
            config = builder.create_builder_config()
            config.max_workspace_size = (1 << 30)
            if mode == 'fp16':
                if not builder.platform_has_fast_fp16:
                    raise RuntimeError("not support fp16")
                builder.fp16_mode = True
            if mode == 'int8':
                if not builder.platform_has_fast_int8:
                    raise RuntimeError("not support int8")
                builder.int8_mode = True
                if calibrator is not None:
                    builder.int8_calibrator = calibrator

            # 生成TensorRT模型引擎并完成序列化保存为文件
            logger.info("Building an engine from file {}; this may take a while...".format(onnx_model_path))
            engine = builder.build_cuda_engine(network)
            logger.info("Create engine successfully!")
            logger.info("Saving TRT engine file to path {}".format(tensorrt_model_path))
            with open(tensorrt_model_path, 'wb') as f:
                f.write(engine.serialize())
            logger.info("Engine file has already saved to {}!".format(tensorrt_model_path))


def onnx2tensorrt_engine_v8_plus(onnx_model_path, tensorrt_model_path, mode, calibrator=None):
    """
    这是ONNX转TensorRT的函数,支持TensorRT8.x及更高版本（8/9/10 的 API 差异用 hasattr 运行时检测）
    Args:
        onnx_model_path: ONNX模型路径
        tensorrt_model_path: TensorRT模型路径
        mode: TensorRT模型类型，候选值有['fp32','fp16','int8','bf16','fp8','int4']
        calibrator: INT8校准类实例，默认为None
    Returns:
    """
    if mode not in ['fp32', 'fp16', 'int8', 'bf16', 'fp8', 'int4']:
        raise ValueError("mode should be in ['fp32', 'fp16', 'int8', 'bf16', 'fp8', 'int4'], but got {}".format(mode))
    # 初始化相关变量
    network_flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    if mode == "int8" and calibrator is None:
        network_flags = network_flags | (1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_PRECISION))
    with trt.Builder(TRT_LOGGER) as builder, builder.create_network(flags=network_flags) as network, \
            trt.OnnxParser(network, TRT_LOGGER) as parser:
        with open(onnx_model_path, 'rb') as model:
            # 解析ONNX
            logger.info("Loading ONNX file from path {}...".format(onnx_model_path))
            if not parser.parse(model.read()):
                logger.info('ERROR: ONNX Parse Failed')
                for error in range(parser.num_errors):
                    logger.error(parser.get_error(error))
                    return None
            logger.info("Completed parsing of ONNX file.")

            # 设置生成TensorRT模型的相关配置
            config = builder.create_builder_config()
            # workspace 设置：set_memory_pool_limit 于 TRT 8.5 引入，否则用 max_workspace_size
            if hasattr(config, 'set_memory_pool_limit'):
                config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
            else:
                config.max_workspace_size = (1 << 30)

            # 精度 flag 设置（统一收敛到 apply_precision）
            apply_precision(config, builder, mode, calibrator)

            # 生成TensorRT模型引擎并完成序列化保存为文件
            logger.info("Building an engine from file {}; this may take a while...".format(onnx_model_path))
            # build 差异：build_serialized_network 于 TRT 8.5 引入（直接返回序列化数据），否则 build_engine + serialize
            if hasattr(builder, 'build_serialized_network'):
                serialized_engine = builder.build_serialized_network(network, config)
                logger.info("Create engine successfully!")
                logger.info("Saving TRT engine file to path {}".format(tensorrt_model_path))
                with open(tensorrt_model_path, 'wb') as f:
                    f.write(serialized_engine)
            else:
                engine = builder.build_engine(network, config)
                logger.info("Create engine successfully!")
                logger.info("Saving TRT engine file to path {}".format(tensorrt_model_path))
                with open(tensorrt_model_path, 'wb') as f:
                    f.write(engine.serialize())
            logger.info("Engine file has already saved to {}!".format(tensorrt_model_path))
