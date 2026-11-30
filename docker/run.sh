# 容器启动命令清单(基于新版 init_docker.sh 重写)。
#
# 相比旧版的变化:
#   1. 已移除废弃的 --use_gpu 参数。GPU 挂载改为自动检测:
#        - 宿主机有 NVIDIA GPU 且已装 nvidia-container-toolkit -> 自动挂载全部 GPU;
#        - 否则不挂载。因此下面的命令不再出现 --use_gpu。
#   2. 需要只挂部分 GPU 时, 追加 --gpu_ids 0,1 (逗号分隔指定编号); 不传 = 挂全部。
#   3. --start_cpu_id/--end_cpu_id 仍用于给容器划定 CPU 核心范围; 不传则默认全部核心。

# x86_deeplearning_runtime（TensorRT 转换环境）
bash init_docker.sh --port 44874 \
                    --docker_container_name x86_deeplearning_runtime \
                    --docker_image_name vot_x86_deeplearning_runtime:cuda11.8_ubuntu20.04 \
                    --start_cpu_id 0 \
                    --end_cpu_id 19 \
                    --mount "/home:/home"
