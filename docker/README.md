# Docker 环境说明

本目录提供容器环境的初始化脚本与启动命令示例。
使用流程三步走：**准备镜像 → init_docker.sh 启动容器 → SSH 连接容器**。

## 1. 目录结构

| 文件 | 说明 |
|---|---|
| `init_docker.sh` | 容器初始化脚本（通用）：解析参数 → 删除同名旧容器 → 按 CPU 核/GPU/挂载配置启动容器 → 校验 SSH 就绪 |
| `entrypoint.sh` | 容器 entrypoint（脚本自动挂载到容器 `/entrypoint.sh`）：缺则装 openssh-server、允许 root 密码登录、`sshd -D` 前台运行作为主进程 |
| `run.sh` | 容器启动命令示例（按需参考） |
| `README.md` | 本文档 |

## 2. 前置要求

- 宿主机已安装 Docker（≥ 19.03），当前用户有 docker 权限（`docker ps` 可执行）；
- 需要 GPU 的容器要求宿主机安装 NVIDIA 驱动与 nvidia-container-toolkit
  （`docker run --rm --gpus all ubuntu nvidia-smi` 可验证）；
- 图形界面容器需宿主机有 X11 环境。

## 3. 准备镜像

本项目使用预置了 TensorRT 8.6.1 / CUDA 11.8 / cuDNN 8 的运行镜像
`vot_x86_deeplearning_runtime:cuda11.8_ubuntu20.04`（内部维护的非公开镜像）。
也可自行拉取英伟达官方 CUDA 镜像，再按
[docs/INSTALL.md](../docs/INSTALL.md) 在容器内安装 TensorRT：

```bash
# 备选：英伟达官方 CUDA 镜像（CUDA 11.8 + cuDNN 8 + Ubuntu 20.04）
docker pull nvidia/cuda:11.8.0-cudnn8-devel-ubuntu20.04
```

**验证**

```bash
docker images | grep vot_x86_deeplearning_runtime
# 应列出对应镜像及 TAG
```

## 4. 启动容器

**参数说明**

```bash
bash init_docker.sh --port <端口> \
                    --docker_container_name <容器名> \
                    --docker_image_name <镜像名> \
                    [--start_cpu_id <起始核>] \
                    [--end_cpu_id <结束核>] \
                    [--gpu_ids <GPU编号,...>] \
                    [--mount "宿主机路径:容器路径,..."] \
                    [--help]
```

| 参数 | 必填 | 说明 |
|---|---|---|
| `--port` | 是 | 容器 SSH 端口（`-p <端口>:22` 转发；容器内 sshd 由 entrypoint 前台启动，脚本启动后校验就绪，之后用 `ssh -p <端口>` 连接） |
| `--docker_container_name` | 是 | 容器名（启动前删除同名旧容器后重建，按**精确匹配** `name=^/name$` 过滤） |
| `--docker_image_name` | 是 | 镜像名（本地不存在时自动拉取） |
| `--start_cpu_id` / `--end_cpu_id` | 否 | CPU 亲和性核区间（`--cpuset-cpus`）；不传或任一传 `-1` 表示全部核 |
| `--gpu_ids` | 否 | 指定挂载的 GPU 编号（逗号分隔，如 `0,1`；挂载前校验编号越界与 nvidia-container-toolkit）；**不传则自动检测**：检测到 GPU + GPU 运行时则挂载全部，否则不挂载 |
| `--mount` | 否 | 自定义挂载，逗号分隔多组 `宿主机路径:容器路径`（宿主机目录不存在会自动创建；`/home:/home` 为固定挂载，无需在此声明） |

容器统一运行参数（脚本内置）：`--init --ipc=host --restart=always
--privileged=true --ulimit memlock=-1 --ulimit stack=67108864
--entrypoint /entrypoint.sh`，
并固定挂载 `/etc/localtime`、`/tmp/.X11-unix`、`/dev/mem`、
`/etc/locale.conf`、`/home:/home`、`entrypoint.sh:/entrypoint.sh`，
环境变量注入 `LANG/TZ/DISPLAY/GDK_SCALE/GDK_DPI_SCALE`。

**快速启动**（与 `run.sh` 一致）

```bash
cd TensorRTToolkit-py/docker

bash init_docker.sh --port 44874 \
                    --docker_container_name x86_deeplearning_runtime \
                    --docker_image_name vot_x86_deeplearning_runtime:cuda11.8_ubuntu20.04 \
                    --start_cpu_id 0 \
                    --end_cpu_id 19 \
                    --mount "/home:/home"
```

（`--gpu_ids` 可省略由脚本自动检测挂载全部 GPU，或按 `0,1` 逗号分隔指定多卡；
`run.sh` 中保留了启动命令块，按需参考。）

**注意事项**

1. **不要整文件执行 `run.sh`**——它是命令示例，整跑会按顺序重建容器；
2. 脚本会**先删除同名旧容器再重建**（`docker stop && docker rm`），数据请放在挂载卷中；
3. 容器名按**精确匹配**（`name=^/name$`）过滤删除，不会误删同名前缀/子串的其它容器；
4. 容器以 `--restart=always` 运行，宿主机重启后自动拉起；`--init` 使容器内 sshd 由 tini 作为 PID 1 托管，sshd 异常退出时容器自动重启；
5. 启动完成后可用 `docker ps` 确认容器状态（Up）。

## 5. 连接容器

**SSH 连接**

```bash
ssh root@127.0.0.1 -p <端口>     # 端口即启动时的 --port，如 44874
```

容器内 sshd 由 entrypoint（`--entrypoint /entrypoint.sh`）以 `-D` 前台方式
启动，脚本启动后轮询 `pgrep -x sshd` 校验就绪（首次启动若需安装
openssh-server 会留足等待时间）；
连接失败时可在宿主机验证端口监听：`docker port <容器名>`（应显示 `22/tcp -> 0.0.0.0:<端口>`）。

**常用操作**

```bash
# 查看容器内挂载（宿主机 /home 在容器内同路径可见）
df -h /home

# GPU 可用性（挂载了 GPU 的容器：--gpu_ids 指定卡或自动检测全部）
nvidia-smi

# 退出连接
exit
```

## 6. 搭建开发环境

容器内 Python 环境安装流程与裸机一致（创建虚拟环境 → 安装依赖 →
安装 TensorRT/pycuda → 验证），统一参见 **[INSTALL.md](../docs/INSTALL.md)**，
此处不再重复。

本容器特有的两点补充：

- conda 环境 `deploy` 已在镜像内预置，直接激活即可：

  ```bash
  source /root/miniconda3/etc/profile.d/conda.sh
  conda activate deploy
  ```

- TensorRT 库位于 `/opt/3rdparty/tensorrt/lib`，使用时设置：

  ```bash
  export LD_LIBRARY_PATH=/opt/3rdparty/tensorrt/lib:$LD_LIBRARY_PATH
  ```

## 7. 常见问题

| 现象 | 原因与处置 |
|---|---|
| docker pull 超时/极慢 | 配置国内镜像加速器（见【失败排查】） |
| ssh 连接被拒 | 容器未启动或端口未生效，`docker ps` / `docker port <容器名>` 排查 |
| 容器重启后数据丢失 | 数据未放挂载卷（`/home` 等），容器重建只保留挂载卷内容 |

安装与 TensorRT 相关问题（TensorRT 库找不到、INT4/FP8/BF16 报版本不支持、
Segmentation fault 等）参见 **[INSTALL.md](../docs/INSTALL.md) 的常见问题章节**。
