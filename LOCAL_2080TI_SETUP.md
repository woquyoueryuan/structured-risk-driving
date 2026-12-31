# 本地单卡 RTX 2080 Ti（Ubuntu 22.04）完整环境搭建与真实训练指南

本指南针对你的本机硬件实测环境定制：
* **系统**：Ubuntu 22.04.5 LTS（内核 `6.8.0-149-generic`）
* **显卡**：NVIDIA GeForce RTX 2080 Ti（11 GB VRAM，Turing SM_75）
* **CPU / 内存**：Intel Core i7-8700T（12 线程）/ 31 GiB RAM
* **可用磁盘**：`/dev/sda2` 剩余 **397 GB**

> 注：工作区原有的 `.venv_local/py311` 是 Windows 虚拟环境（`.exe`/`.dll`），Linux 下不可用；下方步骤将新建干净的 Linux 环境 `.venv_linux`。

---

## 第一步：安装 NVIDIA 官方闭源驱动（替换 `nouveau`）

当前 RTX 2080 Ti 加载的是开源驱动 `nouveau`，必须安装官方驱动才能启用 CUDA：

```bash
# 1. 更新软件源并安装系统编译工具、Python venv 与 NVIDIA 550 驱动
sudo apt update
sudo apt install -y build-essential python3-venv python3-pip nvidia-driver-550

# 2. 重启电脑使 NVIDIA 驱动接管显卡
sudo reboot
```

重启后打开终端验证：

```bash
nvidia-smi
```

应能看到 **`NVIDIA GeForce RTX 2080 Ti`**、`11264MiB` 显存以及 `CUDA Version: 12.4`。

---

## 第二步：搭建 Linux PyTorch CUDA 虚拟环境并跑通 GPU 冒烟测试

```bash
cd /home/lz3/文档/20261003114117

# 1. 创建全新的 Linux Python 3.10 虚拟环境
python3 -m venv .venv_linux
source .venv_linux/bin/activate
pip install --upgrade pip

# 2. 安装兼容 RTX 2080 Ti (SM_75) 的 PyTorch CUDA 12.1（内置 CUDA runtime，无需单独装 CUDA Toolkit）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# 3. 安装项目其余依赖
pip install -r code/requirements.txt

# 4. 验证 PyTorch 成功调用 RTX 2080 Ti
python -c "import torch; print('PyTorch:', torch.__version__, 'CUDA:', torch.cuda.is_available(), 'GPU:', torch.cuda.get_device_name(0))"

# 5. 运行新版端到端 GPU 冒烟测试（同时刷新 runs/local_smoke/smoke_audit.json）
python -m code.scripts.train --mode smoke --epochs 2 --output-dir runs/local_smoke
```

确认输出 `loss` 正常下降且 `L_phi <= 1.06`（Lemma 1 认证通过）。

---

## 第三步：397 GB 空间精打细算的数据集下载方案

总空间预算控制在 **~120–150 GB**，留出 **240+ GB** 给模型权重、日志和缓存：

| 数据/仿真器 | 预计占用 | 说明 |
|---|---:|---|
| nuScenes `v1.0-mini`（先联调） | ~4 GB | 官方最小子集（10 场景），用于 10 分钟内验证全链路 |
| nuScenes `v1.0-trainval`（仅关键帧 + Map Expansion） | ~60 GB | 使用内置 `prepare_nuscenes_keyframes.py` 跳过 ~250 GB 的 `sweeps/` |
| CARLA v0.9.15（Linux 预编译包） | ~18 GB | 用于 150 长尾场景与 Bench2Drive 闭环评测 |
| 竞品官方预训练权重（UniAD / VAD / SparseDrive 等） | ~15–25 GB | 评测阶段加载官方权重 |
| 本项目 checkpoints + 实验日志 + Source Data | ~20–30 GB | `runs/` 与 `results/` |

### 3.1 阶段 A：先下 `v1.0-mini`（4 GB）10 分钟跑通真数据全流程

1. 登录 [nuScenes 官网](https://www.nuscenes.org/nuscenes#download)（免费注册学术账号），下载 `v1.0-mini.tgz` 与 `nuScenes-map-expansion-v1.3.zip`；
2. 解压到 `data/nuscenes/`：
   ```bash
   mkdir -p data/nuscenes/maps/expansion
   tar -xzf ~/Downloads/v1.0-mini.tgz -C data/nuscenes
   unzip -q ~/Downloads/nuScenes-map-expansion-v1.3.zip -d data/nuscenes/maps/expansion
   ```
3. 运行一键联调脚本（约 5–10 分钟）：
   ```bash
   source .venv_linux/bin/activate
   bash code/scripts/run_local_2080ti.sh v1.0-mini data/nuscenes
   ```

### 3.2 阶段 B：省空间解压全量 nuScenes `v1.0-trainval`（~60 GB）

不要直接全部 `tar -xzf` 解压（会撑爆 397 GB 硬盘）！下载 `v1.0-trainval_meta.tgz` 和 10 个 `v1.0-trainval01..10_blobs.tgz` 时，**每下完 1–2 个包就用我们的关键帧提取工具过滤掉 `sweeps/` 并自动删原压缩包**：

```bash
source .venv_linux/bin/activate

# 1. 解压元数据
tar -xzf ~/Downloads/v1.0-trainval_meta.tgz -C data/nuscenes

# 2. 逐个 blob 仅提取 6 路相机 keyframes（并删 .tgz 释放空间）
for f in ~/Downloads/v1.0-trainval*_blobs.tgz; do
  python -m code.data.prepare_nuscenes_keyframes \
    --archive "$f" --out-dir data/nuscenes --delete-archive-after
done
```

提取完成后，完整的 850 场景（700 训练 / 150 验证）全部关键帧仅占 **~55–65 GB**。

### 3.3 阶段 C：安装 CARLA v0.9.15（约 18 GB）

```bash
mkdir -p ~/carla_0915
wget -O ~/carla_0915/CARLA_0.9.15.tar.gz \
  https://carla-releases.s3.us-east-005.backblazeb2.com/Linux/CARLA_0.9.15.tar.gz
tar -xzf ~/carla_0915/CARLA_0.9.15.tar.gz -C ~/carla_0915
rm ~/carla_0915/CARLA_0.9.15.tar.gz

# 在 .venv_linux 中安装匹配 Python 3.10 的 CARLA wheel
source .venv_linux/bin/activate
pip install ~/carla_0915/PythonAPI/carla/dist/carla-0.9.15-cp310-cp310-manylinux_2_27_x86_64.whl
```

---

## 第四步：在 RTX 2080 Ti 上正式训练与闭环评测（全断点续训）

所有训练均已启用 **FP16 AMP + 梯度检查点 + `micro_batch=2 × grad_accum=16`（等价 `batch_size=32`）+ `--resume auto` 自动断点续训**，随时 `Ctrl+C` 或关机重启都会自动从 `last.pt` 续跑，不丢进度。

```bash
source .venv_linux/bin/activate

# 1. 在 tmux / nohup 中启动全量 nuScenes 多随机种子 + 消融 + 标注效率训练
bash code/scripts/run_local_2080ti.sh v1.0-trainval data/nuscenes

# 2. 启动 CARLA v0.9.15 无头渲染服务端（另开一个终端）
~/carla_0915/CarlaUE4.sh -RenderOffScreen -nosound -quality-level=Low -carla-rpc-port=2000

# 3. 运行冻结的 150 场景长尾闭环评测（将真实结果写入 results/raw_episodes.json）
python -m code.evaluation.carla_runner \
  --checkpoint runs/rtx2080ti_v1.0-trainval/full_seed42/best.pt \
  --config code/configs/rtx2080ti_nc.yaml \
  --method-name Ours \
  --ablation full \
  --output results/raw_episodes.json

# 4. 聚合统计检验（B=10,000 Bootstrap / Cohen's d / Bonferroni）、定理审计、重建全部图表与 Source Data
python -m code.scripts.eval_and_certify --raw-logs results/raw_episodes.json --output results/experiment_logs.json
python figures/make_data_figures.py --logs results/experiment_logs.json
python -m code.scripts.export_source_data --logs results/experiment_logs.json --out-dir submission/source_data
python -m code.scripts.update_manuscript_from_logs --logs results/experiment_logs.json
```

---

## 常见问题排查

* **如果出现 `CUDA out of memory`**：编辑 [code/configs/rtx2080ti_nc.yaml](code/configs/rtx2080ti_nc.yaml)，将 `micro_batch_size` 从 `2` 改为 `1`、`grad_accum_steps` 从 `16` 改为 `32`（保持等价 `batch_size=32`），显存峰值可降至 ~4 GB 以下。
* **如果 `nvidia-driver-550` 装完重启仍提示 Secure Boot 拦截驱动签名**：进 BIOS 关闭 Secure Boot，或在安装 `nvidia-driver-550` 弹出的蓝色 MOK 界面设置一次性密码，重启时选 `Enroll MOK` 完成签名登记即可。
* **如果 CARLA 服务端与 PyTorch 同卡运行显存吃紧**：CARLA 加上 `-quality-level=Low` 仅占用约 2–3 GB VRAM；推理时 PyTorch 仅需 ~2 GB VRAM，11 GB 显存可轻松并存。
