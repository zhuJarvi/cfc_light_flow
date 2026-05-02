# CFC Light Flow

基于 **TinyViT + CfC** 的轻量光流项目，当前实现支持：

- 端到端模型：`TinyViTBackbone -> CfC -> LightFlowDecoder`
- 训练/验证脚本（含 AMP、checkpoint、日志）
- 推理与光流可视化
- 合成数据集闭环（无需真实数据即可跑通）
- 鲁棒性实验脚本（hidden_dim、delta_t 扰动）

## 快速开始

```bash
python -m pip install -r requirements.txt
python scripts/train.py --config configs/default.yaml
python scripts/eval.py --config configs/default.yaml --checkpoint results/checkpoints/last.pt
python scripts/infer.py --config configs/default.yaml --checkpoint results/checkpoints/last.pt
python scripts/run_experiments.py --config configs/default.yaml
```

## 数据集配置

当前支持两种 `dataset.type`：

1. `synthetic`：合成数据（默认）
2. `folder`：目录数据集（真实数据）
3. `flyingchairs`：FlyingChairs 原始格式（`*_img1.ppm`, `*_img2.ppm`, `*_flow.flo`）

`folder` 模式目录结构：

```text
root/
├─ train/
│  ├─ seq_0001/
│  │  ├─ frames/0000.png 0001.png ...
│  │  └─ flow/0000.pt 0001.pt ...
├─ val/
│  ├─ seq_0002/
│  │  ├─ frames/...
│  │  └─ flow/...
```

说明：
- 每个序列至少包含 `frames` 个 frame 与 flow 文件；
- `flow` 单文件格式支持 `.pt` 或 `.npy`，shape 为 `[2,H,W]`（或 `.npy` 的 `[H,W,2]`）。
- 可直接参考 `configs/folder_example.yaml`。

### FlyingChairs 训练流程

1. 下载并解压 FlyingChairs，确保目录下有 `data/`（或直接把 `data` 目录作为 root）。
2. 准备 split 文件（如果没有）：

```bash
python scripts/prepare_flyingchairs.py --root /path/to/FlyingChairs_release
```

3. 修改 `configs/flyingchairs.yaml` 中的 `dataset.root` 与 `dataset.split_file`。
4. 启动训练：

```bash
python scripts/train.py --config configs/flyingchairs.yaml
```

## 目录

```text
src/
├─ models/        # backbone / temporal / decoder / assemble
├─ datasets/      # 时序数据加载
├─ losses/        # EPE + smoothness
├─ train/         # 训练与验证引擎
├─ infer/         # 推理与可视化
└─ utils/         # 配置、随机种子
```
