# conda create -n tinyvit_cfc python=3.10
conda activate tinyvit_cfc

# 安装 PyTorch（CUDA 11.8）
pip install torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 --index-url https://download.pytorch.org/whl/cu118

# 安装 TinyViT 依赖
pip install timm==0.9.2 einops==0.6.1

# 安装 CfC
pip install cfc==2.0.0

# 安装光流与工具库
pip install opencv-python numpy scipy matplotlib tensorboard tqdm pandas scikit-image pyyaml