# D²-PCQA

本仓库是论文 **D²-PCQA** 方法的 PyTorch 实现，用于无参考点云质量评价的源无关域适应（SFDA）。适配只使用源域预训练模型和目标域无标签数据，支持 3DTA、GMS-3DQA、MM-PCQA 三个骨干；目标域标签仅用于测试，不参与训练。

![D²-PCQA](./overview.png)

核心流程：用旋转一致性 \(C_{\text{rot}}\) 与失真排序门构造课程可靠集；在 256 维 Linear + ReLU 投影空间中优化内容内/内容间排序损失；仅更新提取器归一化 affine 参数与投影头，冻结质量回归器，不更新 BatchNorm 统计量。

## 环境

```bash
pip install torch torchvision numpy scipy pandas tqdm \
  opencv-python pillow scikit-learn timm matplotlib open3d
```

建议在 Linux + NVIDIA GPU 下运行，论文实验使用 24 GB RTX 4090D。所有命令均从仓库根目录执行；以下 `/path/to/data` 需替换为本地数据路径。

## 目录

```text
3DTA-PCQA-main/SFDA/     # 3DTA 适配、源模型训练与测试
GMS-3DQA-main/SFDA/      # GMS-3DQA 适配、源模型训练与测试
MM-PCQA-main/SFDA/       # MM-PCQA 适配、源模型训练与测试
utils/                   # 旋转、失真与视图转换工具
main.tex                 # 论文源文件
```

三个 `SFDA/model/` 中的算法模块一致：旋转一致性、失真门、可靠集/分层采样、组对比、投影头、归一化适配。

## 数据约定

仓库只包含 CSV 划分，不包含原始点云/投影数据。上游目录需包含：

```text
<dataset_root>/
├── Distortion_ply/
├── Distortion_ply_rotated/rotate1, rotate2
└── Distortion_ply_distorted/
    ├── Distortion_ply_gaussian/{low,high}
    └── Distortion_ply_gpcc/{low,high}
```

论文设置：旋转数 `M=2`；高斯噪声强度 `0.01/0.02`；G-PCC 强度 `2/4`。`utils/rotate.py`、`utils/add_distort.py` 可生成上游视图；`prepare_sfda_*` 只负责转换为训练目录。

三个骨干所需的最终布局：

```text
# 3DTA：patch_root 指向原图 patch，其余为同级后缀目录
<db>/patch_72_10000/
<db>/patch_72_10000_{rotate1,rotate2,gaussian_low,gaussian_high,gpcc_low,gpcc_high}/

# GMS：images_dir 指向原图投影，其余为同级后缀目录
<qmm>/img/
<qmm>/img_{rotate1,rotate2,gaussian_low,gaussian_high,gpcc_low,gpcc_high}/

# MM：data_root 下同时包含图像与点云
<mm_root>/img/        <mm_root>/patch/
<mm_root>/img_<后缀>/ <mm_root>/patch_<后缀>/
```

其中后缀为 `rotate1 rotate2 gaussian_low gaussian_high gpcc_low gpcc_high`。同一内容的不同视图需共享 patch 布局/采样种子。MOS 统一为 `[0,1]`。

### 生成视图

```bash
# 3DTA
python utils/prepare_sfda_3dta.py \
  --dataset_root /path/to/data/sjtu \
  --views rotate1 rotate2 gaussian_low gaussian_high gpcc_low gpcc_high

# MM
python utils/prepare_sfda_mm_pcqa.py \
  --dataset_root /path/to/data/sjtu \
  --mm_root /path/to/data/mm_pcqa_data/sjtu \
  --views rotate1 rotate2 gaussian_low gaussian_high gpcc_low gpcc_high \
  --mode both

# GMS 只需投影，可复用 MM 脚本（输出 img、img_rotate1 等）
python utils/prepare_sfda_mm_pcqa.py \
  --dataset_root /path/to/data/sjtu \
  --mm_root /path/to/data/qmm_data/sjtu \
  --views rotate1 rotate2 gaussian_low gaussian_high gpcc_low gpcc_high \
  --mode projection
```

## 源模型

- **3DTA**：已有 `3DTA-PCQA-main/Baseline/WPC_model.pth`、`SJTU_model.pth`，可直接用于适配。
- **GMS-3DQA**：已有 `GMS-3DQA-main/SFDA/trained_ckpt/source_model/WPC_fold_1_best.pth`。
- **MM-PCQA**：未附带源模型 checkpoint，需先训练：

```bash
python MM-PCQA-main/SFDA/train_src.py \
  --database WPC --target_database SJTU \
  --data_root /path/to/data/mm_pcqa_data/wpc \
  --test_data_root /path/to/data/mm_pcqa_data/sjtu \
  --epochs 30 --batch_size 2 --lr 0.001 \
  --img_length_read 6 --patch_length_read 6 --npoint 2048 \
  --save_path MM-PCQA-main/SFDA/trained_ckpt/source_model
```

3DTA/GMS 如确需重训源模型，参见 [3DTA-SFDA 说明](3DTA-PCQA-main/SFDA/README.md) 或运行对应 `train_src.py --help`。

## SFDA 适配

默认配置与论文一致：`E=6`、batch size `8`、Adam `lr=1e-4`（无 weight decay 和学习率衰减）；`lambda_rank=0.6`、`lambda_gc=0.4`、`lambda_ord=1.0`；`tau_gc=0.1`、`eta=0.5`、`rho=1/3`、`margin=0.1`；课程 `gamma_init=0.3`、`gamma_delta=0.1`；`M=2`。

### 3DTA

```bash
python 3DTA-PCQA-main/SFDA/adapt.py \
  --source_database WPC --target_database SJTU \
  --target_patch_root /path/to/data/sjtu/patch_72_10000 \
  --test_patch_root /path/to/data/sjtu/patch_72_10000 \
  --load_path 3DTA-PCQA-main/Baseline/WPC_model.pth \
  --save_path 3DTA-PCQA-main/SFDA/trained_ckpt/sfda \
  --patch_length_read 6 --norm_scope all
```

### GMS-3DQA

```bash
python GMS-3DQA-main/SFDA/adapt.py \
  --source_database WPC --target_database SJTU \
  --images_dir /path/to/data/qmm_data/sjtu/img \
  --test_images_dir /path/to/data/qmm_data/sjtu/img \
  --load_path GMS-3DQA-main/SFDA/trained_ckpt/source_model/WPC_fold_1_best.pth \
  --save_path GMS-3DQA-main/SFDA/trained_ckpt/sfda \
  --img_length_read 6 --norm_scope all
```

### MM-PCQA

```bash
python MM-PCQA-main/SFDA/adapt.py \
  --source_database WPC --target_database SJTU \
  --data_root /path/to/data/mm_pcqa_data/sjtu \
  --test_data_root /path/to/data/mm_pcqa_data/sjtu \
  --load_path MM-PCQA-main/SFDA/trained_ckpt/source_model/WPC_fold_1_best.pth \
  --save_path MM-PCQA-main/SFDA/trained_ckpt/sfda \
  --img_length_read 6 --patch_length_read 6 --norm_scope all
```

适配脚本会在每个 epoch 重新计算可靠性线索并划分可靠集，可靠集为空时跳过该阶段；每个 epoch 后打印测试集 SRCC/PLCC/KRCC/RMSE，并按最高 SRCC 保存：

```text
<save_path>/<source>_to_<target>_fold_<fold>_best.pth
<save_path>/<source>_to_<target>_fold_<fold>_best_proj.pth
```

主 checkpoint 用于推理；`_proj.pth` 仅用于辅助排序损失。

## 测试

```bash
# 3DTA（--patch_length_read 默认 None，即使用全部 patch）
python 3DTA-PCQA-main/SFDA/test.py \
  --database SJTU \
  --patch_root /path/to/data/sjtu/patch_72_10000 \
  --ckpt 3DTA-PCQA-main/SFDA/trained_ckpt/sfda/WPC_to_SJTU_fold_1_best.pth

# MM-PCQA
python MM-PCQA-main/SFDA/test.py \
  --database SJTU \
  --data_root /path/to/data/mm_pcqa_data/sjtu \
  --ckpt MM-PCQA-main/SFDA/trained_ckpt/sfda/WPC_to_SJTU_fold_1_best.pth \
  --img_length_read 6 --patch_length_read 6 --npoint 2048

# GMS-3DQA
python GMS-3DQA-main/SFDA/test.py \
  --source_database WPC --target_database SJTU \
  --images_dir /path/to/data/qmm_data/sjtu/img \
  --img_length_read 6
```

注意：GMS `test.py` 当前固定从 `GMS-3DQA-main/SFDA/trained_ckpt/source_model/{source_database}_fold_1_best.pth` 加载，适合评估源模型/NoAdapt；测试适配模型可先备份该文件，再将 `.../sfda/WPC_to_SJTU_fold_1_best.pth` 复制到该路径，或直接使用 `adapt.py` 打印的测试指标。
