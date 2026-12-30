# 3DTA-SFDA

与 `GMS-3DQA-main/SFDA` 使用同一套 D^2-PCQA 方法：旋转一致性 + 失真排序门 +
课程可靠集 + 三群序数对比。模型显式拆分为：

- `extractor`：点云特征网络，输出每个 patch 的 1024 维特征；
- `regressor`：原 3DTA 的 `linear1/bn6/.../linear3`，冻结后作为 `R^s`。

MOS 统一使用 0-1 标尺。

## 1. 生成旋转 / 失真 patch 输入

服务器路径默认 `/media/vcg8009/Data/xbx`：

```bash
cd /path/to/SFDA-main
python utils/prepare_sfda_3dta.py \
  --dataset_root /media/vcg8009/Data/xbx/data/sjtu \
  --views rotate1 rotate2 gaussian_low gaussian_high gpcc_low gpcc_high
```

输出：

```
/media/vcg8009/Data/xbx/data/sjtu/patch_72_10000_rotate1
/media/vcg8009/Data/xbx/data/sjtu/patch_72_10000_rotate2
/media/vcg8009/Data/xbx/data/sjtu/patch_72_10000_gaussian_low
...
```

本地小批量验证：

```bash
python utils/prepare_sfda_3dta.py \
  --dataset_root /mnt/f/xbx/data/sjtu --views rotate1 \
  --output_root /tmp/opencode/patch_rotate1 --limit 1 --num_workers 1
```

## 2. 源模型

直接使用 baseline 权重即可：

```bash
python 3DTA-PCQA-main/SFDA/adapt.py \
  --source_database WPC --target_database SJTU \
  --load_path 3DTA-PCQA-main/Baseline/WPC_model.pth
```

如需按 baseline 配置重新训练源模型：

```bash
python 3DTA-PCQA-main/SFDA/train_src.py \
  --database WPC --target_database SJTU \
  --patch_root /media/vcg8009/Data/xbx/data/wpc/patch_72_10000 \
  --test_patch_root /media/vcg8009/Data/xbx/data/sjtu/patch_72_10000 \
  --save_path 3DTA-PCQA-main/SFDA/trained_ckpt/source_model
```

## 3. SFDA 适配

```bash
python 3DTA-PCQA-main/SFDA/adapt.py \
  --source_database WPC --target_database SJTU \
  --target_patch_root /media/vcg8009/Data/xbx/data/sjtu/patch_72_10000 \
  --test_patch_root   /media/vcg8009/Data/xbx/data/sjtu/patch_72_10000 \
  --load_path 3DTA-PCQA-main/SFDA/trained_ckpt/source_model/WPC_fold_1_best.pth \
  --epochs 6 --train_batch_size 8 --lr 1e-4 --patch_length_read 6 \
  --norm_scope all
```

说明：

- `--patch_length_read 6`：适配时每样本随机取 6 个 patch（与 GMS 的 6 视图对齐）；
- `--eval_patch_length` 默认 `None`，即测试时使用全部 72 个 patch；
- 只更新提取器内所有 BN 层的 affine 参数与 256 维单层投影头；BN running stats
  与其他参数均冻结；
- 回归器始终冻结；默认 `E=6`、batch size 8、Adam 学习率 `1e-4`。

## 4. 测试

```bash
python 3DTA-PCQA-main/SFDA/test.py \
  --database SJTU \
  --patch_root /media/vcg8009/Data/xbx/data/sjtu/patch_72_10000 \
  --ckpt 3DTA-PCQA-main/SFDA/trained_ckpt/sfda/WPC_to_SJTU_fold_1_best.pth
```

本地 smoke test 可用 `--max_samples`、`--patch_length_read 1`、`--point_num 1024`
等参数快速跑通。
