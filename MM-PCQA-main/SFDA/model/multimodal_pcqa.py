"""MM-PCQA-SFDA 模型：显式拆分为 extractor + regressor。

extractor:
    ResNet50 图像分支 + PointNet++ 点云分支 + 跨模态注意力融合，
    输出 4096 维融合特征 [B, 4096]。
regressor:
    原 CMA_fusion 中的 quality1 / quality2，输出 MOS。

forward 统一返回 ``(score, feat)``，与 GMS-SFDA / 3DTA-SFDA 对齐。
"""

import torch
import torch.nn as nn

from .backbones import pointnet2, resnet50
from .transformer import TransformerEncoderLayer_CMA


class MMExtractor(nn.Module):
    def __init__(self, pretrained_resnet=True):
        super(MMExtractor, self).__init__()
        self.img_inplanes = 2048
        self.pc_inplanes = 1024
        self.cma_planes = 1024
        self.img_backbone = resnet50(pretrained=pretrained_resnet)
        self.pc_backbone = pointnet2()
        self.linear1 = nn.Linear(self.img_inplanes, self.cma_planes)
        self.linear2 = nn.Linear(self.pc_inplanes, self.cma_planes)
        self.img_bn = nn.BatchNorm1d(self.cma_planes)
        self.pc_bn = nn.BatchNorm1d(self.cma_planes)
        self.encoder = TransformerEncoderLayer_CMA(
            d_model=self.cma_planes, nhead=8, dim_feedforward=2048,
            dropout=0.1)
        self.out_dim = self.cma_planes * 4

    def forward(self, img, pc):
        # 图像: [B, V, 3, H, W]
        if img.dim() == 4:
            img = img.unsqueeze(1)
        img_size = img.shape
        flat_img = img.reshape(-1, img_size[2], img_size[3], img_size[4])
        feat_img = self.img_backbone(flat_img)
        feat_img = torch.flatten(feat_img, 1)
        feat_img = feat_img.view(
            img_size[0], img_size[1], self.img_inplanes).mean(dim=1)

        # 点云 patch: [B, P, 3, N]
        if pc.dim() == 3:
            pc = pc.unsqueeze(1)
        pc_size = pc.shape
        flat_pc = pc.reshape(-1, pc_size[2], pc_size[3])
        feat_pc = self.pc_backbone(flat_pc)
        feat_pc = feat_pc.view(
            pc_size[0], pc_size[1], self.pc_inplanes).mean(dim=1)

        img = self.img_bn(self.linear1(feat_img))
        pc = self.pc_bn(self.linear2(feat_pc))

        img = img.unsqueeze(0)
        pc = pc.unsqueeze(0)
        img_a, pc_a = self.encoder(img, pc)
        feat = torch.cat((img, img_a, pc_a, pc), dim=2).squeeze(0)
        return feat


class MMRegressor(nn.Module):
    def __init__(self, cma_planes=1024):
        super(MMRegressor, self).__init__()
        self.quality1 = nn.Linear(cma_planes * 4, cma_planes * 2)
        self.quality2 = nn.Linear(cma_planes * 2, 1)

    def forward(self, feat):
        return self.quality2(self.quality1(feat))


class MM_PCQAnet(nn.Module):
    def __init__(self, pretrained_resnet=True):
        super(MM_PCQAnet, self).__init__()
        self.extractor = MMExtractor(pretrained_resnet=pretrained_resnet)
        self.regressor = MMRegressor()

    def forward(self, img, pc):
        feat = self.extractor(img, pc)
        score = self.regressor(feat).view(-1)
        return score, feat


def load_legacy_state_dict(model, state_dict):
    """兼容 baseline 的 ``img_backbone.* / pc_backbone.* / regression.*`` 键名。"""
    mapped = {}
    for key, value in state_dict.items():
        if key.startswith('module.'):
            key = key[len('module.'):]

        if key.startswith('regression.quality1'):
            new_key = 'regressor.' + key[len('regression.'):]
        elif key.startswith('regression.quality2'):
            new_key = 'regressor.' + key[len('regression.'):]
        elif key.startswith('regression.'):
            new_key = 'extractor.' + key[len('regression.'):]
        elif key.startswith('img_backbone.') or key.startswith('pc_backbone.'):
            new_key = 'extractor.' + key
        elif key.startswith('extractor.') or key.startswith('regressor.'):
            new_key = key
        else:
            new_key = key
        mapped[new_key] = value

    missing, unexpected = model.load_state_dict(mapped, strict=False)
    return missing, unexpected
