"""3DTA-SFDA 模型：显式拆分为提取器 (extractor) 与回归器 (regressor)。

提取器 = 原 3DTA 中 adaptive_max_pool 之前的全部点云特征网络；
回归器 = 原 3DTA 末尾的 linear1/bn6/.../linear3 质量回归 MLP。

这样与 GMS-SFDA 的抽象一致：
    score, feat = model(x)
其中 ``feat`` 供旋转一致性 / 失真排序 / 三群对比损失使用，
``score`` 由冻结的回归器给出。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .util import sample_and_group


class Local_op(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(Local_op, self).__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=False)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.bn2 = nn.BatchNorm1d(out_channels)

    def forward(self, x):
        b, n, s, d = x.size()
        x = x.permute(0, 1, 3, 2)
        x = x.reshape(-1, d, s)
        batch_size, _, N = x.size()
        x1 = F.relu(self.bn1(self.conv1(x)))
        x2 = F.relu(self.bn2(self.conv2(x1)))
        x3 = F.adaptive_max_pool1d(x2, 1)
        x4 = x3.view(batch_size, -1)
        x_res = x4.reshape(b, n, -1).permute(0, 2, 1)
        return x_res


class SA_Layer(nn.Module):
    def __init__(self, channels):
        super(SA_Layer, self).__init__()
        self.q_conv = nn.Conv1d(channels, channels, 1, bias=False)
        self.k_conv = nn.Conv1d(channels, channels, 1, bias=False)
        self.q_conv.weight = self.k_conv.weight
        self.q_conv.bias = self.k_conv.bias

        self.v_conv = nn.Conv1d(channels, channels, 1)
        self.trans_conv = nn.Conv1d(channels, channels, 1)
        self.after_norm = nn.BatchNorm1d(channels)
        self.act = nn.ReLU()
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        x_q = self.q_conv(x).permute(0, 2, 1)
        x_k = self.k_conv(x)
        x_v = self.v_conv(x)
        energy = torch.bmm(x_q, x_k)
        attention = self.softmax(energy)
        attention = attention / (1e-9 + attention.sum(dim=1, keepdim=True))
        x_r = torch.bmm(x_v, attention)
        x_r = self.act(self.after_norm(self.trans_conv(x - x_r)))
        x = x + x_r
        return x


class Point_Transformer_Last(nn.Module):
    def __init__(self, args, channels=256):
        super(Point_Transformer_Last, self).__init__()
        self.args = args
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=1, bias=False)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=1, bias=False)
        self.conv3 = nn.Conv1d(channels, channels, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm1d(channels)
        self.conv4 = nn.Conv1d(channels, channels, kernel_size=1, bias=False)
        self.bn4 = nn.BatchNorm1d(channels)
        self.conv5 = nn.Conv1d(channels, channels, kernel_size=1, bias=False)
        self.bn5 = nn.BatchNorm1d(channels)
        self.conv6 = nn.Conv1d(channels, channels, kernel_size=1, bias=False)
        self.bn6 = nn.BatchNorm1d(channels)

        self.bn1 = nn.BatchNorm1d(channels)
        self.bn2 = nn.BatchNorm1d(channels)

        self.sa1 = SA_Layer(channels)
        self.sa2 = SA_Layer(channels)
        self.sa3 = SA_Layer(channels)
        self.sa4 = SA_Layer(channels)
        self.sa5 = SA_Layer(channels)
        self.sa6 = SA_Layer(channels)
        self.sa7 = SA_Layer(channels)
        self.sa8 = SA_Layer(channels)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))

        x1 = self.sa1(x) + x
        x11 = self.sa2(x1.permute(0, 2, 1)) + x1.permute(0, 2, 1)
        x11 = F.relu(self.bn3(self.conv3(x11)))

        x3 = self.sa5(x11) + x11
        x33 = self.sa6(x3.permute(0, 2, 1)) + x3.permute(0, 2, 1)
        x33 = F.relu(self.bn5(self.conv5(x33)))

        return torch.cat((x11, x33), dim=1)


class PctExtractor(nn.Module):
    """点云特征提取器：输出每个 patch 的 1024 维特征。"""

    def __init__(self, args):
        super(PctExtractor, self).__init__()
        self.args = args
        self.conv1 = nn.Conv1d(6, 64, kernel_size=1, bias=False)
        self.conv2 = nn.Conv1d(64, 1024, kernel_size=1,
                               stride=int(args.point_num / 256), bias=False)
        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(1024)
        self.gather_local_0 = Local_op(in_channels=128, out_channels=128)
        self.gather_local_1 = Local_op(in_channels=256, out_channels=256)
        self.transfomer = Point_Transformer_Last(args)
        self.conv_fuse1 = nn.Sequential(
            nn.Conv1d(1280, 256, kernel_size=1, bias=False),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(negative_slope=0.2))
        self.conv_fuse2 = nn.Sequential(
            nn.Conv1d(768, 1024, kernel_size=1, bias=False),
            nn.BatchNorm1d(1024),
            nn.LeakyReLU(negative_slope=0.2))
        self.out_dim = 1024

    def forward(self, x):
        # x: [B, 6, N]
        xyz = x[:, 0:3, :].permute(0, 2, 1)
        batch_size, _, _ = x.size()
        x = F.relu(self.bn1(self.conv1(x)))
        x_str = F.relu(self.bn2(self.conv2(x)))

        new_xyz, new_feature = sample_and_group(
            npoint=512, radius=0.15, neighbor=32, xyz=xyz, feature=x)
        feature_0 = self.gather_local_0(new_feature)

        new_xyz, new_feature = sample_and_group(
            npoint=256, radius=0.2, neighbor=32, xyz=new_xyz,
            feature=feature_0)
        feature_1 = self.gather_local_1(new_feature)

        feature_1 = self.conv_fuse1(torch.cat((feature_1, x_str), dim=1))
        x = self.transfomer(feature_1)
        x = self.conv_fuse2(torch.cat([x, feature_1], dim=1))
        x = F.adaptive_max_pool1d(x, 1).view(batch_size, -1)
        return x


class RegressionHead(nn.Module):
    """质量回归器：1024 维特征 -> 1 个 MOS 预测。"""

    def __init__(self, args):
        super(RegressionHead, self).__init__()
        self.linear1 = nn.Linear(1024, 512, bias=False)
        self.bn6 = nn.BatchNorm1d(512)
        self.dp1 = nn.Dropout(p=args.dropout)
        self.linear2 = nn.Linear(512, 256, bias=False)
        self.bn7 = nn.BatchNorm1d(256)
        self.dp2 = nn.Dropout(p=args.dropout)
        self.linear3 = nn.Linear(256, 1)

    def forward(self, x):
        x = F.leaky_relu(self.bn6(self.linear1(x)), negative_slope=0.2)
        x = self.dp1(x)
        x = F.leaky_relu(self.bn7(self.linear2(x)), negative_slope=0.2)
        x = self.dp2(x)
        return self.linear3(x)


class Pct_3DTA(nn.Module):
    """3DTA-SFDA 包装器。

    输入：
        x : [B, P, 6, N]（P 个 patch）或 [B, 6, N]（单 patch）
    输出：
        score : [B]
        feat  : [B, P, 1024]（P=1 时仍保留该维，便于统一池化）
    """

    def __init__(self, args):
        super(Pct_3DTA, self).__init__()
        self.extractor = PctExtractor(args)
        self.regressor = RegressionHead(args)

    def forward(self, x):
        single_patch = (x.dim() == 3)
        if single_patch:
            x = x.unsqueeze(1)
        b, p = x.shape[0], x.shape[1]
        flat = x.reshape(b * p, x.shape[2], x.shape[3])
        feat = self.extractor(flat)                 # [B*P, 1024]
        score = self.regressor(feat).view(b, p)     # [B, P]
        score = score.mean(dim=1)
        feat = feat.view(b, p, -1)
        return score, feat


# ---------------------------------------------------------------------------
# 旧版 baseline checkpoint 兼容：flat 键名 -> extractor./regressor. 前缀
# ---------------------------------------------------------------------------
_EXTRACTOR_PREFIXES = (
    'conv1', 'conv2', 'bn1', 'bn2', 'gather_local_0', 'gather_local_1',
    'transfomer', 'conv_fuse1', 'conv_fuse2',
)
_REGRESSOR_PREFIXES = (
    'linear1', 'bn6', 'dp1', 'linear2', 'bn7', 'dp2', 'linear3',
)


def load_legacy_state_dict(model, state_dict):
    """把 baseline / DataParallel 的 flat state_dict 映射到新结构。"""
    mapped = {}
    for key, value in state_dict.items():
        if key.startswith('module.'):
            key = key[len('module.'):]
        top = key.split('.', 1)[0]
        if top in _EXTRACTOR_PREFIXES:
            mapped['extractor.' + key] = value
        elif top in _REGRESSOR_PREFIXES:
            mapped['regressor.' + key] = value
        else:
            mapped[key] = value
    missing, unexpected = model.load_state_dict(mapped, strict=False)
    return missing, unexpected
