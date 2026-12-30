"""投影头 H：一个 256 维全连接层，后接 ReLU。

对应 main.tex 的实现细节：

    H(z) = ReLU(W z + b),  W ∈ R^{256 × d},  b ∈ R^{256}

它接在特征提取器 G^t 的池化特征之后，只用于在更低维的投影空间中
计算内容内与内容间两个排序损失。质量预测仍然由冻结的回归器 R^t
完成，因此该投影头不参与推理路径。
"""

import torch.nn as nn


class ProjectionHead(nn.Module):
    """z -> H(z)：Linear(in_dim, 256) + ReLU。"""

    def __init__(self, in_dim=768, out_dim=256):
        super().__init__()
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.net = nn.Sequential(
            nn.Linear(self.in_dim, self.out_dim),
            nn.ReLU(),
        )

    def forward(self, z):
        """z : (B, in_dim) -> (B, out_dim)"""
        return self.net(z)

    def extra_repr(self):
        return "in_dim={}, out_dim={}".format(self.in_dim, self.out_dim)
