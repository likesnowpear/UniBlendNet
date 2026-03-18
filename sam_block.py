import torch
import torch.nn as nn
import torch.nn.functional as F


class PyramidBranch(nn.Module):
    """
    Shared-weight pyramid branch:
    Conv -> ReLU -> Conv -> ReLU -> 1x1 Conv
    """
    def __init__(self, channels):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=1, padding=0, bias=True),
        )

    def forward(self, x):
        return self.net(x)


class SAM(nn.Module):
    """
    Semantic-Aligned Scale-Aware Module (SAM)

    Input : (B, C, H, W)
    Output: (B, C, H, W)
    """
    def __init__(self, channels, reduction=4):
        super().__init__()
        self.channels = channels

        # shared pyramid branch
        self.branch = PyramidBranch(channels)

        # dynamic fusion (GAP + MLP)
        hidden = max(channels // reduction, 8)
        self.mlp = nn.Sequential(
            nn.Linear(3 * channels, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, 3 * channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, h, w = x.shape

        # ---------- Pyramid context extraction ----------
        x0 = x
        x1 = F.interpolate(x, scale_factor=0.5, mode="bilinear", align_corners=False)
        x2 = F.interpolate(x, scale_factor=0.25, mode="bilinear", align_corners=False)

        y0 = self.branch(x0)
        y1 = self.branch(x1)
        y2 = self.branch(x2)

        y1 = F.interpolate(y1, size=(h, w), mode="bilinear", align_corners=False)
        y2 = F.interpolate(y2, size=(h, w), mode="bilinear", align_corners=False)

        # ---------- Dynamic scale-aware fusion ----------
        v0 = F.adaptive_avg_pool2d(y0, 1).view(b, c)
        v1 = F.adaptive_avg_pool2d(y1, 1).view(b, c)
        v2 = F.adaptive_avg_pool2d(y2, 1).view(b, c)

        v = torch.cat([v0, v1, v2], dim=1)  # (B, 3C)
        w_all = self.mlp(v).view(b, 3, c, 1, 1)

        w0, w1, w2 = w_all[:, 0], w_all[:, 1], w_all[:, 2]

        # ---------- Residual refinement ----------
        out = x + w0 * y0 + w1 * y1 + w2 * y2
        return out
