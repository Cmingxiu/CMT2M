import torch
import torch.nn as nn
import torch.nn.functional as F
from models.vq.resnet import Resnet1D


# =====================================
# 通道维 GCN
# =====================================
class ChannelGCN(nn.Module):
    """Graph Convolution along channel dimension."""
    def __init__(self, channels, dropout=0.1, bias=True):
        super().__init__()
        self.channels = channels
        self.att = nn.Parameter(
            0.01 * torch.ones(channels, channels) + 0.99 * torch.eye(channels)
        )
        self.proj = nn.Linear(channels, channels, bias=False)
        self.act = nn.LeakyReLU(0.1)
        self.drop = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(channels)
        if bias:
            self.bias = nn.Parameter(torch.zeros(channels))
        else:
            self.register_parameter("bias", None)

    def forward(self, x):
        # x: [B, C, T]
        B, C, T = x.shape
        A = (self.att + self.att.t()) / 2
        # A = F.softmax(A, dim=-1)        # 邻接矩阵对称化+归一化
        y = torch.matmul(self.att, x)          # [B, C, T]  通道间信息聚合
        y = self.proj(y.transpose(1, 2)).transpose(1, 2)
        y = self.act(y)
        y = self.drop(y) + x            # 残差连接
        if self.bias is not None:
            y = y + self.bias.view(1, C, 1)
        # # LayerNorm 按通道
        # y = self.norm(y.transpose(1, 2)).transpose(1, 2)
        return y


# =====================================
# 编码器：Encoder
# =====================================
class Encoder(nn.Module):
    def __init__(self,
                 input_emb_width=3,
                 output_emb_width=512,
                 down_t=2,
                 stride_t=2,
                 width=512,
                 depth=3,
                 dilation_growth_rate=3,
                 activation='relu',
                 norm=None):
        super().__init__()

        blocks = []
        filter_t, pad_t = stride_t * 2, stride_t // 2

        # Stem
        blocks.append(nn.Conv1d(input_emb_width, width, 3, 1, 1))
        blocks.append(nn.ReLU())

        # Downsampling Stages: (GCN + Conv + ResNet)
        for i in range(down_t):
            gcn = ChannelGCN(width)
            conv_block = nn.Sequential(
                nn.Conv1d(width, width, filter_t, stride_t, pad_t),
                Resnet1D(width, depth, dilation_growth_rate,
                         activation=activation, norm=norm),
            )
            blocks.extend([gcn, conv_block])

        # Final projection
        blocks.append(nn.Conv1d(width, output_emb_width, 3, 1, 1))
        self.model = nn.Sequential(*blocks)

    def forward(self, x):
        return self.model(x)


# =====================================
# 解码器：Decoder
# =====================================
class Decoder(nn.Module):
    def __init__(self,
                 input_emb_width=3,
                 output_emb_width=512,
                 down_t=2,
                 stride_t=2,
                 width=512,
                 depth=3,
                 dilation_growth_rate=3,
                 activation='relu',
                 norm=None):
        super().__init__()

        blocks = []
        # Stem
        blocks.append(nn.Conv1d(output_emb_width, width, 3, 1, 1))
        blocks.append(nn.ReLU())

        # Upsampling Stages: (GCN + ResNet + Upsample)
        for i in range(down_t):
            gcn = ChannelGCN(width)
            up_block = nn.Sequential(
                Resnet1D(width, depth, dilation_growth_rate,
                         reverse_dilation=True, activation=activation, norm=norm),
                nn.Upsample(scale_factor=stride_t, mode='nearest'),
                nn.Conv1d(width, width, 3, 1, 1),
            )
            blocks.extend([gcn, up_block])

        blocks.append(nn.Conv1d(width, width, 3, 1, 1))
        blocks.append(nn.ReLU())
        blocks.append(nn.Conv1d(width, input_emb_width, 3, 1, 1))
        self.model = nn.Sequential(*blocks)

    def forward(self, x):
        x = self.model(x)
        return x.permute(0, 2, 1)
