import numpy as np
import torch.nn as nn
import torch
from torch.nn.parameter import Parameter
import torch
from torch import nn

class GraphConvolution(nn.Module):
    """
    adapted from : https://github.com/tkipf/gcn/blob/92600c39797c2bfb61a508e52b88fb554df30177/gcn/layers.py#L132
    """

    def __init__(self, in_features, out_features, bias=True, node_n=48, drop = 0.3):
        super(GraphConvolution, self).__init__()
        self.in_features = in_features
        self.out_features = out_features

        self.ln = nn.LayerNorm(in_features)
        self.weight = Parameter(torch.FloatTensor(in_features, out_features))
        # self.weight = nn.Linear(in_features, out_features)
        self.att = Parameter(torch.FloatTensor(0.01 + 0.99 * np.eye(node_n)))

        self.drop = nn.Dropout(drop)
        self.act = nn.LeakyReLU(negative_slope=0.1)

        if bias:
            self.bias = Parameter(torch.FloatTensor(out_features))
        else:
            self.register_parameter('bias', None)
        self.reset_parameters()

    def reset_parameters(self):
        # stdv = 1. / math.sqrt(self.weight.size(1))
        # self.weight.data.uniform_(-stdv, stdv)
        # self.att.data.uniform_(-stdv, stdv)
        torch.nn.init.xavier_normal_(self.weight)
        if self.bias is not None:
            # self.bias.data.uniform_(-stdv, stdv)
            self.bias.data.zero_()

    def forward(self, x):

        B, N, T = x.shape
        ys = self.ln(x)

        att = self.att.unsqueeze(0).expand(B, N, N)

        ys = torch.matmul(att, ys)
        y = torch.matmul(ys, self.weight)

        y = self.act(y)
        y = self.drop(y) + x

        if self.bias is not None:
            return y + self.bias
        else:
            return y

    def __repr__(self):
        return self.__class__.__name__ + ' (' \
               + str(self.in_features) + ' -> ' \
               + str(self.out_features) + ')'