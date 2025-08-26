import torch
import torch.nn as nn
from .utils import DropPath


class ConvBNGelu(nn.Module):
    def __init__(self,c_in,c_out,k,s):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c_in,c_out,k,s,k//2,bias=False),
            nn.BatchNorm2d(c_out),
            nn.GELU()
        )
    def forward(self,x):
        return self.net(x)
    
class MB(nn.Module):
    def __init__(self,dim_in,dim_out,mlp_ratio=4,prenorm=False,afternorm=True,k=3,stride=1):
        super().__init__()
        dim_mid = int(dim_in * mlp_ratio)
        self.net = nn.Sequential(
            nn.BatchNorm2d(dim_in) if prenorm else nn.Identity(),
            nn.Conv2d(dim_in, dim_mid, 1,bias=False),
            nn.BatchNorm2d(dim_mid),
            nn.GELU(),
            nn.Conv2d(dim_mid, dim_mid, k,stride,k//2,groups=dim_mid,bias=False),
            nn.BatchNorm2d(dim_mid),
            nn.GELU(),
            nn.Conv2d(dim_mid, dim_out, 1,bias=False),
            nn.BatchNorm2d(dim_out) if afternorm else nn.Identity()
        )
    def forward(self,x):
        x = self.net(x)
        return x

class ResidualMB(nn.Module):
    def __init__(self,dim_in,dim_out,mlp_ratio=4,prenorm=False,afternorm=True,k=3,stride=1,dropout=0.):
        super().__init__()
        dim_mid = int(dim_in * mlp_ratio)
        self.net = nn.Sequential(
            nn.BatchNorm2d(dim_in) if prenorm else nn.Identity(),
            nn.Conv2d(dim_in, dim_mid, 1,bias=False),
            nn.BatchNorm2d(dim_mid),
            nn.GELU(),
            nn.Conv2d(dim_mid, dim_mid, k,stride,1,groups=dim_mid,bias=False),
            nn.BatchNorm2d(dim_mid),
            nn.GELU(),
            nn.Conv2d(dim_mid, dim_out, 1,bias=False),
            nn.BatchNorm2d(dim_out) if afternorm else nn.Identity()
        )
        self.main = nn.Sequential(
            nn.MaxPool2d(k, stride, k//2) if stride > 1 else nn.Identity(),
            nn.Conv2d(dim_in, dim_out, 1, bias=False) if dim_in != dim_out else nn.Identity()
        )
        self.dropout = DropPath(dropout)
            
    def forward(self,x):
        return self.main(x) + self.dropout(self.net(x))
        
    
class ConvBlock(nn.Module):
    def __init__(self,dim,dropout=0.,mlp_ratio=4):
        super().__init__()
        self.conv = MB(dim,dim,mlp_ratio,False,True)
        self.mlp = MB(dim,dim,mlp_ratio,False,True)
        self.dropout = DropPath(dropout)
    def forward(self,x):
        x = x + self.dropout(self.conv(x))
        x = x + self.dropout(self.mlp(x))
        return x