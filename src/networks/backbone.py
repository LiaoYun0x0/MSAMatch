import torch
from torch import nn
import torch.nn.functional as F
from einops import rearrange
from timm.models.layers import DropPath

from xformers.ops import memory_efficient_attention
from .utils import *
from .networks import ConvBNGelu,MB,ResidualMB,ConvBlock

        
class AttentionLayer(nn.Module):
    def __init__(self,d_model,d_head,dropout=0.0,mlp_ratio=4,**kwargs):
        super().__init__()
        self.d_model = d_model
        self.d_head = d_head
        self.nhead = self.d_model // self.d_head
        
        self.pre_norm = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.GELU()
        )
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        
        self.merge = nn.Sequential(
            nn.Linear(d_model, d_model),
        )
        
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model*mlp_ratio),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model*mlp_ratio,d_model),
            nn.Dropout(dropout)
        )
        self.dropout = DropPath(dropout)
        
    def forward(self, x0,x1,mask0=None,mask1=None):
        '''
        x0,x1: [n, l, d]
        mask0,mask1: [n, l]
        '''
        _x0,_x1 = self.pre_norm(x0), self.pre_norm(x1)
        q = self.q_proj(_x0)
        k = self.k_proj(_x1)
        v = self.v_proj(_x1)
        
        q,k,v = map(lambda x : rearrange(x,'n l (h d) -> n l h d',h=self.nhead),[q,k,v])
        message = memory_efficient_attention(q.bfloat16().contiguous(),k.bfloat16().contiguous(),v.bfloat16().contiguous()).float()
        message = rearrange(message,'n l h d -> n l (h d)')
        
        x = x0 + self.dropout(self.merge(message))
        x = x + self.dropout(self.mlp(x))
        return x
    
class AttentionBlock(nn.Module):
    def __init__(self,d_model,d_head,dropout=0.0,mlp_ratio=4):
        super().__init__()
        self.self_attn = AttentionLayer(d_model, d_head,dropout,mlp_ratio)
        self.cross_attn = AttentionLayer(d_model, d_head,dropout,mlp_ratio)
        
    def forward(self, x0,x1):
        x0, x1 = self.self_attn(x0,x0), self.self_attn(x1,x1)
        x0, x1 = self.cross_attn(x0, x1), self.cross_attn(x1,x0)
        return x0, x1

class MultiDWC(nn.Module):
    def __init__(self,d_model,ks = [3,5,7]):
        super().__init__()
        self.ks = ks
        self.scale_conv = nn.Conv2d(d_model,len(ks),1)
        for k in ks:
            self.register_module('dwc{}'.format(k), nn.Conv2d(d_model,d_model,k,1,k//2,groups=d_model))
        self.merge = nn.Sequential(
            nn.BatchNorm2d(d_model),
            nn.GELU(),
            nn.Conv2d(d_model,d_model,1,bias=False)
        )
    def forward(self,x):
        fs = []
        scales = torch.softmax(self.scale_conv(x),dim=1)
        for i,k in enumerate(self.ks):
            fs.append(scales[:,[i]] * getattr(self,'dwc{}'.format(k))(x))
        return self.merge(sum(fs))
        
    
class HybridAttentionLayerV3(nn.Module):
    def __init__(self,d_model,d_head,dropout=0.0,mlp_ratio=4,**kwargs):
        super().__init__()
        self.hybrid = False
        self.d_model = d_model
        self.d_head = d_head
        self.nhead = self.d_model // self.d_head
        self.local_w = 5
        self.pre_normact = nn.Sequential(
            nn.BatchNorm2d(d_model),
            nn.GELU()
        )
        self.q_proj = nn.Conv2d(d_model, d_model, 1,1)   
        self.k_proj = nn.Conv2d(d_model, d_model, 1,1)  
        self.v_proj = nn.Conv2d(d_model, d_model, 1,1) 
        self.merge = nn.Conv2d(d_model, d_model, 1)
        self.dwc = MultiDWC(d_model)
        self.dropout = DropPath(dropout)
        if 'use_rope' in kwargs and kwargs['use_rope'] == True:
            self.register_module('rope',RotaryPositionEmbedding2DAdd(d_head,method='add_theta'))
        self.mlp = MB(d_model,d_model,mlp_ratio,False,True)
    def forward(self, x0, x1, mask0=None, mask1=None):
        '''
        x0,x1: [N, C, H, W]
        mask0,mask1: [N, (H W)]
        '''
        b,d,h,w = x0.shape
        _x0,_x1 = self.pre_normact(x0),self.pre_normact(x1)
        q_map = self.q_proj(_x0)
        k = self.k_proj(_x1)
        v = self.v_proj(_x1)
        q,k,v = map(lambda x:rearrange(x,'n (heads c) h w -> n heads c h w',heads=self.nhead),[q_map,k,v])
        f_global = rearrange(self.global_attention(q,k,v), 'n (h w) heads c -> n (heads c) h w', h=h)
        f_local = self.dwc(q_map)
        f_global = f_global + f_local
        x = x0 + self.dropout(self.merge(f_global.contiguous()))
        x = x + self.dropout(self.mlp(x))
        return x

    def global_attention(self,q,k,v):
        '''
        flash attn
        q,k,v: [n, heads, d_head, h, w]
        '''
        if hasattr(self,'rope'):
            q = self.rope(q)
            k = self.rope(k)
        q,k,v = map(lambda x:rearrange(x,'n heads c h w -> n (h w) heads c',heads=self.nhead),[q,k,v])
        # x = flash_attn_func(q.bfloat16(),k.bfloat16(),v.bfloat16()).float()
        x = memory_efficient_attention(q.bfloat16().contiguous(),k.bfloat16().contiguous(),v.bfloat16().contiguous()).float()
        return x

class ProxyAttentionBlockV5(nn.Module):
    def __init__(self,d_model,d_head,dropout=0.0,mlp_ratio=4,**kwargs):
        super().__init__()
        self.attention_self = HybridAttentionLayerV3(d_model, d_head, dropout, mlp_ratio,**kwargs)
        self.attention_cross = HybridAttentionLayerV3(d_model, d_head, dropout, mlp_ratio,**kwargs)
        self.attention_qr = AttentionLayer(d_model, d_head, dropout, mlp_ratio,**kwargs)
        self.attention_proxy = AttentionLayer(d_model, d_head, dropout, mlp_ratio,**kwargs)

    def forward(self,x0,x1,z):
        n,d,h,w = x0.shape
        s = z.shape[1]
        k = round(h*w / z.shape[1] * 1)
        x0, x1 = map(lambda x:rearrange(x,'n c h w -> n (h w) c'), [x0,x1])
        
        x = torch.cat([x0,x1],dim=1)
        z,x = self.attention_proxy(z,x),self.attention_proxy(x,z)
        x0,x1 = torch.chunk(x,chunks=2,dim=1)


        score_z_x0 = torch.einsum('nsd,nld->nsl',z,x0).detach()
        score_z_x1 = torch.einsum('nsd,nld->nsl',z,x1).detach()
        # for each z, find the topk similar token index in x0,x1
        _,topk_z_x0 = torch.topk(score_z_x0,k=k,dim=-1) # (n, s, k)
        _,topk_z_x1 = torch.topk(score_z_x1,k=k,dim=-1) # (n, s, k)

        x0_clone = x0.clone()[:,None].tile(1,s,1,1)
        x1_clone = x1.clone()[:,None].tile(1,s,1,1)
        topk_z_x0 = topk_z_x0.unsqueeze(-1).expand(-1,-1,-1,d)
        topk_z_x1 = topk_z_x1.unsqueeze(-1).expand(-1,-1,-1,d)
        x0_s = torch.gather(x0_clone,2,topk_z_x0)
        x1_s = torch.gather(x1_clone,2,topk_z_x1)
        xs = rearrange(torch.cat([x0_s,x1_s],dim=2), 'n s k d -> (n s) k d')
        xs = rearrange(self.attention_qr(xs,xs),'(n s) k d -> n s k d',n=n)
        x0_s,x1_s = torch.chunk(xs,dim=2,chunks=2)
        x0 = x0_clone.scatter(2,topk_z_x0,x0_s).mean(1)
        x1 = x1_clone.scatter(2,topk_z_x1,x1_s).mean(1)
        x0, x1 = map(lambda x:rearrange(x,'n (h w) c -> n c h w',h=h), [x0,x1])
        x0,x1 = self.attention_self(x0,x0), self.attention_self(x1,x1)
        x0,x1 = self.attention_cross(x0,x1), self.attention_cross(x1,x0)
        return x0, x1, z


class Ablation_without_rt(nn.Module):
    def __init__(self,d_model,d_head,dropout=0.0,mlp_ratio=4,**kwargs):
        super().__init__()
        self.attention_self = HybridAttentionLayerV3(d_model, d_head, dropout, mlp_ratio,**kwargs)
        self.attention_cross = HybridAttentionLayerV3(d_model, d_head, dropout, mlp_ratio,**kwargs)

    def forward(self,x0,x1):
        x0,x1 = self.attention_self(x0,x0), self.attention_self(x1,x1)
        x0,x1 = self.attention_cross(x0,x1), self.attention_cross(x1,x0)
        return x0, x1


        return x0, x1, z
    
class ConvFeatureExtractor(nn.Module):
    def __init__(
        self,
        dim_conv_stem = 64,
        dims=[128,192,256],
        depths=[2,2,2],
        mbconv_expansion_rate = [1,1,2,3],
        in_chans = 3,
    ):
        super().__init__()

        self.conv_stem = nn.Sequential(
            ConvBNGelu(in_chans, dim_conv_stem, 3, 1),
            ConvBNGelu(dim_conv_stem, dim_conv_stem, 3, 1),
        )
        self.maxpool = nn.MaxPool2d(2,2)
        self.num_stages = len(dims)

        self.d0 = nn.Sequential(
                ConvBNGelu(dim_conv_stem, dims[0], 3, 1),
                ConvBNGelu(dims[0], dims[0], 3, 1),
            ) if depths[0] == 0 else \
            nn.Sequential(
                *([ResidualMB(dim_conv_stem, dims[0],stride=1,mlp_ratio=1)] + \
                [ConvBlock(dims[0],mlp_ratio=mbconv_expansion_rate[0]) for _ in range(depths[0])])
            )
        
        self.d1 = nn.Sequential(
            *([ResidualMB(dims[0], dims[1],stride=2,mlp_ratio=1)] + \
            [ConvBlock(dims[1],mlp_ratio=mbconv_expansion_rate[1]) for _ in range(depths[1])])
        )
        self.d2 = nn.Sequential(
            *([ResidualMB(dims[1], dims[2],stride=2,mlp_ratio=1)] + \
            [ConvBlock(dims[2],mlp_ratio=mbconv_expansion_rate[2]) for _ in range(depths[2])])
        )
 
    def forward(self, x):
        outputs = {}
        x0 = self.conv_stem(x)
        outputs['1'] = x0
        x1 = self.maxpool(x0)
        x1 = self.d0(x1)
        outputs['2'] = x1
        x2 = self.d1(x1)
        outputs['4'] = x2
        x3 = self.d2(x2)
        outputs['8'] = x3
        return outputs

class FeatureExtractor(nn.Module):
    def __init__(
        self,
        dim_conv_stem = 64,
        dims=[128,192,256],
        depths=[2,2,2],
        mbconv_expansion_rate = [1,1,2,3],
        in_chans = 3,
    ):
        super().__init__()
        self.cnn = ConvFeatureExtractor(
            dim_conv_stem = dim_conv_stem,
            dims=dims,
            depths=depths,
            mbconv_expansion_rate = mbconv_expansion_rate,
            in_chans = in_chans,
        )
        self.dino = torch.hub.load('/home/inspur/.cache/torch/hub/facebookresearch_dinov2_main', 'dinov2_vitl14_reg',
                            pretrained='/home/inspur/.cache/torch/hub/checkpoints/dinov2_vitl14_reg_pretrain.pth',
                            source='local')
        self.dino.requires_grad_(False)
        self.dino.eval()
        self.proj = nn.Conv2d(1024,dims[-1],1,1)
        self.proj_token = nn.Linear(1024,dims[-1])
    
    def train(self,mode:bool = True):
        self.cnn.train(mode)
        self.proj.train(mode)
    
    def forward(self,x,new_size = 600):
        outputs = self.cnn(x)
        with torch.no_grad():
            new_size = round(new_size / 14) * 14
            f = self.dino.forward_features(
                    F.interpolate(x,size=(new_size,new_size),mode='bilinear',align_corners=True),
                )
            token = f['x_norm_patchtokens'].detach()
            proxytoken = torch.cat([f['x_norm_clstoken'][:,None], f['x_norm_regtokens']], dim=1)
            del f
            token = rearrange(token,'n (h w) d -> n d h w',h=int(new_size//14)).contiguous()
        outputs['proxytoken'] = self.proj_token(rearrange(proxytoken,'(p n) l d -> n (p l) d',p=2))
        x1 = self.proj(token)
        outputs['32'] = x1
        return outputs
    

class ProxyBackbone(nn.Module):
    def __init__(
        self,
        *,
        dim_conv_stem = 64,
        dims=[128,192,256],
        depths=[2,2,2],
        d_spatial = 32,
        mbconv_expansion_rate = [1,1,2,3],
        dropout = 0.1,
        in_chans = 1,
        attn_depth = 4,
        max_shape=(480,480),
        pe=None,
        **kwargs
    ):
        super().__init__()     
        self.feature_extractor = FeatureExtractor(
            dim_conv_stem = dim_conv_stem,
            dims=dims,
            depths=depths,
            mbconv_expansion_rate = mbconv_expansion_rate,
            in_chans = in_chans,
        )  
        self.u2 = nn.ModuleList([
            nn.Conv2d(dims[0], dims[1], 1,bias=False),
            nn.Sequential(
                ConvBNGelu(dims[1], dims[1], 3, 1),
                nn.Conv2d(dims[1], dims[0], 3,1,1,bias=False)
            )
        ])
        self.u4 = nn.ModuleList([
            nn.Conv2d(dims[1], dims[2], 1,bias=False),
            nn.Sequential(
                ConvBNGelu(dims[2], dims[2], 3, 1),
                nn.Conv2d(dims[2], dims[1], 3,1,1,bias=False)
            )
        ])

        self.attn = nn.Sequential()
        for i in range(attn_depth):    
            params = {
                "d_model" : dims[-1],
                "d_head" : d_spatial,
                "dropout" : dropout,
                "mlp_ratio" : mbconv_expansion_rate[3],
                "depth": i
            }
            self.attn.append(eval(kwargs['attn_name'])(**params,**kwargs))
        
        self.proj = nn.ModuleDict(
            {
                "8" : nn.Conv2d(dims[2],dims[2],1),
                "2" : nn.Conv2d(dims[0],dims[0],1),
                "1" : nn.Conv2d(dim_conv_stem,dim_conv_stem,1),
                "2to1" : nn.Conv2d(dims[0],dim_conv_stem,1),
            }
        )

        if 'num_proxytoken' in kwargs:
            self.proxy_token = nn.Parameter(torch.randn(1,kwargs['num_proxytoken'],dims[2]))
        else:
            self.proxy_token = nn.Parameter(torch.randn(1,512,dims[2]))
        
        if pe is None:
            self.pe = None
        elif pe == 'std_pe':
            self.pe = PositionEncodingSine(dims[-1],max_shape=(max_shape[0]//8,max_shape[1]//8))
        elif pe == 'norm_pe':
            self.pe = PositionEncodingSineNorm(dims[-1],max_shape=(max_shape[0]//8,max_shape[1]//8))
        elif pe == 'pos_pe':
            self.pe = PosEmb(dims[-1],d_spatial,dropout,'linear',mbconv_expansion_rate[3])
        else:
            raise NotImplementedError(pe)
    
    def forward(self, x, decouple_coarse_fine=False):
        features = self.feature_extractor(x)
        outputs = {}
        feature_dino_upsample = F.interpolate(features['32'],features['8'].shape[-2:],mode='bilinear',align_corners=True)
        x_8 = features['8'] + feature_dino_upsample
        x0_8, x1_8 = torch.chunk(self.pe(x_8),chunks=2,dim=0)
        z = features['proxytoken']
        for i,attn_block in enumerate(self.attn):
            x0_8, x1_8,z = attn_block(x0_8,x1_8,z)
            # x0_8, x1_8 = attn_block(x0_8,x1_8)

        outputs['z'] = z
        x_8 = torch.cat([x0_8,x1_8],dim=0)
        outputs['8'] = self.proj['8'](x_8)

        x_8_up = F.interpolate(x_8.detach() if decouple_coarse_fine else x_8, scale_factor=2., mode='bilinear', align_corners=True)
        x_4 = self.u4[1](self.u4[0](features['4'].detach() if decouple_coarse_fine else features['4']) + x_8_up)
        x_4_up = F.interpolate(x_4, scale_factor=2., mode='bilinear', align_corners=True)
        x_2 = self.u2[1](self.u2[0](features['2'].detach() if decouple_coarse_fine else features['2']) + x_4_up)
        outputs['2'] = self.proj['2'](x_2)
        outputs['1'] = self.proj['1'](features['1'].detach() + F.interpolate(self.proj['2to1'](x_2.detach()),features['1'].shape[-2:],mode='bilinear',align_corners=True))
        
        return outputs
    
    def forward_for_best1(self, x, decouple_coarse_fine=False):
        features = self.feature_extractor(x)
        outputs = {}
        x_8 = features['8'] + F.interpolate(features['32'],features['8'].shape[-2:],mode='bilinear',align_corners=True)
        x0_8, x1_8 = torch.chunk(self.pe(x_8),chunks=2,dim=0)
        z = features['proxytoken']
        for i,attn_block in enumerate(self.attn):
            x0_8, x1_8, z = attn_block(x0_8,x1_8,z)

        outputs['z'] = z
        x_8 = torch.cat([x0_8,x1_8],dim=0)
        outputs['8'] = self.proj['8'](x_8)
        x_8_up = F.interpolate(x_8.detach() if decouple_coarse_fine else x_8, scale_factor=2., mode='bilinear', align_corners=True)
        x_4 = self.u4[1](self.u4[0](features['4'].detach() if decouple_coarse_fine else features['4']) + x_8_up)
        x_4_up = F.interpolate(x_4, scale_factor=2., mode='bilinear', align_corners=True)
        x_2 = self.u2[1](self.u2[0](features['2'].detach() if decouple_coarse_fine else features['2']) + x_4_up)
        outputs['2'] = self.proj['2'](x_2)
        outputs['1'] = self.proj['1'](features['1'] + F.interpolate(self.proj['2to1'](x_2),features['1'].shape[-2:],mode='bilinear',align_corners=True))
        return outputs