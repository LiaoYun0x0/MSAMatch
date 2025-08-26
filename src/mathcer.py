import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from kornia.utils.grid import create_meshgrid
from einops.einops import rearrange
from .networks.backbone import AttentionBlock,ProxyBackbone

EPSILON = 1e-6
        

class Refiner6x6(nn.Module):
    def __init__(self,window_size,d_model,d_head,mlp_ratio,**kwargs):
        super().__init__()
        self.window_size = window_size
        self.attn = AttentionBlock(d_model,d_head,mlp_ratio=mlp_ratio)
        self.dwc = nn.Conv2d(d_model,d_model,5,padding=1,groups=d_model)
        self.pred = nn.Sequential(
            nn.LayerNorm(2*d_model+window_size**2),
            nn.Linear(2*d_model+window_size**2,mlp_ratio*d_model,bias=False),
            nn.GELU(),
            nn.Linear(mlp_ratio*d_model,mlp_ratio*d_model),
            nn.Tanh(),
            nn.Linear(mlp_ratio*d_model,3)
        )

    def forward(self,x0,x1):
        x0,x1 = self.attn(x0,x1)
        x0 = rearrange(x0,'n (h w) d -> n d h w',h=self.window_size)
        x1 = rearrange(x1,'n (h w) d -> n d h w',h=self.window_size)
        score = torch.einsum('nchw,ncab->nhwab',x0,x1)
        x0_local = self.dwc(x0)
        x1_local = self.dwc(x1)
        x0 = torch.cat([
            x0[...,1:-1,1:-1],
            x0_local,
            rearrange(score,'n h w a b -> n (a b) h w')[...,1:-1,1:-1],
        ],dim=1)
        x1 = torch.cat([
            x1[...,1:-1,1:-1],
            x1_local,
            rearrange(score,'n h w a b -> n (h w) a b')[...,1:-1,1:-1]
        ],dim=1)
        x = rearrange(torch.cat([x0,x1],dim=0),'n c h w -> n (h w) c')
        logit = self.pred(x)
        return logit

class Refiner3x3(nn.Module):
    def __init__(self,window_size,d_model,d_head,mlp_ratio,**kwargs):
        super().__init__()
        self.window_size = window_size
        self.attn = AttentionBlock(d_model,d_head,mlp_ratio=mlp_ratio)
        self.dwc = nn.Conv2d(d_model,d_model,self.window_size,padding=0,groups=d_model)
        self.pred = nn.Sequential(
            nn.LayerNorm(2*d_model+window_size**2),
            nn.Linear(2*d_model+window_size**2,mlp_ratio*d_model,bias=False),
            nn.GELU(),
            nn.Linear(mlp_ratio*d_model,mlp_ratio*d_model),
            nn.Tanh(),
            nn.Linear(mlp_ratio*d_model,3)
        )

    def forward(self,x0,x1):
        x0,x1 = self.attn(x0,x1)
        score = torch.einsum('nld,nmd->nlm',x0,x1)
        x0_map = rearrange(x0,'n (h w) d -> n d h w',h=self.window_size)
        x1_map = rearrange(x1,'n (h w) d -> n d h w',h=self.window_size)
        x0_local = self.dwc(x0_map).flatten(start_dim=1)
        x1_local = self.dwc(x1_map).flatten(start_dim=1)
        x0 = torch.cat([x0[:,4],x0_local,score[:,4]],dim=1)
        x1 = torch.cat([x1[:,4],x1_local,score[...,4]],dim=1)
        x = torch.cat([x0,x1],dim=0)
        logit = self.pred(x)
        return logit
        

class Matcher(nn.Module):
    def __init__(self,config):
        super().__init__()
        self.backbone = ProxyBackbone(**config['model'])
        self.window_size = config['model']['window_sizes']
        self.W1 = self.window_size[0]
        self.W2 = self.window_size[1]
        self.register_buffer('wc1',create_meshgrid(self.W1, self.W1,False).flatten(start_dim=1,end_dim=2) - self.W1//2)
        dims = config['model']['dims']
        dim_conv_stem = config['model']['dim_conv_stem']
        self.refiner1 = Refiner6x6(window_size=self.W1,d_model=dims[0],d_head=32,mlp_ratio=4)
        self.refiner2 = Refiner3x3(window_size=self.W2,d_model=dim_conv_stem,d_head=32,mlp_ratio=2)
        self.decouple_cf = config['model']['decouple_coarse_fine']
    
    def forward(self,data):
        x = torch.cat([data['image0'],data['image1']],dim=0)
        features = self.backbone(x,decouple_coarse_fine=self.decouple_cf) 

        ################### start coarse match 8 #######################
        feature_c = rearrange(features['8'],'n c h w -> n (h w) c')
        w_d8 = features['8'].shape[-1]
        feature_c0, feature_c1 = torch.chunk(feature_c, chunks=2,dim=0)
        feature_c0_norm, feature_c1_norm = map(lambda feat: feat / feat.shape[-1]**.5,
                               [feature_c0, feature_c1])
        similarity_matrix = torch.einsum('nld,nsd->nls',feature_c0_norm, feature_c1_norm) / 0.1
        if 'mask0' in data:
            if data['mask0'].shape[-1] != w_d8:
                [mask0, mask1] = torch.nn.functional.interpolate(torch.stack([data['mask0'],data['mask1']], dim=0).float(),
                                                       (w_d8,w_d8),
                                                       mode='nearest',
                                                       recompute_scale_factor=False).bool() 
                weight = (mask0.flatten(-2)[..., None] * mask1.flatten(-2)[:, None]).float()
            else:
                weight = (data['mask0'].flatten(-2)[..., None] * data['mask1'].flatten(-2)[:, None]).float()
            similarity_matrix.masked_fill_(
                        ~weight.bool(),
                        -1e9)
        else:
            weight = None
        cf = torch.softmax(similarity_matrix, dim=1) * torch.softmax(similarity_matrix, dim=2)
        data['conf_pred'] = cf
        
        '''fine steps'''
        if 'b_ids' in data:
            # assert 'b_ids' in data, 'no fine stage'
            feature0_d2, feature1_d2 = torch.chunk(features['2'],chunks=2,dim=0)
            b,_,h,w = feature0_d2.shape
            b_ids = data['b_ids']
            coords0 = data['c0']
            coords1 = data['c1']
            coords0_windows = coords0[:,None,:] + self.wc1
            coords1_windows = coords1[:,None,:] + self.wc1 # (n, w**2, 2)
            
            if w == h:
                coords0_windows = coords0_windows / (w-1) * 2 - 1
                coords1_windows = coords1_windows / (w-1) * 2 - 1
            else:
                coords0_windows[...,0] = coords0_windows[...,0] / (w-1) * 2 - 1
                coords0_windows[...,1] = coords0_windows[...,1] / (h-1) * 2 - 1
                coords1_windows[...,0] = coords1_windows[...,0] / (w-1) * 2 - 1
                coords1_windows[...,1] = coords1_windows[...,1] / (h-1) * 2 - 1

            tokens0 = []
            tokens1 = []
            for i in range(b):
                mask = b_ids == i
                if torch.sum(mask) > 0:
                    tokens0.append(F.grid_sample(feature0_d2[[i]], coords0_windows[mask][None],padding_mode='zeros',align_corners=True)[0])
                    tokens1.append(F.grid_sample(feature1_d2[[i]], coords1_windows[mask][None],padding_mode='zeros',align_corners=True)[0])
            tokens0 = rearrange(torch.cat(tokens0, dim=1),'d n l -> n l d')
            tokens1 = rearrange(torch.cat(tokens1, dim=1),'d n l -> n l d')
            logit = self.refiner1(tokens0,tokens1)
            data['logit'] = logit




    def forward_test(self,data, thresh=0.2, high_thresh=0.5, topk=5,mode='lr'): 
        x = torch.cat([data['image0'],data['image1']],dim=0)
        device = x.device
        features = self.backbone(x,decouple_coarse_fine=self.decouple_cf) 
        
        w_d8 = features['8'].shape[-1]
        feature_c = rearrange(features['8'],'n c h w -> n (h w) c')
        feature_c0, feature_c1 = torch.chunk(feature_c, chunks=2,dim=0)
        feature_c0_norm, feature_c1_norm = map(lambda feat: feat / feat.shape[-1]**.5,
                               [feature_c0, feature_c1])
        
        similarity_matrix = torch.einsum('nld,nsd->nls',feature_c0_norm, feature_c1_norm) / 0.1
        if 'mask0' in data:
            if data['mask0'].shape[-1] != w_d8:
                [mask0, mask1] = torch.nn.functional.interpolate(torch.stack([data['mask0'],data['mask1']], dim=0).float(),
                                                       (w_d8,w_d8),
                                                       mode='nearest',
                                                       recompute_scale_factor=False).bool() 
                weight = (mask0.flatten(-2)[..., None] * mask1.flatten(-2)[:, None]).float()
            else:
                weight = (data['mask0'].flatten(-2)[..., None] * data['mask1'].flatten(-2)[:, None]).float()
            similarity_matrix.masked_fill_(
                        ~weight.bool(),
                        -1e9)
        
        cm = torch.softmax(similarity_matrix, dim=1) * torch.softmax(similarity_matrix, dim=2)

        mask = cm > thresh
        no_Nto1 = (cm == torch.max(cm, dim=1,keepdim=True)[0]) 
        no_1toN = (cm == torch.max(cm, dim=2,keepdim=True)[0])
        mask = mask * no_Nto1 * no_1toN
        coarse_score = cm[mask]
        bindex,qindex,rindex = torch.where(mask)
        
        if len(bindex) == 0:
            return torch.zeros((0,2),device=bindex.device),torch.zeros((0,2),device=bindex.device)
        
        coords0 = torch.stack([qindex % w_d8, torch.div(qindex,w_d8,rounding_mode='trunc')],dim=-1).float()
        coords1 = torch.stack([rindex % w_d8, torch.div(rindex,w_d8,rounding_mode='trunc')],dim=-1).float()

        feature0_d2, feature1_d2 = torch.chunk(features['2'],chunks=2,dim=0)
        
        b,c,h,w = feature0_d2.shape
        coords0 = (coords0 * 4).float() + 2
        coords1 = (coords1 * 4).float() + 2
        grid_coords = create_meshgrid(4,4,False,device).flatten(start_dim=1,end_dim=2) - 2
    
        coords0_windows = coords0[:,None,:] + self.wc1
        coords1_windows = coords1[:,None,:] + self.wc1 # (n, w**2, 2)
        if h == w:
            coords0_windows = coords0_windows / (w-1) * 2 - 1
            coords1_windows = coords1_windows / (w-1) * 2 - 1
        else:
            coords0_windows[...,0] = coords0_windows[...,0] / (w-1) * 2 - 1
            coords0_windows[...,1] = coords0_windows[...,1] / (h-1) * 2 - 1
            coords1_windows[...,0] = coords1_windows[...,0] / (w-1) * 2 - 1
            coords1_windows[...,1] = coords1_windows[...,1] / (h-1) * 2 - 1
        tokens0 = F.grid_sample(feature0_d2, coords0_windows[None],padding_mode='zeros',align_corners=True)
        tokens1 = F.grid_sample(feature1_d2, coords1_windows[None],padding_mode='zeros',align_corners=True)
        tokens0 = rearrange(tokens0[0],'d n l -> n l d')
        tokens1 = rearrange(tokens1[0],'d n l -> n l d')
        max_size = 10000
        num_match = len(tokens0)
        chunks = math.ceil(len(tokens0) / max_size)
        l0, l1 = [],[]
        for ci in range(chunks):
            _tokens0 = tokens0[ci*max_size:min((ci+1)*max_size,num_match)]
            _tokens1 = tokens1[ci*max_size:min((ci+1)*max_size,num_match)]
            _l0,_l1 = torch.chunk(self.refiner1(_tokens0,_tokens1), chunks=2, dim=0)
            l0.append(_l0)
            l1.append(_l1)
        logit = torch.cat([*l0,*l1],dim=0)
        offsets_pred = logit[...,:2] * self.W1 / 2
        var = torch.exp(logit[...,-1])
        offsets0, offsets1 = torch.chunk(offsets_pred,chunks=2,dim=0)
        var0,var1 = torch.chunk(var,chunks=2,dim=0)
        coords0_grid = coords0[:,None,:] + grid_coords + 0.5
        coords1_grid = coords1[:,None,:] + grid_coords + 0.5
        coords1_p = coords1[:,None] + offsets0
        coords0_p = coords0[:,None] + offsets1
        assert mode in ['bi', 'lr', 'rl']
        if mode == 'bi':
            coarse_score = torch.tile(coarse_score,(2,))
            coords0 = torch.cat([coords0_grid, coords0_p],dim=0)
            coords1 = torch.cat([coords1_p, coords1_grid],dim=0)
            local_var,_ = torch.sort(var,dim=-1)

            k = torch.ones_like(coarse_score) * (coarse_score < high_thresh) * topk
            local_var_thr = local_var[torch.arange(len(local_var)).long(),k.long()]
            mask = var <= local_var_thr[:,None]
            coords0 = coords0[mask]
            coords1 = coords1[mask]

        elif mode == 'lr':
            coords0 = coords0_grid
            coords1 = coords1_p
            local_var,_ = torch.sort(var0,dim=-1)
            k = torch.ones_like(coarse_score) * (coarse_score < high_thresh) * topk
            local_var = local_var[torch.arange(len(local_var)).long(),k.long()]
            mask = var0 <= local_var[:,None]
            coords0 = coords0[mask]
            coords1 = coords1[mask]
        else: # 'rl'
            coords0 = coords0_p
            coords1 = coords1_grid
            local_var,_ = torch.sort(var1,dim=-1)
            k = torch.ones_like(coarse_score) * (coarse_score < high_thresh) * topk
            local_var = local_var[torch.arange(len(local_var)).long(),k.long()]
            mask = var1 <= local_var[:,None]
            coords0 = coords0[mask]
            coords1 = coords1[mask]
        
        coords0 = coords0 * 2
        coords1 = coords1 * 2
        return coords0, coords1