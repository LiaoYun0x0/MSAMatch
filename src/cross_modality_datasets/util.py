import pywt
import numpy as np
import torch
from kornia.utils.grid import create_meshgrid
import copy
from einops import repeat

def sar_denoise_wavelet(img):
    log_img = np.log(img*1.0 + 1e-6)
    
    # 小波分解与阈值处理
    coeffs = pywt.wavedec2(log_img, 'bior6.8', level=3)
    threshold = np.std(coeffs[-1]) * np.sqrt(2 * np.log(log_img.size))
    coeffs_thresh = [pywt.threshold(c, threshold, mode='soft') for c in coeffs]
    
    
    all_levels = []
    for co in coeffs_thresh:
        level = []
        for _co in co:
            level.append(_co)
        all_levels.append(level)
    # 重构与指数变换
    denoised_log = pywt.waverec2(all_levels, 'bior6.8')
    denoised_img = np.exp(denoised_log) - 1e-6
    
    # 裁剪并转为8位
    denoised_img = np.clip(denoised_img, 0, 255).astype(np.uint8)
    return denoised_img

def warp_kpts(kpts, M0, M1,size=512):
    device = kpts.device
    if len(kpts.shape) == 2:
        homogeneous_kpts = torch.cat([kpts, torch.ones(len(kpts), 1).to(device)],dim=-1)
        w_pts = homogeneous_kpts @ torch.linalg.inv(M0).T
        w_pts = w_pts @ M1.T
        
    elif len(kpts.shape) == 3:
        homogeneous_kpts = torch.cat([kpts, torch.ones(kpts.shape[0],kpts.shape[1], 1).to(device)],dim=-1)
        w_pts = homogeneous_kpts @ torch.linalg.inv(M0).transpose(1,2)
        w_pts = w_pts @ M1.transpose(1,2) 
    else:
        raise NotImplementedError("error")
    w_pts = w_pts[...,:2] / w_pts[...,[-1]]
    mask = (w_pts[...,0] >= 0) & (w_pts[...,0] < size) & (w_pts[...,1] >= 0) & (w_pts[...,1]<size)
    return w_pts, mask



@torch.no_grad()
def mask_pts_at_padded_regions(grid_pt, mask):
    """For megadepth dataset, zero-padding exists in images"""
    mask = repeat(mask, 'n h w -> n (h w) c', c=2)
    grid_pt[~mask.bool()] = 0
    return grid_pt

def build_label(data,scale=8,radius1=3,radius2=1.5,matches_per_sample=1000):
    device = data['image0'].device
    N, _, H0, W0 = data['image0'].shape
    _, _, H1, W1 = data['image1'].shape
    
    h0, w0, h1, w1 = map(lambda x: x // scale, [H0, W0, H1, W1])

    
    grid_pt0_c = create_meshgrid(h0, w0, False, device).reshape(1, h0*w0, 2).repeat(N, 1, 1)    # [N, hw, 2]
    grid_pt0_i = grid_pt0_c * scale + 3.99
    grid_pt1_c = create_meshgrid(h1, w1, False, device).reshape(1, h1*w1, 2).repeat(N, 1, 1)
    grid_pt1_i = grid_pt1_c * scale + 4
    '''
    to satisfy loop consistency.
    x1 = int(((8*x0 + z0) + off) / 8) = int(x0 + z0/8 + off/8)
    x0' = int(x1+ z1/8 - off/8)
    generally, z0 = z1 = 4
    but when off is divisible by 4, for example 4,
    x1 = x0 + 1
    x0` = x0 + 1 != x0
    so to avoid this, set z0 <- 3.99, z1 <- 4.
    (z0 <- 4, z1 <- 3.99) also works. 
    '''

    if 'mask0' in data:
        [mask0, mask1] = torch.nn.functional.interpolate(torch.stack([data['mask0'],data['mask1']], dim=0).float(),
                                                       scale_factor=0.125,
                                                       mode='nearest',
                                                       recompute_scale_factor=False).bool()
        grid_pt0_i = mask_pts_at_padded_regions(grid_pt0_i, mask0)
        grid_pt1_i = mask_pts_at_padded_regions(grid_pt1_i, mask1)

    w_pt0_i, _ = warp_kpts(grid_pt0_i, data['M0'], data['M1'], W1)
    w_pt1_i, _ = warp_kpts(grid_pt1_i, data['M1'], data['M0'], W0)
    # mask = m0 & m1
    w_pt0_c = w_pt0_i / scale
    w_pt1_c = w_pt1_i / scale

    # 3. check if mutual nearest neighbor
    w_pt0_c_round = w_pt0_c[:, :, :].long()
    nearest_index1 = w_pt0_c_round[..., 0] + w_pt0_c_round[..., 1] * w1
    w_pt1_c_round = w_pt1_c[:, :, :].long()
    nearest_index0 = w_pt1_c_round[..., 0] + w_pt1_c_round[..., 1] * w0

    def out_bound_mask(pt, w, h):
        return (pt[..., 0] < 0) + (pt[..., 0] >= w) + (pt[..., 1] < 0) + (pt[..., 1] >= h)
    nearest_index1[out_bound_mask(w_pt0_c_round, w1, h1)] = 0
    nearest_index0[out_bound_mask(w_pt1_c_round, w0, h0)] = 0


    loop_back = torch.stack([nearest_index0[_b][_i] for _b, _i in enumerate(nearest_index1)], dim=0)
    correct_0to1 = loop_back == torch.arange(h0*w0, device=device)[None].repeat(N, 1)
    correct_0to1[:, 0] = False  # ignore the top-left corner of the left image
    correct_0to1[nearest_index1==0] = False # ignore the top-left corner of the right image
    

    # 4. construct a gt conf_matrix
    conf_matrix_gt = torch.zeros(N, h0*w0, h1*w1, device=device)
    b_ids, i_ids = torch.where(correct_0to1 != 0)
    j_ids = nearest_index1[b_ids, i_ids]

    conf_matrix_gt[b_ids, i_ids, j_ids] = 1
    data.update({'conf_matrix_gt': conf_matrix_gt})
    
    
    if len(b_ids) > 0:
        keep_b_ids, keep_i_ids, keep_j_ids = [],[],[]
        for i in range(N):
            batch_mask = (b_ids == i)
            num_matches = torch.sum(batch_mask)
            if num_matches > matches_per_sample:
                select_index = torch.randperm(num_matches)[:matches_per_sample]
                keep_b_ids.append(b_ids[batch_mask][select_index])
                keep_i_ids.append(i_ids[batch_mask][select_index])
                keep_j_ids.append(j_ids[batch_mask][select_index])
            else:
                keep_b_ids.append(b_ids[batch_mask])
                keep_i_ids.append(i_ids[batch_mask])
                keep_j_ids.append(j_ids[batch_mask])
        b_ids = torch.cat(keep_b_ids, dim=0)
        i_ids = torch.cat(keep_i_ids, dim=0)
        j_ids = torch.cat(keep_j_ids, dim=0)

        coords0_d8 = torch.stack([i_ids % w0, torch.div(i_ids, w0,rounding_mode='trunc')],dim=1)
        coords1_d8 = torch.stack([j_ids % w0, torch.div(j_ids, w0,rounding_mode='trunc')],dim=1)
        c0_d2 = (coords0_d8 + 0.5) * 4
        c1_d2 = (coords1_d8 + 0.5) * 4
        window_coords = create_meshgrid(4,4,False,device).flatten(start_dim=1,end_dim=2) + 0.5
        coords0_d2_window = coords0_d8[:,None,:] * 4 + window_coords
        coords1_d2_window = coords1_d8[:,None,:] * 4 + window_coords
        
        coords0_d2_window_i = (coords0_d2_window) * 2
        coords1_d2_window_i = (coords1_d2_window) * 2

        center0_i = (c0_d2[:,None]) * 2
        center1_i = (c1_d2[:,None]) * 2
        
        m0 = []
        m1 = []
        w_coords0_i = []
        w_coords1_i = []
        for i in range(N):
            m = (b_ids == i)
            _w_coords0_i,_m0 = warp_kpts(coords0_d2_window_i[m], data['M0'][[i]], data['M1'][[i]])
            m0.append(_m0)
            w_coords0_i.append(_w_coords0_i)
            _w_coords1_i,_m1 = warp_kpts(coords1_d2_window_i[m], data['M1'][[i]], data['M0'][[i]])
            w_coords1_i.append(_w_coords1_i)
            m1.append(_m1)
        w_coords0_i = torch.cat(w_coords0_i,dim=0)
        w_coords1_i = torch.cat(w_coords1_i,dim=0)
        delta0 = (w_coords0_i - center1_i) / 2
        delta1 = (w_coords1_i - center0_i) / 2
        delta = torch.cat([delta0, delta1],dim=0) / radius1
        m0 = torch.cat(m0,dim=0) 
        m1 = torch.cat(m1,dim=0)
        warp_m = torch.cat([m0,m1],dim=0)
        
        data.update({
            'b_ids': b_ids,
            'c0' : c0_d2,
            'c1' : c1_d2,
            'offsets': delta,
            'm' : warp_m,
        })

    else:
        print('no coarse mathches')


def build_label_loftr(data,device,size=512):
    H = W = size // 8
    n,c,h,w = data['image0'].shape
    src_pts_coarse = create_meshgrid(H,W,False,device).reshape(1,-1,2).repeat(n,1,1)
    src_pts_i = src_pts_coarse * 8
    src_pts = torch.cat([src_pts_i, torch.ones(n,H*W,1).to(device)],dim=-1)
    src_pts = src_pts @ torch.linalg.inv(data['M0']).transpose(1,2)
    m0 = (src_pts[...,0] > 0) & (src_pts[...,0]<size) & (src_pts[...,1] > 0) & (src_pts[...,1]<size)
    dst_pts = src_pts @ data['M1'].transpose(1,2)
    dst_pts_i = dst_pts[...,:2] / dst_pts[...,[-1]]

    mask = (dst_pts_i[...,0] >= 0) & (dst_pts_i[...,0]<size) & (dst_pts_i[...,1] > 0) & (dst_pts_i[...,1]<size)
    mask &= m0
    dst_pts_coarse = (dst_pts_i / 8).round()
    dst_pts_coarse_inrange = dst_pts_coarse[mask]
    dst_pts_coarse_inrange = torch.clamp(dst_pts_coarse_inrange,0,63)
    conf_matrix = torch.zeros(n, H*W, H*W).to(device)
    b_ids, i_ids = torch.where(mask)
    j_ids = (dst_pts_coarse_inrange[:,1] * W + dst_pts_coarse_inrange[:,0]).int()
    conf_matrix[b_ids, i_ids, j_ids] = 1
    
    src_pts_d2 = src_pts_coarse * 4
    dst_pts_d2 = dst_pts_coarse * 4
    dst_pts_d2_gt = dst_pts_i / 2
    offsets = dst_pts_d2_gt - dst_pts_d2
    offsets = (offsets / 2)[mask]

    data.update({
        'b_ids': b_ids,
        'i_ids': i_ids,
        'j_ids': j_ids
    })

    # 6. save intermediate results (for fast fine-level computation)
    data.update({
        'spv_w_pt0_i': dst_pts_i,
        'spv_pt1_i': src_pts_i
    })

    data.update({
        "c0" : src_pts_d2[mask],
        "c1" : dst_pts_d2[mask],
        "offsets" : offsets,
        'conf_matrix_gt' : conf_matrix, 
    })