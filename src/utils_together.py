import torch
from math import log
from loguru import logger

import torch
from einops import repeat
from kornia.utils import create_meshgrid
import torch.nn.functional as F
import random
import numpy as np
from einops import rearrange

##############  ↓  Coarse-Level supervision  ↓  ##############

@torch.no_grad()
def warp_kpts(kpts0, depth0, depth1, T_0to1, K0, K1):
    """ Warp kpts0 from I0 to I1 with depth, K and Rt
    Also check covisibility and depth consistency.
    Depth is consistent if relative error < 0.2 (hard-coded).
    
    Args:
        kpts0 (torch.Tensor): [N, L, 2] - <x, y>,
        depth0 (torch.Tensor): [N, H, W],
        depth1 (torch.Tensor): [N, H, W],
        T_0to1 (torch.Tensor): [N, 3, 4],
        K0 (torch.Tensor): [N, 3, 3],
        K1 (torch.Tensor): [N, 3, 3],
    Returns:
        calculable_mask (torch.Tensor): [N, L]
        warped_keypoints0 (torch.Tensor): [N, L, 2] <x0_hat, y1_hat>
    """
    kpts0_long = kpts0.round().long()
    # set the kpts out range of the depth to edge of depth
    # vm = ((kpts0_long >= 0) & (kpts0_long < depth0.shape[-1])).all(dim=-1)
    # kpts0_long[~vm] = depth0.shape[-1] - 1
    dh,dw = depth0.shape[-2:]
    vm = ((kpts0_long >= 0).all(dim=-1) & (kpts0_long[...,0] < dw) & (kpts0_long[...,1] < dh))
    kpts0_long[~vm] = torch.tensor([dw,dh]).to(kpts0_long.device) - 1

    # Sample depth, get calculable_mask on depth != 0
    kpts0_depth = torch.stack(
        [depth0[i, kpts0_long[i, :, 1], kpts0_long[i, :, 0]] for i in range(kpts0.shape[0])], dim=0
    )  # (N, L)
    nonzero_mask = kpts0_depth != 0

    kpts0_depth[~nonzero_mask] = torch.median(kpts0_depth) # 

    # Unproject
    kpts0_h = torch.cat([kpts0, torch.ones_like(kpts0[:, :, [0]])], dim=-1) * kpts0_depth[..., None]  # (N, L, 3)
    kpts0_cam = K0.inverse() @ kpts0_h.transpose(2, 1)  # (N, 3, L)

    # Rigid Transform
    w_kpts0_cam = T_0to1[:, :3, :3] @ kpts0_cam + T_0to1[:, :3, [3]]    # (N, 3, L)
    w_kpts0_depth_computed = w_kpts0_cam[:, 2, :]

    # Project
    w_kpts0_h = (K1 @ w_kpts0_cam).transpose(2, 1)  # (N, L, 3)
    w_kpts0 = w_kpts0_h[:, :, :2] / (w_kpts0_h[:, :, [2]] + 1e-4)  # (N, L, 2), +1e-4 to avoid zero depth

    # Covisible Check
    h, w = depth1.shape[1:3]
    covisible_mask = (w_kpts0[:, :, 0] > 0) * (w_kpts0[:, :, 0] < w-1) * \
        (w_kpts0[:, :, 1] > 0) * (w_kpts0[:, :, 1] < h-1)
    w_kpts0_long = w_kpts0.long()
    w_kpts0_long[~covisible_mask, :] = 0

    w_kpts0_depth = torch.stack(
        [depth1[i, w_kpts0_long[i, :, 1], w_kpts0_long[i, :, 0]] for i in range(w_kpts0_long.shape[0])], dim=0
    )  # (N, L)
    consistent_mask = ((w_kpts0_depth - w_kpts0_depth_computed) / w_kpts0_depth).abs() < 0.2
    valid_mask = nonzero_mask * covisible_mask * consistent_mask

    return valid_mask, w_kpts0

@torch.no_grad()
def warp_kpts_window(kpts0, depth0, depth1, T_0to1, K0, K1):
    """ Warp kpts0 from I0 to I1 with depth, K and Rt
    Also check covisibility and depth consistency.
    Depth is consistent if relative error < 0.2 (hard-coded).
    
    Args:
        kpts0 (torch.Tensor): [N, L, 2] - <x, y>,
        depth0 (torch.Tensor): [N, H, W],
        depth1 (torch.Tensor): [N, H, W],
        T_0to1 (torch.Tensor): [N, 3, 4],
        K0 (torch.Tensor): [N, 3, 3],
        K1 (torch.Tensor): [N, 3, 3],
    Returns:
        calculable_mask (torch.Tensor): [N, L]
        warped_keypoints0 (torch.Tensor): [N, L, 2] <x0_hat, y1_hat>
    """
    ww = kpts0.shape[1]
    kpts0 = kpts0.view(-1,2).unsqueeze(0)
    kpts0_long = kpts0.round().long()
    kpts0_long = kpts0.long()
    # set the kpts out range of the depth to edge of depth
    # vm = ((kpts0_long >= 0) & (kpts0_long < depth0.shape[-1])).all(dim=-1)
    # kpts0_long[~vm] = depth0.shape[-1] - 1
    dh,dw = depth0.shape[-2:]
    vm = ((kpts0_long >= 0).all(dim=-1) & (kpts0_long[...,0] < dw) & (kpts0_long[...,1] < dh))
    kpts0_long[~vm] = torch.tensor([dw,dh]).to(kpts0_long.device) - 1

    # Sample depth, get calculable_mask on depth != 0
    kpts0_depth = torch.stack(
        [depth0[i, kpts0_long[i, :, 1], kpts0_long[i, :, 0]] for i in range(kpts0.shape[0])], dim=0
    )  # (N, L)
    nonzero_mask = kpts0_depth != 0

    kpts0_depth[~nonzero_mask] = torch.median(kpts0_depth) # 

    # Unproject
    kpts0_h = torch.cat([kpts0, torch.ones_like(kpts0[:, :, [0]])], dim=-1) * kpts0_depth[..., None]  # (N, L, 3)
    kpts0_cam = K0.inverse() @ kpts0_h.transpose(2, 1)  # (N, 3, L)

    # Rigid Transform
    w_kpts0_cam = T_0to1[:, :3, :3] @ kpts0_cam + T_0to1[:, :3, [3]]    # (N, 3, L)
    w_kpts0_depth_computed = w_kpts0_cam[:, 2, :]

    # Project
    w_kpts0_h = (K1 @ w_kpts0_cam).transpose(2, 1)  # (N, L, 3)
    w_kpts0 = w_kpts0_h[:, :, :2] / (w_kpts0_h[:, :, [2]] + 1e-4)  # (N, L, 2), +1e-4 to avoid zero depth

    # Covisible Check
    h, w = depth1.shape[1:3]
    covisible_mask = (w_kpts0[:, :, 0] > 0) * (w_kpts0[:, :, 0] < w-1) * \
        (w_kpts0[:, :, 1] > 0) * (w_kpts0[:, :, 1] < h-1)
    w_kpts0_long = w_kpts0.long()
    w_kpts0_long[~covisible_mask, :] = 0

    w_kpts0_depth = torch.stack(
        [depth1[i, w_kpts0_long[i, :, 1], w_kpts0_long[i, :, 0]] for i in range(w_kpts0_long.shape[0])], dim=0
    )  # (N, L)
    consistent_mask = ((w_kpts0_depth - w_kpts0_depth_computed) / w_kpts0_depth).abs() < 0.2
    valid_mask = nonzero_mask * covisible_mask * consistent_mask

    valid_mask = valid_mask.reshape(-1,ww)
    w_kpts0 = w_kpts0.reshape(-1,ww,2)
    return valid_mask, w_kpts0

@torch.no_grad()
def warp_kpts_sample_depth(kpts0, depth0, depth1, T_0to1, K0, K1):
    """Warp kpts0 from I0 to I1 with depth, K and Rt
    Also check covisibility and depth consistency.
    Depth is consistent if relative error < 0.2 (hard-coded).
    # https://github.com/zju3dv/LoFTR/blob/94e98b695be18acb43d5d3250f52226a8e36f839/src/loftr/utils/geometry.py adapted from here
    Args:
        kpts0 (torch.Tensor): [N, L, 2] - <x, y>, should be normalized in (-1,1)
        depth0 (torch.Tensor): [N, H, W],
        depth1 (torch.Tensor): [N, H, W],
        T_0to1 (torch.Tensor): [N, 3, 4],
        K0 (torch.Tensor): [N, 3, 3],
        K1 (torch.Tensor): [N, 3, 3],
    Returns:
        calculable_mask (torch.Tensor): [N, L]
        warped_keypoints0 (torch.Tensor): [N, L, 2] <x0_hat, y1_hat>
    """
    (
        n,
        h,
        w,
    ) = depth0.shape
    kpts0_depth = F.grid_sample(depth0[:, None], kpts0[:, :, None], mode="bilinear")[
        :, 0, :, 0
    ]
    kpts0 = torch.stack(
        (w * (kpts0[..., 0] + 1) / 2, h * (kpts0[..., 1] + 1) / 2), dim=-1
    )  # [-1+1/h, 1-1/h] -> [0.5, h-0.5]
    # Sample depth, get calculable_mask on depth != 0
    nonzero_mask = kpts0_depth != 0

    # Unproject
    kpts0_h = (
        torch.cat([kpts0, torch.ones_like(kpts0[:, :, [0]])], dim=-1)
        * kpts0_depth[..., None]
    )  # (N, L, 3)
    kpts0_n = K0.inverse() @ kpts0_h.transpose(2, 1)  # (N, 3, L)
    kpts0_cam = kpts0_n

    # Rigid Transform
    w_kpts0_cam = T_0to1[:, :3, :3] @ kpts0_cam + T_0to1[:, :3, [3]]  # (N, 3, L)
    w_kpts0_depth_computed = w_kpts0_cam[:, 2, :]

    # Project
    w_kpts0_h = (K1 @ w_kpts0_cam).transpose(2, 1)  # (N, L, 3)
    w_kpts0 = w_kpts0_h[:, :, :2] / (
        w_kpts0_h[:, :, [2]] + 1e-4
    )  # (N, L, 2), +1e-4 to avoid zero depth

    # Covisible Check
    h, w = depth1.shape[1:3]
    covisible_mask = (
        (w_kpts0[:, :, 0] > 0)
        * (w_kpts0[:, :, 0] < w - 1)
        * (w_kpts0[:, :, 1] > 0)
        * (w_kpts0[:, :, 1] < h - 1)
    )
    w_kpts0 = torch.stack(
        (2 * w_kpts0[..., 0] / w - 1, 2 * w_kpts0[..., 1] / h - 1), dim=-1
    )  # from [0.5,h-0.5] -> [-1+1/h, 1-1/h]
    # w_kpts0[~covisible_mask, :] = -5 # xd

    w_kpts0_depth = F.grid_sample(
        depth1[:, None], w_kpts0[:, :, None], mode="bilinear"
    )[:, 0, :, 0]
    consistent_mask = (
        (w_kpts0_depth - w_kpts0_depth_computed) / w_kpts0_depth
    ).abs() < 0.05
    valid_mask = nonzero_mask * covisible_mask * consistent_mask

    return valid_mask, w_kpts0

@torch.no_grad()
def mask_pts_at_padded_regions(grid_pt, mask):
    """For megadepth dataset, zero-padding exists in images"""
    mask = repeat(mask, 'n h w -> n (h w) c', c=2)
    grid_pt[~mask.bool()] = 0
    return grid_pt
    

@torch.no_grad()
def spvs_coarse(data,scale=8,max_match=2000):
    device = data['image0'].device
    N, _, H0, W0 = data['image0'].shape
    _, _, H1, W1 = data['image1'].shape
    
    scale0 = data['scale0'][:,None]
    scale1 = data['scale1'][:,None]
    offsets0 = data['offsets0'][:,None]
    offsets1 = data['offsets1'][:,None]
    h0, w0, h1, w1 = map(lambda x: x // scale, [H0, W0, H1, W1])

    
    grid_pt0_c = create_meshgrid(h0, w0, False, device).reshape(1, h0*w0, 2).repeat(N, 1, 1)    # [N, hw, 2]
    grid_pt0_i = (scale * grid_pt0_c + 4) * scale0 + offsets0
    grid_pt1_c = create_meshgrid(h1, w1, False, device).reshape(1, h1*w1, 2).repeat(N, 1, 1)
    grid_pt1_i = (scale * grid_pt1_c + 4) * scale1 + offsets1

    if 'mask0' in data:
        grid_pt0_i = mask_pts_at_padded_regions(grid_pt0_i, data['mask0'])
        grid_pt1_i = mask_pts_at_padded_regions(grid_pt1_i, data['mask1'])


    _, w_pt0_i = warp_kpts(grid_pt0_i, data['depth0'], data['depth1'], data['T_0to1'], data['K0'], data['K1'])
    _, w_pt1_i = warp_kpts(grid_pt1_i, data['depth1'], data['depth0'], data['T_1to0'], data['K1'], data['K0'])
    w_pt0_c = ((w_pt0_i - offsets1) / scale1) / scale
    w_pt1_c = ((w_pt1_i - offsets0) / scale0) / scale

    # 3. check if mutual nearest neighbor
    w_pt0_c_round = w_pt0_c[:, :, :].long()
    nearest_index1 = w_pt0_c_round[..., 0] + w_pt0_c_round[..., 1] * w1
    w_pt1_c_round = w_pt1_c[:, :, :].long()
    nearest_index0 = w_pt1_c_round[..., 0] + w_pt1_c_round[..., 1] * w0

    # corner case: out of boundary
    def out_bound_mask(pt, w, h):
        return (pt[..., 0] < 0) + (pt[..., 0] >= w) + (pt[..., 1] < 0) + (pt[..., 1] >= h)
    nearest_index1[out_bound_mask(w_pt0_c_round, w1, h1)] = 0
    nearest_index0[out_bound_mask(w_pt1_c_round, w0, h0)] = 0

    loop_back = torch.stack([nearest_index0[_b][_i] for _b, _i in enumerate(nearest_index1)], dim=0)
    correct_0to1 = loop_back == torch.arange(h0*w0, device=device)[None].repeat(N, 1)
    correct_0to1[:, 0] = False  # ignore the top-left corner

    # 4. construct a gt conf_matrix
    conf_matrix_gt = torch.zeros(N, h0*w0, h1*w1, device=device)
    b_ids, i_ids = torch.where(correct_0to1 != 0)
    j_ids = nearest_index1[b_ids, i_ids]

    conf_matrix_gt[b_ids, i_ids, j_ids] = 1
    data.update({'conf_matrix_gt': conf_matrix_gt})
        
    data.update({
        'spv_w_pt0_i': w_pt0_i,
        'spv_pt1_i': grid_pt1_i
    })
    
    
    if len(b_ids) > 0:
        offsets0 = offsets0[b_ids,0]
        offsets1 = offsets1[b_ids,0]
        scale0 = scale0[b_ids,0]
        scale1 = scale1[b_ids,0]
        
        coords0_d8 = torch.stack([i_ids % w0, torch.div(i_ids, w0,rounding_mode='trunc')],dim=1)
        coords1_d8 = torch.stack([j_ids % w0, torch.div(j_ids, w0,rounding_mode='trunc')],dim=1)
        
        t = torch.randint(0,5,(1,),device=device) # prepare all matches at the same step
        # scales = torch.tensor([1,1.5,2,3,4])[t]
        scales = torch.tensor([4,3,2,1.5,1],device=device)[t]
        
        noise = (torch.rand(size=(2,len(b_ids),2),device=device)-0.5) * 3 # noise in range range (-1.5,1.5)
        
        coords0 = (coords0_d8 + 0.5) * 4 + noise[0]
        coords0_i = coords0 * 2 * scale0 + offsets0

        coords1 = (coords1_d8+0.5) * scales + noise[1]
        coords1_i = coords1 / scales * 8 * scale1 + offsets1
        
        
        offsets_label = []
        w_coords0_d2_i_list = []
        for i in range(N):
            m = (b_ids == i)
            _, w_coords0_i = warp_kpts(coords0_i[m][None], data['depth0'][[i]], data['depth1'][[i]], data['T_0to1'][[i]], data['K0'][[i]], data['K1'][[i]])
            offsets_label.append( (w_coords0_i[0] - coords1_i[m]))
        offsets_label = torch.cat(offsets_label, dim=0) / scale1 / 8 * scales
        
        if len(b_ids) > 0:
            data.update({
                'b_ids': b_ids,
                't' : t, 
                'coords0': coords0,
                'coords1': coords1,
                'offsets': offsets_label,
            })

@torch.no_grad()
def spvs_coarse_v2(data,scale=8,max_match=2000):
    device = data['image0'].device
    N, _, H0, W0 = data['image0'].shape
    _, _, H1, W1 = data['image1'].shape
    
    scale0 = data['scale0'][:,None]
    scale1 = data['scale1'][:,None]
    offsets0 = data['offsets0'][:,None]
    offsets1 = data['offsets1'][:,None]
    h0, w0, h1, w1 = map(lambda x: x // scale, [H0, W0, H1, W1])

    
    grid_pt0_c = create_meshgrid(h0, w0, False, device).reshape(1, h0*w0, 2).repeat(N, 1, 1)    # [N, hw, 2]
    grid_pt0_i = (scale * grid_pt0_c + 4) * scale0 + offsets0
    grid_pt1_c = create_meshgrid(h1, w1, False, device).reshape(1, h1*w1, 2).repeat(N, 1, 1)
    grid_pt1_i = (scale * grid_pt1_c + 4) * scale1 + offsets1

    if 'mask0' in data:
        grid_pt0_i = mask_pts_at_padded_regions(grid_pt0_i, data['mask0'])
        grid_pt1_i = mask_pts_at_padded_regions(grid_pt1_i, data['mask1'])


    _, w_pt0_i = warp_kpts(grid_pt0_i, data['depth0'], data['depth1'], data['T_0to1'], data['K0'], data['K1'])
    _, w_pt1_i = warp_kpts(grid_pt1_i, data['depth1'], data['depth0'], data['T_1to0'], data['K1'], data['K0'])
    w_pt0_c = ((w_pt0_i - offsets1) / scale1) / scale
    w_pt1_c = ((w_pt1_i - offsets0) / scale0) / scale

    # 3. check if mutual nearest neighbor
    w_pt0_c_round = w_pt0_c[:, :, :].long()
    nearest_index1 = w_pt0_c_round[..., 0] + w_pt0_c_round[..., 1] * w1
    w_pt1_c_round = w_pt1_c[:, :, :].long()
    nearest_index0 = w_pt1_c_round[..., 0] + w_pt1_c_round[..., 1] * w0

    # corner case: out of boundary
    def out_bound_mask(pt, w, h):
        return (pt[..., 0] < 0) + (pt[..., 0] >= w) + (pt[..., 1] < 0) + (pt[..., 1] >= h)
    nearest_index1[out_bound_mask(w_pt0_c_round, w1, h1)] = 0
    nearest_index0[out_bound_mask(w_pt1_c_round, w0, h0)] = 0

    loop_back = torch.stack([nearest_index0[_b][_i] for _b, _i in enumerate(nearest_index1)], dim=0)
    correct_0to1 = loop_back == torch.arange(h0*w0, device=device)[None].repeat(N, 1)
    correct_0to1[:, 0] = False  # ignore the top-left corner

    # 4. construct a gt conf_matrix
    conf_matrix_gt = torch.zeros(N, h0*w0, h1*w1, device=device)
    b_ids, i_ids = torch.where(correct_0to1 != 0)
    j_ids = nearest_index1[b_ids, i_ids]

    conf_matrix_gt[b_ids, i_ids, j_ids] = 1
    data.update({'conf_matrix_gt': conf_matrix_gt})
        
    data.update({
        'spv_w_pt0_i': w_pt0_i,
        'spv_pt1_i': grid_pt1_i
    })
    
    
    if len(b_ids) > 0:
        offsets0 = offsets0[b_ids,0]
        offsets1 = offsets1[b_ids,0]
        scale0 = scale0[b_ids,0]
        scale1 = scale1[b_ids,0]
        
        coords0_d8 = torch.stack([i_ids % w0, torch.div(i_ids, w0,rounding_mode='trunc')],dim=1)
        coords1_d8 = torch.stack([j_ids % w0, torch.div(j_ids, w0,rounding_mode='trunc')],dim=1)
        
        t = torch.randint(0,5,(1,),device=device) # prepare all matches at the same step
        scales = torch.tensor([4,3,2,1.5,1],device=device)[t]
        
        noise = (torch.rand(size=(2,len(b_ids),2),device=device)-0.5) * 3 # noise in range range (-1.5,1.5)
        
        coords0 = (coords0_d8 + 0.5) * 4 + noise[0]
        coords0_i = coords0 * 2 * scale0 + offsets0
        w_coords0_d2_i_list = []
        for i in range(N):
            m = (b_ids == i)
            _, w_coords0_i = warp_kpts(coords0_i[m][None], data['depth0'][[i]], data['depth1'][[i]], data['T_0to1'][[i]], data['K0'][[i]], data['K1'][[i]])
            w_coords0_d2_i_list.append(w_coords0_i[0])
        w_coords0_i = torch.cat(w_coords0_d2_i_list,dim=0)
        
        coords1 = (w_coords0_i - offsets1) / scale1 / 8 * scales
        coords1 = coords1 + noise[1]
        coords1_i = coords1 / scales * 8 * scale1 + offsets1
        offsets_label = noise[1]
        
        vm = ((coords1 >= 0) & (coords1 < (w0*scales).round())).all(dim=-1)
        b_ids = b_ids[vm]
        coords0 = coords0[vm]
        coords1 = coords1[vm]
        offsets_label = offsets_label[vm]
        
        if len(b_ids) > 0:
            data.update({
                'b_ids': b_ids,
                't' : t, 
                'coords0': coords0,
                'coords1': coords1,
                'offsets': offsets_label,
            })


@torch.no_grad()
def spvs_coarse_v3(data,scale=8,max_match=2000):
    device = data['image0'].device
    N, _, H0, W0 = data['image0'].shape
    _, _, H1, W1 = data['image1'].shape
    
    scale0 = data['scale0'][:,None]
    scale1 = data['scale1'][:,None]
    offsets0 = data['offsets0'][:,None]
    offsets1 = data['offsets1'][:,None]
    h0, w0, h1, w1 = map(lambda x: x // scale, [H0, W0, H1, W1])

    
    grid_pt0_c = create_meshgrid(h0, w0, False, device).reshape(1, h0*w0, 2).repeat(N, 1, 1)    # [N, hw, 2]
    grid_pt0_i = (scale * grid_pt0_c + 4) * scale0 + offsets0
    grid_pt1_c = create_meshgrid(h1, w1, False, device).reshape(1, h1*w1, 2).repeat(N, 1, 1)
    grid_pt1_i = (scale * grid_pt1_c + 4) * scale1 + offsets1

    if 'mask0' in data:
        grid_pt0_i = mask_pts_at_padded_regions(grid_pt0_i, data['mask0'])
        grid_pt1_i = mask_pts_at_padded_regions(grid_pt1_i, data['mask1'])


    _, w_pt0_i = warp_kpts(grid_pt0_i, data['depth0'], data['depth1'], data['T_0to1'], data['K0'], data['K1'])
    _, w_pt1_i = warp_kpts(grid_pt1_i, data['depth1'], data['depth0'], data['T_1to0'], data['K1'], data['K0'])
    w_pt0_c = ((w_pt0_i - offsets1) / scale1) / scale
    w_pt1_c = ((w_pt1_i - offsets0) / scale0) / scale

    # 3. check if mutual nearest neighbor
    w_pt0_c_round = w_pt0_c[:, :, :].long()
    nearest_index1 = w_pt0_c_round[..., 0] + w_pt0_c_round[..., 1] * w1
    w_pt1_c_round = w_pt1_c[:, :, :].long()
    nearest_index0 = w_pt1_c_round[..., 0] + w_pt1_c_round[..., 1] * w0

    # corner case: out of boundary
    def out_bound_mask(pt, w, h):
        return (pt[..., 0] < 0) + (pt[..., 0] >= w) + (pt[..., 1] < 0) + (pt[..., 1] >= h)
    nearest_index1[out_bound_mask(w_pt0_c_round, w1, h1)] = 0
    nearest_index0[out_bound_mask(w_pt1_c_round, w0, h0)] = 0

    loop_back = torch.stack([nearest_index0[_b][_i] for _b, _i in enumerate(nearest_index1)], dim=0)
    correct_0to1 = loop_back == torch.arange(h0*w0, device=device)[None].repeat(N, 1)
    correct_0to1[:, 0] = False  # ignore the top-left corner

    # 4. construct a gt conf_matrix
    conf_matrix_gt = torch.zeros(N, h0*w0, h1*w1, device=device)
    b_ids, i_ids = torch.where(correct_0to1 != 0)
    j_ids = nearest_index1[b_ids, i_ids]

    conf_matrix_gt[b_ids, i_ids, j_ids] = 1
    data.update({'conf_matrix_gt': conf_matrix_gt})
        
    data.update({
        'spv_w_pt0_i': w_pt0_i,
        'spv_pt1_i': grid_pt1_i
    })
    
    t2i = {
        '15':(4,4),'14':(3,4),'13':(3,3),'12':(2,4),'11':(2,3),'10':(2,2),'9':(1,4),'8':(1,3),'7':(1,2),'6':(1,1),'5':(0,4),'4':(0,3),'3':(0,2),'2':(0,1),'1':(0,0)
    }
    if len(b_ids) > 0:
        offsets0 = offsets0[b_ids,0]
        offsets1 = offsets1[b_ids,0]
        scale0 = scale0[b_ids,0]
        scale1 = scale1[b_ids,0]
        
        coords0_d8 = torch.stack([i_ids % w0, torch.div(i_ids, w0,rounding_mode='trunc')],dim=1)
        coords1_d8 = torch.stack([j_ids % w0, torch.div(j_ids, w0,rounding_mode='trunc')],dim=1)
        
        t = torch.randint(1,16,(1,),device=device) # prepare all matches at the same step
        li, ri = t2i[str(t.cpu().numpy())[1]]
        scales = torch.tensor([4,3,2,1.5,1],device=device)
        ls = scales[li]
        rs = scales[ri]
        
        noise = (torch.rand(size=(2,len(b_ids),2),device=device)-0.5) * 3 # noise in range range (-1.5,1.5)
        
        coords0 = (coords0_d8 + 0.5) * ls + noise[0]
        coords0_i = coords0 / ls * 8 * scale0 + offsets0
        w_coords0_d2_i_list = []
        for i in range(N):
            m = (b_ids == i)
            _, w_coords0_i = warp_kpts(coords0_i[m][None], data['depth0'][[i]], data['depth1'][[i]], data['T_0to1'][[i]], data['K0'][[i]], data['K1'][[i]])
            w_coords0_d2_i_list.append(w_coords0_i[0])
        w_coords0_i = torch.cat(w_coords0_d2_i_list,dim=0)
        
        coords1 = (w_coords0_i - offsets1) / scale1 / 8 * rs
        coords1 = coords1 + noise[1]
        offsets_label = noise[1]
        
        vm = ((coords1 >= 0) & (coords1 < (w0*rs).round())).all(dim=-1)
        b_ids = b_ids[vm]
        coords0 = coords0[vm]
        coords1 = coords1[vm]
        offsets_label = offsets_label[vm]
        
        if len(b_ids) > 0:
            data.update({
                'b_ids': b_ids,
                't' : t, 
                'coords0': coords0,
                'coords1': coords1,
                'offsets': offsets_label,
            })

@torch.no_grad()
def spvs_coarse_samelevel(data,scale=8,max_match=2000):
    device = data['image0'].device
    N, _, H0, W0 = data['image0'].shape
    _, _, H1, W1 = data['image1'].shape

    scale0 = data['scale0'][:,None]
    scale1 = data['scale1'][:,None]
    offsets0 = data['offsets0'][:,None]
    offsets1 = data['offsets1'][:,None]
    h0, w0, h1, w1 = map(lambda x: x // scale, [H0, W0, H1, W1])

    
    grid_pt0_c = create_meshgrid(h0, w0, False, device).reshape(1, h0*w0, 2).repeat(N, 1, 1)    # [N, hw, 2]
    grid_pt0_i = (scale * grid_pt0_c + 4) * scale0 + offsets0
    grid_pt1_c = create_meshgrid(h1, w1, False, device).reshape(1, h1*w1, 2).repeat(N, 1, 1)
    grid_pt1_i = (scale * grid_pt1_c + 4) * scale1 + offsets1

    if 'mask0' in data:
        grid_pt0_i = mask_pts_at_padded_regions(grid_pt0_i, data['mask0'])
        grid_pt1_i = mask_pts_at_padded_regions(grid_pt1_i, data['mask1'])


    _, w_pt0_i = warp_kpts(grid_pt0_i, data['depth0'], data['depth1'], data['T_0to1'], data['K0'], data['K1'])
    _, w_pt1_i = warp_kpts(grid_pt1_i, data['depth1'], data['depth0'], data['T_1to0'], data['K1'], data['K0'])
    w_pt0_c = ((w_pt0_i - offsets1) / scale1) / scale
    w_pt1_c = ((w_pt1_i - offsets0) / scale0) / scale

    # 3. check if mutual nearest neighbor
    w_pt0_c_round = w_pt0_c[:, :, :].long()
    nearest_index1 = w_pt0_c_round[..., 0] + w_pt0_c_round[..., 1] * w1
    w_pt1_c_round = w_pt1_c[:, :, :].long()
    nearest_index0 = w_pt1_c_round[..., 0] + w_pt1_c_round[..., 1] * w0

    # corner case: out of boundary
    def out_bound_mask(pt, w, h):
        return (pt[..., 0] < 0) + (pt[..., 0] >= w) + (pt[..., 1] < 0) + (pt[..., 1] >= h)
    nearest_index1[out_bound_mask(w_pt0_c_round, w1, h1)] = 0
    nearest_index0[out_bound_mask(w_pt1_c_round, w0, h0)] = 0

    loop_back = torch.stack([nearest_index0[_b][_i] for _b, _i in enumerate(nearest_index1)], dim=0)
    correct_0to1 = loop_back == torch.arange(h0*w0, device=device)[None].repeat(N, 1)
    correct_0to1[:, 0] = False  # ignore the top-left corner

    # 4. construct a gt conf_matrix
    conf_matrix_gt = torch.zeros(N, h0*w0, h1*w1, device=device)
    b_ids, i_ids = torch.where(correct_0to1 != 0)
    j_ids = nearest_index1[b_ids, i_ids]

    conf_matrix_gt[b_ids, i_ids, j_ids] = 1
    data.update({'conf_matrix_gt': conf_matrix_gt})
        
    data.update({
        'spv_w_pt0_i': w_pt0_i,
        'spv_pt1_i': grid_pt1_i
    })
    
    
    if len(b_ids) > 0:
        offsets0 = offsets0[b_ids,0]
        offsets1 = offsets1[b_ids,0]
        scale0 = scale0[b_ids,0]
        scale1 = scale1[b_ids,0]
        
        coords0_d8 = torch.stack([i_ids % w0, torch.div(i_ids, w0,rounding_mode='trunc')],dim=1)
        coords1_d8 = torch.stack([j_ids % w0, torch.div(j_ids, w0,rounding_mode='trunc')],dim=1)
        
        t = torch.randint(0,5,(1,),device=device) # prepare all matches at the same step
        scales = torch.tensor([4,3,2,1.5,1],device=device)[t]
        
        noise = (torch.rand(size=(2,len(b_ids),2),device=device)-0.5) * 3 # noise in range range (-1.5,1.5)
        
        coords0 = (coords0_d8 + 0.5) * scales #+ noise[0]
        coords0_i = coords0 / scales * 8 * scale0 + offsets0
        w_coords0_d2_i_list = []
        for i in range(N):
            m = (b_ids == i)
            _, w_coords0_i = warp_kpts(coords0_i[m][None], data['depth0'][[i]], data['depth1'][[i]], data['T_0to1'][[i]], data['K0'][[i]], data['K1'][[i]])
            w_coords0_d2_i_list.append(w_coords0_i[0])
        w_coords0_i = torch.cat(w_coords0_d2_i_list,dim=0)
        
        coords1 = (w_coords0_i - offsets1) / scale1 / 8 * scales
        coords1 = coords1 + noise[1]
        offsets_label = noise[1]
        
        vm = ((coords1 >= 0) & (coords1 < (w0*scales).round())).all(dim=-1)
        b_ids = b_ids[vm]
        coords0 = coords0[vm]
        coords1 = coords1[vm]
        offsets_label = offsets_label[vm]

        pose = data['T_0to1']
        R = pose[:,:3,:3]
        trans = pose[:,:3,3]
        ast = torch.zeros((N,3,3),device=device)
        ast[:,0,1] = -trans[:,2]
        ast[:,0,2] = trans[:,1]
        ast[:,1,0] = trans[:,2]
        ast[:,1,2] = -trans[:,0]
        ast[:,2,0] = -trans[:,1]
        ast[:,2,1] = trans[:,0]
        Fm = data['K1'].inverse().transpose(1,2) @ ast @ R @ data['K0'].inverse()
        
        if len(b_ids) > 0:
            data.update({
                'b_ids': b_ids,
                't' : t, 
                'coords0': coords0,
                'coords1': coords1,
                'offsets': offsets_label,
                'F': Fm
            })
            
@torch.no_grad()
def spvs_coarse_samelevel_bidirection(data,scale=8,max_match=3000):
    device = data['image0'].device
    N, _, H0, W0 = data['image0'].shape
    _, _, H1, W1 = data['image1'].shape
    
    scale0 = data['scale0'][:,None]
    scale1 = data['scale1'][:,None]
    offsets0 = data['offsets0'][:,None]
    offsets1 = data['offsets1'][:,None]
    h0, w0, h1, w1 = map(lambda x: x // scale, [H0, W0, H1, W1])

    
    grid_pt0_c = create_meshgrid(h0, w0, False, device).reshape(1, h0*w0, 2).repeat(N, 1, 1)    # [N, hw, 2]
    grid_pt0_i = (scale * grid_pt0_c + 4) * scale0 + offsets0
    grid_pt1_c = create_meshgrid(h1, w1, False, device).reshape(1, h1*w1, 2).repeat(N, 1, 1)
    grid_pt1_i = (scale * grid_pt1_c + 4) * scale1 + offsets1

    if 'mask0' in data:
        grid_pt0_i = mask_pts_at_padded_regions(grid_pt0_i, data['mask0'])
        grid_pt1_i = mask_pts_at_padded_regions(grid_pt1_i, data['mask1'])


    _, w_pt0_i = warp_kpts(grid_pt0_i, data['depth0'], data['depth1'], data['T_0to1'], data['K0'], data['K1'])
    _, w_pt1_i = warp_kpts(grid_pt1_i, data['depth1'], data['depth0'], data['T_1to0'], data['K1'], data['K0'])
    w_pt0_c = ((w_pt0_i - offsets1) / scale1) / scale
    w_pt1_c = ((w_pt1_i - offsets0) / scale0) / scale

    # 3. check if mutual nearest neighbor
    w_pt0_c_round = w_pt0_c[:, :, :].long()
    nearest_index1 = w_pt0_c_round[..., 0] + w_pt0_c_round[..., 1] * w1
    w_pt1_c_round = w_pt1_c[:, :, :].long()
    nearest_index0 = w_pt1_c_round[..., 0] + w_pt1_c_round[..., 1] * w0

    # corner case: out of boundary
    def out_bound_mask(pt, w, h):
        return (pt[..., 0] < 0) + (pt[..., 0] >= w) + (pt[..., 1] < 0) + (pt[..., 1] >= h)
    nearest_index1[out_bound_mask(w_pt0_c_round, w1, h1)] = 0
    nearest_index0[out_bound_mask(w_pt1_c_round, w0, h0)] = 0

    loop_back = torch.stack([nearest_index0[_b][_i] for _b, _i in enumerate(nearest_index1)], dim=0)
    correct_0to1 = loop_back == torch.arange(h0*w0, device=device)[None].repeat(N, 1)
    correct_0to1[:, 0] = False  # ignore the top-left corner

    # 4. construct a gt conf_matrix
    conf_matrix_gt = torch.zeros(N, h0*w0, h1*w1, device=device)
    b_ids, i_ids = torch.where(correct_0to1 != 0)
    j_ids = nearest_index1[b_ids, i_ids]

    conf_matrix_gt[b_ids, i_ids, j_ids] = 1
    data.update({'conf_matrix_gt': conf_matrix_gt})    
    
    # prepare finelevel matches
    b_ids = torch.tile(torch.arange(N).to(device)[:,None],(1,max_match)).view(-1)
    offsets0 = data['offsets0'][b_ids]
    scale0 = data['scale0'][b_ids]
    
    # t = torch.randint(0,5,(1,),device=device) 
    t = np.random.randint(0,5) # prepare all matches at the same step
    scales = torch.tensor([4,3,2,1.5,1],device=device)[t]
    coords0 = torch.rand(max_match*N,2,device=device) * w0 * scales
    coords0_i = coords0 / scales * 8 * scale0 + offsets0
    
    w_coords0_i_list = []
    mask = []
    for i in range(N):
        m = (b_ids == i)
        valid_mask, w_coords0_i = warp_kpts(coords0_i[m][None], data['depth0'][[i]], data['depth1'][[i]], data['T_0to1'][[i]], data['K0'][[i]], data['K1'][[i]])
        w_coords0_i_list.append(w_coords0_i[0])
        mask.append(valid_mask[0])
    w_coords0_i = torch.cat(w_coords0_i_list,dim=0)
    mask = torch.cat(mask,dim=0)
    w_coords0_i = w_coords0_i[mask]
    b_ids = b_ids[mask]
    offsets1 = data['offsets1'][b_ids]
    scale1 = data['scale1'][b_ids]
    
    noise = (torch.rand(size=(2,w_coords0_i.shape[0],2),device=device)-0.5) * 3 # noise in range range (-1.5,1.5)
    coords0 = coords0[mask] + noise[0]
    
    coords1 = (w_coords0_i - offsets1) / scale1 / 8 * scales
    coords1 = coords1 + noise[1]
    
    vm = ((coords1 >= 0) & (coords1 < (w0*scales).round())).all(dim=-1)
    b_ids = b_ids[vm]
    coords0 = coords0[vm]
    coords1 = coords1[vm]
    
    
    pose = data['T_0to1']
    R = pose[:,:3,:3]
    trans = pose[:,:3,3]
    ast = torch.zeros((N,3,3),device=device)
    ast[:,0,1] = -trans[:,2]
    ast[:,0,2] = trans[:,1]
    ast[:,1,0] = trans[:,2]
    ast[:,1,2] = -trans[:,0]
    ast[:,2,0] = -trans[:,1]
    ast[:,2,1] = trans[:,0]
    Fm = data['K1'].inverse().transpose(1,2) @ ast @ R @ data['K0'].inverse()
    if len(b_ids) > 0:
        data.update({
            'b_ids': b_ids,
            't' : t, 
            'coords0': coords0,
            'coords1': coords1,
            'F': Fm,
        })

@torch.no_grad()
def spvs_coarse_samelevel_bidirection_v2(data,scale=8,max_match=3000):
    device = data['image0'].device
    N, _, H0, W0 = data['image0'].shape
    _, _, H1, W1 = data['image1'].shape
    
    scale0 = data['scale0'][:,None]
    scale1 = data['scale1'][:,None]
    offsets0 = data['offsets0'][:,None]
    offsets1 = data['offsets1'][:,None]
    h0, w0, h1, w1 = map(lambda x: x // scale, [H0, W0, H1, W1])

    
    grid_pt0_c = create_meshgrid(h0, w0, False, device).reshape(1, h0*w0, 2).repeat(N, 1, 1)    # [N, hw, 2]
    grid_pt0_i = (scale * grid_pt0_c + 4) * scale0 + offsets0
    grid_pt1_c = create_meshgrid(h1, w1, False, device).reshape(1, h1*w1, 2).repeat(N, 1, 1)
    grid_pt1_i = (scale * grid_pt1_c + 4) * scale1 + offsets1

    if 'mask0' in data:
        grid_pt0_i = mask_pts_at_padded_regions(grid_pt0_i, data['mask0'])
        grid_pt1_i = mask_pts_at_padded_regions(grid_pt1_i, data['mask1'])


    _, w_pt0_i = warp_kpts(grid_pt0_i, data['depth0'], data['depth1'], data['T_0to1'], data['K0'], data['K1'])
    _, w_pt1_i = warp_kpts(grid_pt1_i, data['depth1'], data['depth0'], data['T_1to0'], data['K1'], data['K0'])
    w_pt0_c = ((w_pt0_i - offsets1) / scale1) / scale
    w_pt1_c = ((w_pt1_i - offsets0) / scale0) / scale

    # 3. check if mutual nearest neighbor
    w_pt0_c_round = w_pt0_c[:, :, :].long()
    nearest_index1 = w_pt0_c_round[..., 0] + w_pt0_c_round[..., 1] * w1
    w_pt1_c_round = w_pt1_c[:, :, :].long()
    nearest_index0 = w_pt1_c_round[..., 0] + w_pt1_c_round[..., 1] * w0

    # corner case: out of boundary
    def out_bound_mask(pt, w, h):
        return (pt[..., 0] < 0) + (pt[..., 0] >= w) + (pt[..., 1] < 0) + (pt[..., 1] >= h)
    nearest_index1[out_bound_mask(w_pt0_c_round, w1, h1)] = 0
    nearest_index0[out_bound_mask(w_pt1_c_round, w0, h0)] = 0

    loop_back = torch.stack([nearest_index0[_b][_i] for _b, _i in enumerate(nearest_index1)], dim=0)
    correct_0to1 = loop_back == torch.arange(h0*w0, device=device)[None].repeat(N, 1)
    correct_0to1[:, 0] = False  # ignore the top-left corner

    # 4. construct a gt conf_matrix
    conf_matrix_gt = torch.zeros(N, h0*w0, h1*w1, device=device)
    b_ids, i_ids = torch.where(correct_0to1 != 0)
    j_ids = nearest_index1[b_ids, i_ids]

    conf_matrix_gt[b_ids, i_ids, j_ids] = 1
    data.update({'conf_matrix_gt': conf_matrix_gt})
        
    data.update({
        'spv_w_pt0_i': w_pt0_i,
        'spv_pt1_i': grid_pt1_i
    })
    
    
    # prepare finelevel matches
    coords0 = torch.stack([i_ids % w0, torch.div(i_ids, w0,rounding_mode='trunc')],dim=1) + 0.5
    coords1 = torch.stack([j_ids % w0, torch.div(j_ids, w0,rounding_mode='trunc')],dim=1) + 0.5
    offsets0 = data['offsets0'][b_ids]
    scale0 = data['scale0'][b_ids]
    t = np.random.randint(0,5)
    scales = torch.tensor([4,3,2,1.5,1],device=device)[t]
    noise = torch.randn_like(coords0)
    coords0 = coords0 * scales + noise
    coords1 = coords1 * scales + noise
    
    vm0 = ((coords1 >= 0) & (coords1 < (w0*scales).round())).all(dim=-1)
    vm1 = ((coords0 >= 0) & (coords0 < (w0*scales).round())).all(dim=-1)
    vm = vm0 & vm1
    
    b_ids = b_ids[vm]
    coords0 = coords0[vm]
    coords1 = coords1[vm]
    
    if len(b_ids) > 0:
        data.update({
            'b_ids': b_ids,
            't' : t, 
            'coords0': coords0,
            'coords1': coords1,
        })

@torch.no_grad()
def spvs_coarse_multilevel(data,scale=8,max_match=3000):
    device = data['image0'].device
    N, _, H0, W0 = data['image0'].shape
    _, _, H1, W1 = data['image1'].shape
    
    scale0 = data['scale0'][:,None]
    scale1 = data['scale1'][:,None]
    offsets0 = data['offsets0'][:,None]
    offsets1 = data['offsets1'][:,None]
    h0, w0, h1, w1 = map(lambda x: x // scale, [H0, W0, H1, W1])

    
    grid_pt0_c = create_meshgrid(h0, w0, False, device).reshape(1, h0*w0, 2).repeat(N, 1, 1)    # [N, hw, 2]
    grid_pt0_i = (scale * grid_pt0_c + 4) * scale0 + offsets0
    grid_pt1_c = create_meshgrid(h1, w1, False, device).reshape(1, h1*w1, 2).repeat(N, 1, 1)
    grid_pt1_i = (scale * grid_pt1_c + 4) * scale1 + offsets1

    if 'mask0' in data:
        grid_pt0_i = mask_pts_at_padded_regions(grid_pt0_i, data['mask0'])
        grid_pt1_i = mask_pts_at_padded_regions(grid_pt1_i, data['mask1'])


    _, w_pt0_i = warp_kpts(grid_pt0_i, data['depth0'], data['depth1'], data['T_0to1'], data['K0'], data['K1'])
    _, w_pt1_i = warp_kpts(grid_pt1_i, data['depth1'], data['depth0'], data['T_1to0'], data['K1'], data['K0'])
    w_pt0_c = ((w_pt0_i - offsets1) / scale1) / scale
    w_pt1_c = ((w_pt1_i - offsets0) / scale0) / scale

    # 3. check if mutual nearest neighbor
    w_pt0_c_round = w_pt0_c[:, :, :].long()
    nearest_index1 = w_pt0_c_round[..., 0] + w_pt0_c_round[..., 1] * w1
    w_pt1_c_round = w_pt1_c[:, :, :].long()
    nearest_index0 = w_pt1_c_round[..., 0] + w_pt1_c_round[..., 1] * w0

    # corner case: out of boundary
    def out_bound_mask(pt, w, h):
        return (pt[..., 0] < 0) + (pt[..., 0] >= w) + (pt[..., 1] < 0) + (pt[..., 1] >= h)
    nearest_index1[out_bound_mask(w_pt0_c_round, w1, h1)] = 0
    nearest_index0[out_bound_mask(w_pt1_c_round, w0, h0)] = 0

    loop_back = torch.stack([nearest_index0[_b][_i] for _b, _i in enumerate(nearest_index1)], dim=0)
    correct_0to1 = loop_back == torch.arange(h0*w0, device=device)[None].repeat(N, 1)
    correct_0to1[:, 0] = False  # ignore the top-left corner

    # 4. construct a gt conf_matrix
    conf_matrix_gt = torch.zeros(N, h0*w0, h1*w1, device=device)
    b_ids, i_ids = torch.where(correct_0to1 != 0)
    j_ids = nearest_index1[b_ids, i_ids]

    conf_matrix_gt[b_ids, i_ids, j_ids] = 1
    data.update({'conf_matrix_gt': conf_matrix_gt})
        
    # prepare finelevel matches ########################
    b_ids = torch.tile(torch.arange(N).to(device)[:,None],(1,max_match)).view(-1)
    offsets0 = data['offsets0'][b_ids]
    scale0 = data['scale0'][b_ids]
    
    # t = torch.randint(0,5,(1,),device=device) # prepare all matches at the same step
    t = np.random.randint(0,3)
    scales = torch.tensor(2**(2-t))
    # # sample query coords from depth image
    # vb,vx,vy = np.where(data['depth0']>0) 
    # vc = torch.stack([vx,vy],dim=1)
    # coords0_i = []
    # vi = []
    # for i in range(N):
    #     _vb = vb[vb == i]
    #     _replace = True if len(vb) < max_match else False
    #     _vi = np.sort(np.random.choice(len(_vb),size=max_match,replace=_replace))
    #     vi.append(_vi)
    #     coords0_i.append(vc[_vi])
    # b_ids = torch.concat(vi,dim=0)
    # coords0_i = torch.concat(coords0_i,dim=0)
    # coords0 = (coords0_i - data['offsets0'][b_ids]) / scale0 / 8 * scales
    
    # random sample
    b_ids = torch.tile(torch.arange(N).to(device)[:,None],(1,max_match)).view(-1)
    offsets0 = data['offsets0'][b_ids]
    scale0 = data['scale0'][b_ids]
    coords0 = torch.rand(max_match*N,2,device=device) * w0 * scales
    coords0_i = coords0 / scales * 8 * scale0 + offsets0

    
    w_coords0_i_list = []
    mask = []
    for i in range(N):
        m = (b_ids == i)
        valid_mask, w_coords0_i = warp_kpts(coords0_i[m][None], data['depth0'][[i]], data['depth1'][[i]], data['T_0to1'][[i]], data['K0'][[i]], data['K1'][[i]])
        w_coords0_i_list.append(w_coords0_i[0])
        mask.append(valid_mask[0])

    w_coords0_i = torch.cat(w_coords0_i_list,dim=0)
    mask = torch.cat(mask,dim=0)
    # w_coords0_i = w_coords0_i[mask]
    # coords0 = coords0[mask]
    # b_ids = b_ids[mask]
    # offsets0 = data['offsets0'][b_ids]
    # scale0 = data['scale0'][b_ids]
    offsets1 = data['offsets1'][b_ids] 
    scale1 = data['scale1'][b_ids]

    num_match = w_coords0_i.shape[0]
    w_coords0 = (w_coords0_i - offsets1) / scale1 / 8 * scales
    
    delta1 = (torch.rand(size=(num_match,2),device=device)-0.5) * 3
    coords1 = w_coords0 - delta1
    coords1_i = coords1 / scales * 8 * scale1 + offsets1
    w_coords1_i_list = []
    for i in range(N):
        m = (b_ids == i)
        _, w_coords1_i = warp_kpts(coords1_i[m][None], data['depth1'][[i]], data['depth0'][[i]], data['T_1to0'][[i]], data['K1'][[i]], data['K0'][[i]])
        w_coords1_i_list.append(w_coords1_i[0])
    w_coords1_i = torch.cat(w_coords0_i_list,dim=0)
    w_coords1 = (w_coords1_i - offsets0) / scale0 / 8 * scales
    delta0 = w_coords1 - coords0
    delta = torch.cat([delta1,delta0],dim=-1)

    vm = ((coords1 >= 0) & (coords1 < (w0*scales).round())).all(dim=-1)
    b_ids = b_ids[vm]
    coords0 = coords0[vm]
    coords1 = coords1[vm]
    delta = delta[vm]
    
    pose = data['T_0to1']
    R = pose[:,:3,:3]
    trans = pose[:,:3,3]
    ast = torch.zeros((N,3,3),device=device)
    ast[:,0,1] = -trans[:,2]
    ast[:,0,2] = trans[:,1]
    ast[:,1,0] = trans[:,2]
    ast[:,1,2] = -trans[:,0]
    ast[:,2,0] = -trans[:,1]
    ast[:,2,1] = trans[:,0]
    Fm = data['K1'].inverse().transpose(1,2) @ ast @ R @ data['K0'].inverse()
    if len(b_ids) > 0:
        data.update({
            'b_ids': b_ids,
            't' : t, 
            'coords0': coords0,
            'coords1': coords1,
            'delta': delta,
            'Fm': Fm,
        })

# def spvs_coarse_base(data,scale=8,neg_rate=0.2,radius1=3.5,radius2=1.5):
#     device = data['image0'].device
#     N, _, H0, W0 = data['image0'].shape
#     _, _, H1, W1 = data['image1'].shape
    
#     scale0 = data['scale0'][:,None] if 'scale0' in data else torch.ones((N,1,1),device=device)
#     scale1 = data['scale1'][:,None] if 'scale1' in data else torch.ones((N,1,1),device=device)
#     offsets0 = data['offsets0'][:,None] if 'offsets0' in data else torch.zeros((N,1,1),device=device)
#     offsets1 = data['offsets1'][:,None] if 'offsets1' in data else torch.zeros((N,1,1),device=device)
#     h0, w0, h1, w1 = map(lambda x: x // scale, [H0, W0, H1, W1])

    
#     grid_pt0_c = create_meshgrid(h0, w0, False, device).reshape(1, h0*w0, 2).repeat(N, 1, 1)    # [N, hw, 2]
#     grid_pt0_i = (scale * grid_pt0_c + 4) * scale0 + offsets0
#     grid_pt1_c = create_meshgrid(h1, w1, False, device).reshape(1, h1*w1, 2).repeat(N, 1, 1)
#     grid_pt1_i = (scale * grid_pt1_c + 4) * scale1 + offsets1

#     if 'mask0' in data:
#         grid_pt0_i = mask_pts_at_padded_regions(grid_pt0_i, data['mask0'])
#         grid_pt1_i = mask_pts_at_padded_regions(grid_pt1_i, data['mask1'])


#     _, w_pt0_i = warp_kpts(grid_pt0_i, data['depth0'], data['depth1'], data['T_0to1'], data['K0'], data['K1'])
#     _, w_pt1_i = warp_kpts(grid_pt1_i, data['depth1'], data['depth0'], data['T_1to0'], data['K1'], data['K0'])
#     w_pt0_c = ((w_pt0_i - offsets1) / scale1) / scale
#     w_pt1_c = ((w_pt1_i - offsets0) / scale0) / scale

#     # 3. check if mutual nearest neighbor
#     w_pt0_c_round = w_pt0_c[:, :, :].long()
#     nearest_index1 = w_pt0_c_round[..., 0] + w_pt0_c_round[..., 1] * w1
#     w_pt1_c_round = w_pt1_c[:, :, :].long()
#     nearest_index0 = w_pt1_c_round[..., 0] + w_pt1_c_round[..., 1] * w0

#     # corner case: out of boundary
#     def out_bound_mask(pt, w, h):
#         return (pt[..., 0] < 0) + (pt[..., 0] >= w) + (pt[..., 1] < 0) + (pt[..., 1] >= h)
#     nearest_index1[out_bound_mask(w_pt0_c_round, w1, h1)] = 0
#     nearest_index0[out_bound_mask(w_pt1_c_round, w0, h0)] = 0

#     loop_back = torch.stack([nearest_index0[_b][_i] for _b, _i in enumerate(nearest_index1)], dim=0)
#     correct_0to1 = loop_back == torch.arange(h0*w0, device=device)[None].repeat(N, 1)
#     correct_0to1[:, 0] = False  # ignore the top-left corner

#     # 4. construct a gt conf_matrix
#     conf_matrix_gt = torch.zeros(N, h0*w0, h1*w1, device=device)
#     b_ids, i_ids = torch.where(correct_0to1 != 0)
#     j_ids = nearest_index1[b_ids, i_ids]

#     conf_matrix_gt[b_ids, i_ids, j_ids] = 1
#     data.update({'conf_matrix_gt': conf_matrix_gt})
    
    
#     if len(b_ids) > 0:
#         offsets0 = offsets0[b_ids,0]
#         offsets1 = offsets1[b_ids,0]
#         scale0 = scale0[b_ids,0]
#         scale1 = scale1[b_ids,0]
        
#         coords0_d8 = torch.stack([i_ids % w0, torch.div(i_ids, w0,rounding_mode='trunc')],dim=1)
#         coords1_d8 = torch.stack([j_ids % w0, torch.div(j_ids, w0,rounding_mode='trunc')],dim=1)
        
#         neg_mask = (torch.rand(len(coords0_d8)) < neg_rate).to(device)
#         num_neg = torch.sum(neg_mask)
#         random_coords = torch.randint(low=0,high=H0//2, size=(2,num_neg,2),device=device)
#         lt_off = torch.randint_like(coords0_d8, low=0,high=4)
#         coords0_d2 = coords0_d8 * 4 + lt_off
#         coords0_d2[neg_mask] = random_coords[0]
#         coords0_d2_i = (coords0_d2) * 2 * scale0 + offsets0
            
#         coords1_d2 = coords1_d8 * 4 + 2
#         coords1_d2[neg_mask] = random_coords[1]
#         coords1_d2_i = (coords1_d2) * 2 * scale1 + offsets1
        
        
#         m0 = []
#         m1 = []
#         w_coords0_i = []
#         w_coords1_i = []
#         for i in range(N):
#             m = (b_ids == i)
#             _m0, _w_coords0_i = warp_kpts(coords0_d2_i[m][None], data['depth0'][[i]], data['depth1'][[i]], data['T_0to1'][[i]], data['K0'][[i]], data['K1'][[i]])
#             m0.append(_m0[0])
#             w_coords0_i.append(_w_coords0_i[0])
#             _m1, _w_coords1_i = warp_kpts(coords1_d2_i[m][None], data['depth1'][[i]], data['depth0'][[i]], data['T_1to0'][[i]], data['K1'][[i]], data['K0'][[i]])
#             w_coords1_i.append(_w_coords1_i[0])
#             m1.append(_m1[0])
#         w_coords0_i = torch.cat(w_coords0_i,dim=0)
#         w_coords1_i = torch.cat(w_coords1_i,dim=0)
#         delta0 = (w_coords0_i - coords1_d2_i) / scale1 / 2
#         delta1 = (w_coords1_i - coords0_d2_i) / scale0 / 2
#         delta = torch.cat([delta0, delta1],dim=-1)
#         m0 = torch.cat(m0,dim=0) 
#         m1 = torch.cat(m1,dim=0)
#         m_step1 = torch.stack([m0,m1],dim=-1)
        
#         # step2
#         coords1_d2_step2 = ((w_coords0_i - offsets1) / scale1 / 2).round() + torch.randint_like(coords0_d8, low=-1,high=2)
#         coords1_d2_step2[neg_mask] = torch.randint(low=0, high=H0//2, size=(num_neg,2),device=device).float()
#         vm = ((coords1_d2_step2>0) & (coords1_d2_step2<H0//2)).all(dim=-1)
#         coords1_d2_step2[~vm] = torch.randint(low=0, high=H0//2, size=(torch.sum(~vm),2),device=device).float()
#         coords1_d2_step2_i = (coords1_d2_step2) * 2 * scale1 + offsets1
#         delta0_step2 = (w_coords0_i - coords1_d2_step2_i) / scale1 / 2
        
#         m0_step2 = m0
#         m1_step2 = []
#         delta1_step2 = []
#         for i in range(N):
#             m = (b_ids == i)
#             _m1, w_coords1_d2_i = warp_kpts(coords1_d2_step2_i[m][None], data['depth1'][[i]], data['depth0'][[i]], data['T_1to0'][[i]], data['K1'][[i]], data['K0'][[i]])
#             delta1_step2.append((w_coords1_d2_i[0] - coords0_d2_i[m]))
#             m1_step2.append(_m1[0])
#         delta1_step2 = torch.cat(delta1_step2, dim=0) / scale0 / 2
#         m1_step2 = torch.cat(m1_step2,dim=0)
#         m0_step2 = m0_step2 #& (torch.abs(delta0_step2)<radius2).all(dim=-1)
#         m1_step2 = m1_step2 #& (torch.abs(delta1_step2)<radius2).all(dim=-1)
#         delta_step2 = torch.cat([delta0_step2,delta1_step2],dim=-1)
#         m_step2 = torch.stack([m0_step2, m1_step2], dim=-1)
                
#         pose = data['T_0to1']
#         R = pose[:,:3,:3]
#         t = pose[:,:3,3]
#         ast = torch.zeros((N,3,3),device=device)
#         ast[:,0,1] = -t[:,2]
#         ast[:,0,2] = t[:,1]
#         ast[:,1,0] = t[:,2]
#         ast[:,1,2] = -t[:,0]
#         ast[:,2,0] = -t[:,1]
#         ast[:,2,1] = t[:,0]
#         Fm = data['K1'].inverse().transpose(1,2) @ ast @ R @ data['K0'].inverse()
        
#         if len(b_ids) > 0:
#             data.update({
#                 'b_ids': b_ids,
#                 'c0': coords0_d2,
#                 'c1': coords1_d2,
#                 'delta': delta,
#                 'm' : m_step1,
#                 'c1_step2' : coords1_d2_step2, 
#                 'delta_step2' : delta_step2,
#                 'm_step2' : m_step2,
#                 'Fm': Fm
#             })

def spvs_coarse_base(data,scale=8,neg_rate=0.2,radius1=3.5,radius2=1.5):
    device = data['image0'].device
    N, _, H0, W0 = data['image0'].shape
    _, _, H1, W1 = data['image1'].shape
    
    scale0 = data['scale0'][:,None] if 'scale0' in data else torch.ones((N,1,1),device=device)
    scale1 = data['scale1'][:,None] if 'scale1' in data else torch.ones((N,1,1),device=device)
    offsets0 = data['offsets0'][:,None] if 'offsets0' in data else torch.zeros((N,1,1),device=device)
    offsets1 = data['offsets1'][:,None] if 'offsets1' in data else torch.zeros((N,1,1),device=device)
    h0, w0, h1, w1 = map(lambda x: x // scale, [H0, W0, H1, W1])

    
    grid_pt0_c = create_meshgrid(h0, w0, False, device).reshape(1, h0*w0, 2).repeat(N, 1, 1)    # [N, hw, 2]
    grid_pt0_i = (scale * grid_pt0_c + 4) * scale0 + offsets0
    grid_pt1_c = create_meshgrid(h1, w1, False, device).reshape(1, h1*w1, 2).repeat(N, 1, 1)
    grid_pt1_i = (scale * grid_pt1_c + 4) * scale1 + offsets1

    if 'mask0' in data:
        grid_pt0_i = mask_pts_at_padded_regions(grid_pt0_i, data['mask0'])
        grid_pt1_i = mask_pts_at_padded_regions(grid_pt1_i, data['mask1'])


    _, w_pt0_i = warp_kpts(grid_pt0_i, data['depth0'], data['depth1'], data['T_0to1'], data['K0'], data['K1'])
    _, w_pt1_i = warp_kpts(grid_pt1_i, data['depth1'], data['depth0'], data['T_1to0'], data['K1'], data['K0'])
    w_pt0_c = ((w_pt0_i - offsets1) / scale1) / scale
    w_pt1_c = ((w_pt1_i - offsets0) / scale0) / scale

    # 3. check if mutual nearest neighbor
    w_pt0_c_round = w_pt0_c[:, :, :].long()
    nearest_index1 = w_pt0_c_round[..., 0] + w_pt0_c_round[..., 1] * w1
    w_pt1_c_round = w_pt1_c[:, :, :].long()
    nearest_index0 = w_pt1_c_round[..., 0] + w_pt1_c_round[..., 1] * w0

    # corner case: out of boundary
    def out_bound_mask(pt, w, h):
        return (pt[..., 0] < 0) + (pt[..., 0] >= w) + (pt[..., 1] < 0) + (pt[..., 1] >= h)
    nearest_index1[out_bound_mask(w_pt0_c_round, w1, h1)] = 0
    nearest_index0[out_bound_mask(w_pt1_c_round, w0, h0)] = 0

    loop_back = torch.stack([nearest_index0[_b][_i] for _b, _i in enumerate(nearest_index1)], dim=0)
    correct_0to1 = loop_back == torch.arange(h0*w0, device=device)[None].repeat(N, 1)
    correct_0to1[:, 0] = False  # ignore the top-left corner

    # 4. construct a gt conf_matrix
    conf_matrix_gt = torch.zeros(N, h0*w0, h1*w1, device=device)
    b_ids, i_ids = torch.where(correct_0to1 != 0)
    j_ids = nearest_index1[b_ids, i_ids]

    conf_matrix_gt[b_ids, i_ids, j_ids] = 1
    data.update({'conf_matrix_gt': conf_matrix_gt})
    
    
    if len(b_ids) > 0:
        offsets0 = offsets0[b_ids,0]
        offsets1 = offsets1[b_ids,0]
        scale0 = scale0[b_ids,0]
        scale1 = scale1[b_ids,0]
        
        coords0_d8 = torch.stack([i_ids % w0, torch.div(i_ids, w0,rounding_mode='trunc')],dim=1)
        coords1_d8 = torch.stack([j_ids % w0, torch.div(j_ids, w0,rounding_mode='trunc')],dim=1)
        
        lt_off = torch.randint_like(coords0_d8, low=0,high=4)
        coords0_d2 = coords0_d8 * 4 + lt_off
        coords0_d2_i = (coords0_d2) * 2 * scale0 + offsets0
            
        coords1_d2 = coords1_d8 * 4 + 2
        coords1_d2_i = (coords1_d2) * 2 * scale1 + offsets1
        
        
        m0 = []
        m1 = []
        w_coords0_i = []
        w_coords1_i = []
        for i in range(N):
            m = (b_ids == i)
            _m0, _w_coords0_i = warp_kpts(coords0_d2_i[m][None], data['depth0'][[i]], data['depth1'][[i]], data['T_0to1'][[i]], data['K0'][[i]], data['K1'][[i]])
            m0.append(_m0[0])
            w_coords0_i.append(_w_coords0_i[0])
            _m1, _w_coords1_i = warp_kpts(coords1_d2_i[m][None], data['depth1'][[i]], data['depth0'][[i]], data['T_1to0'][[i]], data['K1'][[i]], data['K0'][[i]])
            w_coords1_i.append(_w_coords1_i[0])
            m1.append(_m1[0])
        w_coords0_i = torch.cat(w_coords0_i,dim=0)
        w_coords1_i = torch.cat(w_coords1_i,dim=0)
        delta0 = (w_coords0_i - coords1_d2_i) / scale1 / 2
        delta1 = (w_coords1_i - coords0_d2_i) / scale0 / 2
        delta = torch.cat([delta0, delta1],dim=-1)
        m0 = torch.cat(m0,dim=0) 
        m1 = torch.cat(m1,dim=0)
        m_step1 = torch.stack([m0,m1],dim=-1)
        
        # step2
        coords1_d2_step2 = ((w_coords0_i - offsets1) / scale1 / 2).round() + torch.randint_like(coords0_d8, low=-2,high=3)
        vm = ((coords1_d2_step2>0) & (coords1_d2_step2<H0//2)).all(dim=-1)
        coords1_d2_step2[~vm] = torch.randint(low=0, high=H0//2, size=(torch.sum(~vm),2),device=device).float()
        coords1_d2_step2_i = (coords1_d2_step2) * 2 * scale1 + offsets1
        delta0_step2 = (w_coords0_i - coords1_d2_step2_i) / scale1 / 2
        
        m0_step2 = m0
        m1_step2 = []
        delta1_step2 = []
        for i in range(N):
            m = (b_ids == i)
            _m1, w_coords1_d2_i = warp_kpts(coords1_d2_step2_i[m][None], data['depth1'][[i]], data['depth0'][[i]], data['T_1to0'][[i]], data['K1'][[i]], data['K0'][[i]])
            delta1_step2.append((w_coords1_d2_i[0] - coords0_d2_i[m]))
            m1_step2.append(_m1[0])
        delta1_step2 = torch.cat(delta1_step2, dim=0) / scale0 / 2
        m1_step2 = torch.cat(m1_step2,dim=0)
        m0_step2 = m0_step2 #& (torch.abs(delta0_step2)<radius2).all(dim=-1)
        m1_step2 = m1_step2 #& (torch.abs(delta1_step2)<radius2).all(dim=-1)
        delta_step2 = torch.cat([delta0_step2,delta1_step2],dim=-1)
        m_step2 = torch.stack([m0_step2, m1_step2], dim=-1)
                
        pose = data['T_0to1']
        R = pose[:,:3,:3]
        t = pose[:,:3,3]
        ast = torch.zeros((N,3,3),device=device)
        ast[:,0,1] = -t[:,2]
        ast[:,0,2] = t[:,1]
        ast[:,1,0] = t[:,2]
        ast[:,1,2] = -t[:,0]
        ast[:,2,0] = -t[:,1]
        ast[:,2,1] = t[:,0]
        Fm = data['K1'].inverse().transpose(1,2) @ ast @ R @ data['K0'].inverse()
        
        if len(b_ids) > 0:
            data.update({
                'b_ids': b_ids,
                'c0': coords0_d2,
                'c1': coords1_d2,
                'delta': delta,
                'm' : m_step1,
                'c1_step2' : coords1_d2_step2, 
                'delta_step2' : delta_step2,
                'm_step2' : m_step2,
                'Fm': Fm
            })

def spvs_coarse_base_together(data,scale=8,radius=3):
    device = data['image0'].device
    N, _, H0, W0 = data['image0'].shape
    _, _, H1, W1 = data['image1'].shape
    
    scale0 = data['scale0'][:,None] if 'scale0' in data else torch.ones((N,1,1),device=device)
    scale1 = data['scale1'][:,None] if 'scale1' in data else torch.ones((N,1,1),device=device)
    offsets0 = data['offsets0'][:,None] if 'offsets0' in data else torch.zeros((N,1,1),device=device)
    offsets1 = data['offsets1'][:,None] if 'offsets1' in data else torch.zeros((N,1,1),device=device)
    h0, w0, h1, w1 = map(lambda x: x // scale, [H0, W0, H1, W1])

    
    grid_pt0_c = create_meshgrid(h0, w0, False, device).reshape(1, h0*w0, 2).repeat(N, 1, 1)    # [N, hw, 2]
    grid_pt0_i = (scale * grid_pt0_c + 4) * scale0 + offsets0
    grid_pt1_c = create_meshgrid(h1, w1, False, device).reshape(1, h1*w1, 2).repeat(N, 1, 1)
    grid_pt1_i = (scale * grid_pt1_c + 4) * scale1 + offsets1

    if 'mask0' in data:
        grid_pt0_i = mask_pts_at_padded_regions(grid_pt0_i, data['mask0'])
        grid_pt1_i = mask_pts_at_padded_regions(grid_pt1_i, data['mask1'])


    _, w_pt0_i = warp_kpts(grid_pt0_i, data['depth0'], data['depth1'], data['T_0to1'], data['K0'], data['K1'])
    _, w_pt1_i = warp_kpts(grid_pt1_i, data['depth1'], data['depth0'], data['T_1to0'], data['K1'], data['K0'])
    w_pt0_c = ((w_pt0_i - offsets1) / scale1) / scale
    w_pt1_c = ((w_pt1_i - offsets0) / scale0) / scale

    # 3. check if mutual nearest neighbor
    w_pt0_c_round = w_pt0_c[:, :, :].long()
    nearest_index1 = w_pt0_c_round[..., 0] + w_pt0_c_round[..., 1] * w1
    w_pt1_c_round = w_pt1_c[:, :, :].long()
    nearest_index0 = w_pt1_c_round[..., 0] + w_pt1_c_round[..., 1] * w0

    # corner case: out of boundary
    def out_bound_mask(pt, w, h):
        return (pt[..., 0] < 0) + (pt[..., 0] >= w) + (pt[..., 1] < 0) + (pt[..., 1] >= h)
    nearest_index1[out_bound_mask(w_pt0_c_round, w1, h1)] = 0
    nearest_index0[out_bound_mask(w_pt1_c_round, w0, h0)] = 0

    loop_back = torch.stack([nearest_index0[_b][_i] for _b, _i in enumerate(nearest_index1)], dim=0)
    correct_0to1 = loop_back == torch.arange(h0*w0, device=device)[None].repeat(N, 1)
    correct_0to1[:, 0] = False  # ignore the top-left corner

    # 4. construct a gt conf_matrix
    conf_matrix_gt = torch.zeros(N, h0*w0, h1*w1, device=device)
    b_ids, i_ids = torch.where(correct_0to1 != 0)
    j_ids = nearest_index1[b_ids, i_ids]

    conf_matrix_gt[b_ids, i_ids, j_ids] = 1
    data.update({'conf_matrix_gt': conf_matrix_gt})
    
    
    if len(b_ids) > 0:
        offsets0 = offsets0[b_ids]
        offsets1 = offsets1[b_ids]
        scale0 = scale0[b_ids]
        scale1 = scale1[b_ids]
        
        coords0_d8 = torch.stack([i_ids % w0, torch.div(i_ids, w0,rounding_mode='trunc')],dim=1)
        coords1_d8 = torch.stack([j_ids % w0, torch.div(j_ids, w0,rounding_mode='trunc')],dim=1)
        c0_d2 = (coords0_d8 + 0.5) * 4
        c1_d2 = (coords1_d8 + 0.5) * 4
        window_coords = create_meshgrid(4,4,False,device).flatten(start_dim=1,end_dim=2) + 0.5
        coords0_d2_window = coords0_d8[:,None,:] * 4 + window_coords
        coords1_d2_window = coords1_d8[:,None,:] * 4 + window_coords
        
        coords0_d2_window_i = (coords0_d2_window) * 2 * scale0 + offsets0
        coords1_d2_window_i = (coords1_d2_window) * 2 * scale1 + offsets1

        center0_i = (c0_d2[:,None]) * 2 * scale0 + offsets0
        center1_i = (c1_d2[:,None]) * 2 * scale1 + offsets1
        
        
        m0 = []
        m1 = []
        w_coords0_i = []
        w_coords1_i = []
        for i in range(N):
            m = (b_ids == i)
            _m0, _w_coords0_i = warp_kpts_window(coords0_d2_window_i[m], data['depth0'][[i]], data['depth1'][[i]], data['T_0to1'][[i]], data['K0'][[i]], data['K1'][[i]])
            m0.append(_m0)
            w_coords0_i.append(_w_coords0_i)
            _m1, _w_coords1_i = warp_kpts_window(coords1_d2_window_i[m], data['depth1'][[i]], data['depth0'][[i]], data['T_1to0'][[i]], data['K1'][[i]], data['K0'][[i]])
            w_coords1_i.append(_w_coords1_i)
            m1.append(_m1)
        w_coords0_i = torch.cat(w_coords0_i,dim=0)
        w_coords1_i = torch.cat(w_coords1_i,dim=0)
        delta0 = (w_coords0_i - center1_i) / scale1 / 2
        delta1 = (w_coords1_i - center0_i) / scale0 / 2
        delta = torch.cat([delta0, delta1],dim=0) / radius
        m0 = torch.cat(m0,dim=0) 
        m1 = torch.cat(m1,dim=0)
        m_step1 = torch.cat([m0,m1],dim=0)
        
                
        pose = data['T_0to1']
        R = pose[:,:3,:3]
        t = pose[:,:3,3]
        ast = torch.zeros((N,3,3),device=device)
        ast[:,0,1] = -t[:,2]
        ast[:,0,2] = t[:,1]
        ast[:,1,0] = t[:,2]
        ast[:,1,2] = -t[:,0]
        ast[:,2,0] = -t[:,1]
        ast[:,2,1] = t[:,0]
        Fm = data['K1'].inverse().transpose(1,2) @ ast @ R @ data['K0'].inverse()
        
        if len(b_ids) > 0:
            data.update({
                'b_ids': b_ids,
                'c0' : c0_d2,
                'c1' : c1_d2,
                'offsets': delta,
                'm' : m_step1,
                'Fm': Fm
            })

def spvs_coarse_together_twostage(data,scale=8,radius1=3,radius2=1.5):
    device = data['image0'].device
    N, _, H0, W0 = data['image0'].shape
    _, _, H1, W1 = data['image1'].shape
    
    scale0 = data['scale0'][:,None] if 'scale0' in data else torch.ones((N,1,1),device=device)
    scale1 = data['scale1'][:,None] if 'scale1' in data else torch.ones((N,1,1),device=device)
    offsets0 = data['offsets0'][:,None] if 'offsets0' in data else torch.zeros((N,1,1),device=device)
    offsets1 = data['offsets1'][:,None] if 'offsets1' in data else torch.zeros((N,1,1),device=device)
    h0, w0, h1, w1 = map(lambda x: x // scale, [H0, W0, H1, W1])

    
    grid_pt0_c = create_meshgrid(h0, w0, False, device).reshape(1, h0*w0, 2).repeat(N, 1, 1)    # [N, hw, 2]
    grid_pt0_i = (scale * grid_pt0_c + 4) * scale0 + offsets0
    grid_pt1_c = create_meshgrid(h1, w1, False, device).reshape(1, h1*w1, 2).repeat(N, 1, 1)
    grid_pt1_i = (scale * grid_pt1_c + 4) * scale1 + offsets1

    if 'mask0' in data:
        grid_pt0_i = mask_pts_at_padded_regions(grid_pt0_i, data['mask0'])
        grid_pt1_i = mask_pts_at_padded_regions(grid_pt1_i, data['mask1'])


    _, w_pt0_i = warp_kpts(grid_pt0_i, data['depth0'], data['depth1'], data['T_0to1'], data['K0'], data['K1'])
    _, w_pt1_i = warp_kpts(grid_pt1_i, data['depth1'], data['depth0'], data['T_1to0'], data['K1'], data['K0'])
    w_pt0_c = ((w_pt0_i - offsets1) / scale1) / scale
    w_pt1_c = ((w_pt1_i - offsets0) / scale0) / scale

    # 3. check if mutual nearest neighbor
    w_pt0_c_round = w_pt0_c[:, :, :].long()
    nearest_index1 = w_pt0_c_round[..., 0] + w_pt0_c_round[..., 1] * w1
    w_pt1_c_round = w_pt1_c[:, :, :].long()
    nearest_index0 = w_pt1_c_round[..., 0] + w_pt1_c_round[..., 1] * w0

    # corner case: out of boundary
    def out_bound_mask(pt, w, h):
        return (pt[..., 0] < 0) + (pt[..., 0] >= w) + (pt[..., 1] < 0) + (pt[..., 1] >= h)
    nearest_index1[out_bound_mask(w_pt0_c_round, w1, h1)] = 0
    nearest_index0[out_bound_mask(w_pt1_c_round, w0, h0)] = 0

    loop_back = torch.stack([nearest_index0[_b][_i] for _b, _i in enumerate(nearest_index1)], dim=0)
    correct_0to1 = loop_back == torch.arange(h0*w0, device=device)[None].repeat(N, 1)
    correct_0to1[:, 0] = False  # ignore the top-left corner

    # 4. construct a gt conf_matrix
    conf_matrix_gt = torch.zeros(N, h0*w0, h1*w1, device=device)
    b_ids, i_ids = torch.where(correct_0to1 != 0)
    j_ids = nearest_index1[b_ids, i_ids]

    conf_matrix_gt[b_ids, i_ids, j_ids] = 1
    data.update({'conf_matrix_gt': conf_matrix_gt})
    
    
    if len(b_ids) > 0:
        offsets0 = offsets0[b_ids]
        offsets1 = offsets1[b_ids]
        scale0 = scale0[b_ids]
        scale1 = scale1[b_ids]
        
        coords0_d8 = torch.stack([i_ids % w0, torch.div(i_ids, w0,rounding_mode='trunc')],dim=1)
        coords1_d8 = torch.stack([j_ids % w0, torch.div(j_ids, w0,rounding_mode='trunc')],dim=1)
        c0_d2 = (coords0_d8 + 0.5) * 4
        c1_d2 = (coords1_d8 + 0.5) * 4
        window_coords = create_meshgrid(4,4,False,device).flatten(start_dim=1,end_dim=2) + 0.5
        coords0_d2_window = coords0_d8[:,None,:] * 4 + window_coords
        coords1_d2_window = coords1_d8[:,None,:] * 4 + window_coords
        
        coords0_d2_window_i = (coords0_d2_window) * 2 * scale0 + offsets0
        coords1_d2_window_i = (coords1_d2_window) * 2 * scale1 + offsets1

        center0_i = (c0_d2[:,None]) * 2 * scale0 + offsets0
        center1_i = (c1_d2[:,None]) * 2 * scale1 + offsets1
        
        m0 = []
        m1 = []
        w_coords0_i = []
        w_coords1_i = []
        for i in range(N):
            m = (b_ids == i)
            _m0, _w_coords0_i = warp_kpts_window(coords0_d2_window_i[m], data['depth0'][[i]], data['depth1'][[i]], data['T_0to1'][[i]], data['K0'][[i]], data['K1'][[i]])
            m0.append(_m0)
            w_coords0_i.append(_w_coords0_i)
            _m1, _w_coords1_i = warp_kpts_window(coords1_d2_window_i[m], data['depth1'][[i]], data['depth0'][[i]], data['T_1to0'][[i]], data['K1'][[i]], data['K0'][[i]])
            w_coords1_i.append(_w_coords1_i)
            m1.append(_m1)
        w_coords0_i = torch.cat(w_coords0_i,dim=0)
        w_coords1_i = torch.cat(w_coords1_i,dim=0)
        delta0 = (w_coords0_i - center1_i) / scale1 / 2
        delta1 = (w_coords1_i - center0_i) / scale0 / 2
        delta = torch.cat([delta0, delta1],dim=0) / radius1
        m0 = torch.cat(m0,dim=0) 
        m1 = torch.cat(m1,dim=0)
        warp_m = torch.cat([m0,m1],dim=0)

        # prepare matches for the second stage (3x3) optimization
        # coords0_step2 = coords0_d8 * 4 + torch.randint_like(coords0_d8,low=0,high=4) + 0.5
        # coords1_step2 = coords1_d8 * 4 + torch.randint_like(coords0_d8,low=0,high=4) + 0.5
        # coords0_step2_i = (coords0_step2) * 2 * scale0[:,0] + offsets0[:,0]
        # coords1_step2_i = (coords1_step2) * 2 * scale1[:,0] + offsets1[:,0]
        random_off = torch.randint_like(coords0_d8,low=1,high=3)
        coords0_step2 = coords0_d8 * 4 + random_off + 0.5
        coords0_step2_i = (coords0_step2) * 2 * scale0[:,0] + offsets0[:,0]
        coords1_step2 = coords1_d8 * 4 + random_off + 0.5
        coords1_step2_i = (coords1_step2) * 2 * scale1[:,0] + offsets1[:,0]
        m0 = []
        m1 = []
        w_coords0_i = []
        w_coords1_i = []
        for i in range(N):
            m = (b_ids == i)
            _m0, _w_coords0_i = warp_kpts(coords0_step2_i[m][None], data['depth0'][[i]], data['depth1'][[i]], data['T_0to1'][[i]], data['K0'][[i]], data['K1'][[i]])
            m0.append(_m0[0])
            w_coords0_i.append(_w_coords0_i[0])
            _m1, _w_coords1_i = warp_kpts(coords1_step2_i[m][None], data['depth1'][[i]], data['depth0'][[i]], data['T_1to0'][[i]], data['K1'][[i]], data['K0'][[i]])
            w_coords1_i.append(_w_coords1_i[0])
            m1.append(_m1[0])
        w_coords0_i = torch.cat(w_coords0_i,dim=0)
        w_coords1_i = torch.cat(w_coords1_i,dim=0)
        delta0 = (w_coords0_i - coords1_step2_i) / scale1.squeeze(1) / 2
        delta1 = (w_coords1_i - coords0_step2_i) / scale0.squeeze(1) / 2
        delta_step2 = torch.cat([delta0, delta1],dim=0) / radius2
        m0 = torch.cat(m0,dim=0) 
        m1 = torch.cat(m1,dim=0)
        m_step2 = torch.cat([m0,m1],dim=0)

        # random_index = torch.randint(low=0,high=16,size=(len(coords0_d8),))
        # random_index = (torch.ones((len(coords0_d8),)) * 5).int()
        # first_index = torch.arange(len(coords0_d8))
        # coords0_step2 = coords0_d2_window[first_index,random_index]
        # coords0_step2_i = coords0_d2_window_i[first_index,random_index]
        # w_coords0_step2_i = w_coords0_i[first_index,random_index]
        # coords1_step2 = ((w_coords0_step2_i - offsets1.squeeze()) / scale1.squeeze() / 2).int() + torch.randint_like(coords0_step2,low=-1,high=2) + 0.5
        # coords1_step2_i = (coords1_step2) * 2 * scale1.squeeze() + offsets1.squeeze()
        # m0 = m0[first_index,random_index]
        # m1 = []
        # w_coords0_i = []
        # w_coords1_i = []
        # for i in range(N):
        #     m = (b_ids == i)
        #     _m1, _w_coords1_i = warp_kpts(coords1_step2_i[m][None], data['depth1'][[i]], data['depth0'][[i]], data['T_1to0'][[i]], data['K1'][[i]], data['K0'][[i]])
        #     w_coords1_i.append(_w_coords1_i[0])
        #     m1.append(_m1[0])
        # m1 = torch.cat(m1,dim=0)
        # w_coords1_step2_i = torch.cat(w_coords1_i,dim=0)
        # m_step2 = torch.cat([m0,m1],dim=0)
        # delta0 = (w_coords0_step2_i - coords1_step2_i) / scale1.squeeze() / 2
        # delta1 = (w_coords1_step2_i - coords0_step2_i) / scale0.squeeze() / 2 
        # delta_step2 = torch.cat([delta0,delta1],dim=0) / radius2

        delta = torch.cat([delta,delta_step2.unsqueeze(1)],dim=1)
        warp_m = torch.cat([warp_m,m_step2.unsqueeze(1)],dim=1)
        
                
        pose = data['T_0to1']
        R = pose[:,:3,:3]
        t = pose[:,:3,3]
        ast = torch.zeros((N,3,3),device=device)
        ast[:,0,1] = -t[:,2]
        ast[:,0,2] = t[:,1]
        ast[:,1,0] = t[:,2]
        ast[:,1,2] = -t[:,0]
        ast[:,2,0] = -t[:,1]
        ast[:,2,1] = t[:,0]
        Fm = data['K1'].inverse().transpose(1,2) @ ast @ R @ data['K0'].inverse()
        
        if len(b_ids) > 0:
            data.update({
                'b_ids': b_ids,
                'c0' : c0_d2,
                'c1' : c1_d2,
                'offsets': delta,
                'm' : warp_m,
                'c0_step2' : coords0_step2,
                'c1_step2' : coords1_step2,
                'Fm': Fm
            })

def spvs_coarse_together_81(data,scale=8,radius1=3,radius2=1.5,matches_per_sample=1000):
    device = data['image0'].device
    N, _, H0, W0 = data['image0'].shape
    _, _, H1, W1 = data['image1'].shape
    
    scale0 = data['scale0'][:,None] if 'scale0' in data else torch.ones((N,1,1),device=device)
    scale1 = data['scale1'][:,None] if 'scale1' in data else torch.ones((N,1,1),device=device)
    offsets0 = data['offsets0'][:,None] if 'offsets0' in data else torch.zeros((N,1,1),device=device)
    offsets1 = data['offsets1'][:,None] if 'offsets1' in data else torch.zeros((N,1,1),device=device)
    h0, w0, h1, w1 = map(lambda x: x // scale, [H0, W0, H1, W1])

    
    grid_pt0_c = create_meshgrid(h0, w0, False, device).reshape(1, h0*w0, 2).repeat(N, 1, 1)    # [N, hw, 2]
    grid_pt0_i = (grid_pt0_c+0.5) * scale * scale0 + offsets0
    grid_pt1_c = create_meshgrid(h1, w1, False, device).reshape(1, h1*w1, 2).repeat(N, 1, 1)
    grid_pt1_i = (grid_pt1_c+0.5) * scale * scale1 + offsets1

    if 'mask0' in data:
        grid_pt0_i = mask_pts_at_padded_regions(grid_pt0_i, data['mask0'])
        grid_pt1_i = mask_pts_at_padded_regions(grid_pt1_i, data['mask1'])


    _, w_pt0_i = warp_kpts(grid_pt0_i, data['depth0'], data['depth1'], data['T_0to1'], data['K0'], data['K1'])
    _, w_pt1_i = warp_kpts(grid_pt1_i, data['depth1'], data['depth0'], data['T_1to0'], data['K1'], data['K0'])
    w_pt0_c = ((w_pt0_i - offsets1) / scale1) / scale
    w_pt1_c = ((w_pt1_i - offsets0) / scale0) / scale

    # 3. check if mutual nearest neighbor
    w_pt0_c_round = w_pt0_c[:, :, :].long()
    nearest_index1 = w_pt0_c_round[..., 0] + w_pt0_c_round[..., 1] * w1
    w_pt1_c_round = w_pt1_c[:, :, :].long()
    nearest_index0 = w_pt1_c_round[..., 0] + w_pt1_c_round[..., 1] * w0

    # corner case: out of boundary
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

        offsets0 = offsets0[b_ids]
        offsets1 = offsets1[b_ids]
        scale0 = scale0[b_ids]
        scale1 = scale1[b_ids]
        
        coords0_d8 = torch.stack([i_ids % w0, torch.div(i_ids, w0,rounding_mode='trunc')],dim=1)
        coords1_d8 = torch.stack([j_ids % w0, torch.div(j_ids, w0,rounding_mode='trunc')],dim=1)
        c0_d2 = (coords0_d8 + 0.5) * 4
        c1_d2 = (coords1_d8 + 0.5) * 4
        window_coords = create_meshgrid(4,4,False,device).flatten(start_dim=1,end_dim=2) + 0.5
        coords0_d2_window = coords0_d8[:,None,:] * 4 + window_coords
        coords1_d2_window = coords1_d8[:,None,:] * 4 + window_coords
        
        coords0_d2_window_i = (coords0_d2_window) * 2 * scale0 + offsets0
        coords1_d2_window_i = (coords1_d2_window) * 2 * scale1 + offsets1

        center0_i = (c0_d2[:,None]) * 2 * scale0 + offsets0
        center1_i = (c1_d2[:,None]) * 2 * scale1 + offsets1
        
        m0 = []
        m1 = []
        w_coords0_i = []
        w_coords1_i = []
        for i in range(N):
            m = (b_ids == i)
            _m0, _w_coords0_i = warp_kpts_window(coords0_d2_window_i[m], data['depth0'][[i]], data['depth1'][[i]], data['T_0to1'][[i]], data['K0'][[i]], data['K1'][[i]])
            m0.append(_m0)
            w_coords0_i.append(_w_coords0_i)
            _m1, _w_coords1_i = warp_kpts_window(coords1_d2_window_i[m], data['depth1'][[i]], data['depth0'][[i]], data['T_1to0'][[i]], data['K1'][[i]], data['K0'][[i]])
            w_coords1_i.append(_w_coords1_i)
            m1.append(_m1)
        w_coords0_i = torch.cat(w_coords0_i,dim=0)
        w_coords1_i = torch.cat(w_coords1_i,dim=0)
        delta0 = (w_coords0_i - center1_i) / scale1 / 2
        delta1 = (w_coords1_i - center0_i) / scale0 / 2
        delta = torch.cat([delta0, delta1],dim=0) / radius1
        m0 = torch.cat(m0,dim=0) 
        m1 = torch.cat(m1,dim=0)
        warp_m = torch.cat([m0,m1],dim=0)

        # prepare matches for the second stage (3x3) optimization
        # random_off = torch.randint_like(coords0_d8,low=3,high=5)
        # coords0_step2 = coords0_d8 * 8 + random_off + 0.5
        # coords0_step2_i = (coords0_step2) * scale0[:,0] + offsets0[:,0]
        # coords1_step2 = coords1_d8 * 8 + random_off + 0.5
        # coords1_step2_i = (coords1_step2) * scale1[:,0] + offsets1[:,0]
        # m0 = []
        # m1 = []
        # w_coords0_i = []
        # w_coords1_i = []
        # for i in range(N):
        #     m = (b_ids == i)
        #     _m0, _w_coords0_i = warp_kpts(coords0_step2_i[m][None], data['depth0'][[i]], data['depth1'][[i]], data['T_0to1'][[i]], data['K0'][[i]], data['K1'][[i]])
        #     m0.append(_m0[0])
        #     w_coords0_i.append(_w_coords0_i[0])
        #     _m1, _w_coords1_i = warp_kpts(coords1_step2_i[m][None], data['depth1'][[i]], data['depth0'][[i]], data['T_1to0'][[i]], data['K1'][[i]], data['K0'][[i]])
        #     w_coords1_i.append(_w_coords1_i[0])
        #     m1.append(_m1[0])
        # w_coords0_i = torch.cat(w_coords0_i,dim=0)
        # w_coords1_i = torch.cat(w_coords1_i,dim=0)
        # delta0 = (w_coords0_i - coords1_step2_i) / scale1.squeeze(1)
        # delta1 = (w_coords1_i - coords0_step2_i) / scale0.squeeze(1)
        # delta_step2 = torch.cat([delta0, delta1],dim=0) / radius2
        # m0 = torch.cat(m0,dim=0) 
        # m1 = torch.cat(m1,dim=0)
        # m_step2 = torch.cat([m0,m1],dim=0)

        # prepare matches for the second stage (3x3) optimization
        random_off = torch.randint_like(coords0_d8,low=3,high=5)
        coords0_step2 = coords0_d8 * 8 + random_off + 0.5
        coords0_step2_i = (coords0_step2) * scale0[:,0] + offsets0[:,0]
        m0 = []
        w_coords0_i = []
        for i in range(N):
            m = (b_ids == i)
            _m0, _w_coords0_i = warp_kpts(coords0_step2_i[m][None], data['depth0'][[i]], data['depth1'][[i]], data['T_0to1'][[i]], data['K0'][[i]], data['K1'][[i]])
            m0.append(_m0[0])
            w_coords0_i.append(_w_coords0_i[0])
        w_coords0_i = torch.cat(w_coords0_i,dim=0)
        coords1_step2 = ((w_coords0_i - offsets1[:,0]) / scale1[:,0]).int() + torch.randint_like(coords0_step2,low=-1,high=2) + 0.5
        coords1_step2_i = (coords1_step2) * scale1[:,0] + offsets1[:,0]
        
        m1 = []
        w_coords1_i = []
        for i in range(N):
            m = (b_ids == i)
            _m1, _w_coords1_i = warp_kpts(coords1_step2_i[m][None], data['depth1'][[i]], data['depth0'][[i]], data['T_1to0'][[i]], data['K1'][[i]], data['K0'][[i]])
            w_coords1_i.append(_w_coords1_i[0])
            m1.append(_m1[0])
        w_coords1_i = torch.cat(w_coords1_i,dim=0)
        delta0 = (w_coords0_i - coords1_step2_i) / scale1.squeeze(1)
        delta1 = (w_coords1_i - coords0_step2_i) / scale0.squeeze(1)
        delta_step2 = torch.cat([delta0, delta1],dim=0) / radius2
        m0 = torch.cat(m0,dim=0) 
        m1 = torch.cat(m1,dim=0)
        m_step2 = torch.cat([m0,m1],dim=0)


        delta = torch.cat([delta,delta_step2.unsqueeze(1)],dim=1)
        warp_m = torch.cat([warp_m,m_step2.unsqueeze(1)],dim=1)
        
                
        # pose = data['T_0to1']
        # R = pose[:,:3,:3]
        # t = pose[:,:3,3]
        # ast = torch.zeros((N,3,3),device=device)
        # ast[:,0,1] = -t[:,2]
        # ast[:,0,2] = t[:,1]
        # ast[:,1,0] = t[:,2]
        # ast[:,1,2] = -t[:,0]
        # ast[:,2,0] = -t[:,1]
        # ast[:,2,1] = t[:,0]
        # Fm = data['K1'].inverse().transpose(1,2) @ ast @ R @ data['K0'].inverse()
        
        if len(b_ids) > 0:
            data.update({
                'b_ids': b_ids,
                'c0' : c0_d2,
                'c1' : c1_d2,
                'offsets': delta,
                'm' : warp_m,
                'c0_step2' : coords0_step2,
                'c1_step2' : coords1_step2,
                # 'Fm': Fm
            })


def spvs_coarse_together_82_simplified(data,scale=8,radius1=3):
    device = data['image0'].device
    N, _, H0, W0 = data['image0'].shape
    _, _, H1, W1 = data['image1'].shape
    
    scale0 = data['scale0'][:,None] if 'scale0' in data else torch.ones((N,1,1),device=device)
    scale1 = data['scale1'][:,None] if 'scale1' in data else torch.ones((N,1,1),device=device)
    offsets0 = data['offsets0'][:,None] if 'offsets0' in data else torch.zeros((N,1,1),device=device)
    offsets1 = data['offsets1'][:,None] if 'offsets1' in data else torch.zeros((N,1,1),device=device)
    h0, w0, h1, w1 = map(lambda x: x // scale, [H0, W0, H1, W1])

    
    grid_pt0_c = create_meshgrid(h0, w0, False, device).reshape(1, h0*w0, 2).repeat(N, 1, 1)    # [N, hw, 2]
    grid_pt0_i = (grid_pt0_c+0.5) * scale * scale0 + offsets0
    grid_pt1_c = create_meshgrid(h1, w1, False, device).reshape(1, h1*w1, 2).repeat(N, 1, 1)
    grid_pt1_i = (grid_pt1_c+0.5) * scale * scale1 + offsets1

    if 'mask0' in data:
        grid_pt0_i = mask_pts_at_padded_regions(grid_pt0_i, data['mask0'])
        grid_pt1_i = mask_pts_at_padded_regions(grid_pt1_i, data['mask1'])


    _, w_pt0_i = warp_kpts(grid_pt0_i, data['depth0'], data['depth1'], data['T_0to1'], data['K0'], data['K1'])
    _, w_pt1_i = warp_kpts(grid_pt1_i, data['depth1'], data['depth0'], data['T_1to0'], data['K1'], data['K0'])
    w_pt0_c = ((w_pt0_i - offsets1) / scale1) / scale
    w_pt1_c = ((w_pt1_i - offsets0) / scale0) / scale

    # 3. check if mutual nearest neighbor
    w_pt0_c_round = w_pt0_c[:, :, :].long()
    nearest_index1 = w_pt0_c_round[..., 0] + w_pt0_c_round[..., 1] * w1
    w_pt1_c_round = w_pt1_c[:, :, :].long()
    nearest_index0 = w_pt1_c_round[..., 0] + w_pt1_c_round[..., 1] * w0

    # corner case: out of boundary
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
        offsets0 = offsets0[b_ids]
        offsets1 = offsets1[b_ids]
        scale0 = scale0[b_ids]
        scale1 = scale1[b_ids]
        
        coords0_d8 = torch.stack([i_ids % w0, torch.div(i_ids, w0,rounding_mode='trunc')],dim=1)
        coords1_d8 = torch.stack([j_ids % w0, torch.div(j_ids, w0,rounding_mode='trunc')],dim=1)
        c0_d2 = (coords0_d8 + 0.5) * 4
        c1_d2 = (coords1_d8 + 0.5) * 4
        window_coords = create_meshgrid(4,4,False,device).flatten(start_dim=1,end_dim=2) + 0.5
        coords0_d2_window = coords0_d8[:,None,:] * 4 + window_coords
        coords1_d2_window = coords1_d8[:,None,:] * 4 + window_coords
        
        coords0_d2_window_i = (coords0_d2_window) * 2 * scale0 + offsets0
        coords1_d2_window_i = (coords1_d2_window) * 2 * scale1 + offsets1

        center0_i = (c0_d2[:,None]) * 2 * scale0 + offsets0
        center1_i = (c1_d2[:,None]) * 2 * scale1 + offsets1
        
        m0 = []
        m1 = []
        w_coords0_i = []
        w_coords1_i = []
        for i in range(N):
            m = (b_ids == i)
            _m0, _w_coords0_i = warp_kpts_window(coords0_d2_window_i[m], data['depth0'][[i]], data['depth1'][[i]], data['T_0to1'][[i]], data['K0'][[i]], data['K1'][[i]])
            m0.append(_m0)
            w_coords0_i.append(_w_coords0_i)
            _m1, _w_coords1_i = warp_kpts_window(coords1_d2_window_i[m], data['depth1'][[i]], data['depth0'][[i]], data['T_1to0'][[i]], data['K1'][[i]], data['K0'][[i]])
            w_coords1_i.append(_w_coords1_i)
            m1.append(_m1)
        w_coords0_i = torch.cat(w_coords0_i,dim=0)
        w_coords1_i = torch.cat(w_coords1_i,dim=0)
        delta0 = (w_coords0_i - center1_i) / scale1 / 2
        delta1 = (w_coords1_i - center0_i) / scale0 / 2
        delta = torch.cat([delta0, delta1],dim=0) / radius1
        m0 = torch.cat(m0,dim=0) 
        m1 = torch.cat(m1,dim=0)
        warp_m = torch.cat([m0,m1],dim=0)

        if len(b_ids) > 0:
            data.update({
                'b_ids': b_ids,
                'c0' : c0_d2,
                'c1' : c1_d2,
                'offsets': delta,
                'm' : warp_m,
            })


def spvs_coarse_together_82_best1(data,scale=8,radius1=3,radius2=2):
    device = data['image0'].device
    N, _, H0, W0 = data['image0'].shape
    _, _, H1, W1 = data['image1'].shape
    
    scale0 = data['scale0'][:,None] if 'scale0' in data else torch.ones((N,1,1),device=device)
    scale1 = data['scale1'][:,None] if 'scale1' in data else torch.ones((N,1,1),device=device)
    offsets0 = data['offsets0'][:,None] if 'offsets0' in data else torch.zeros((N,1,1),device=device)
    offsets1 = data['offsets1'][:,None] if 'offsets1' in data else torch.zeros((N,1,1),device=device)
    h0, w0, h1, w1 = map(lambda x: x // scale, [H0, W0, H1, W1])

    
    grid_pt0_c = create_meshgrid(h0, w0, False, device).reshape(1, h0*w0, 2).repeat(N, 1, 1)    # [N, hw, 2]
    grid_pt0_i = (grid_pt0_c+0.5) * scale * scale0 + offsets0
    grid_pt1_c = create_meshgrid(h1, w1, False, device).reshape(1, h1*w1, 2).repeat(N, 1, 1)
    grid_pt1_i = (grid_pt1_c+0.5) * scale * scale1 + offsets1

    if 'mask0' in data:
        grid_pt0_i = mask_pts_at_padded_regions(grid_pt0_i, data['mask0'])
        grid_pt1_i = mask_pts_at_padded_regions(grid_pt1_i, data['mask1'])


    _, w_pt0_i = warp_kpts(grid_pt0_i, data['depth0'], data['depth1'], data['T_0to1'], data['K0'], data['K1'])
    _, w_pt1_i = warp_kpts(grid_pt1_i, data['depth1'], data['depth0'], data['T_1to0'], data['K1'], data['K0'])
    w_pt0_c = ((w_pt0_i - offsets1) / scale1) / scale
    w_pt1_c = ((w_pt1_i - offsets0) / scale0) / scale

    # 3. check if mutual nearest neighbor
    w_pt0_c_round = w_pt0_c[:, :, :].long()
    nearest_index1 = w_pt0_c_round[..., 0] + w_pt0_c_round[..., 1] * w1
    w_pt1_c_round = w_pt1_c[:, :, :].long()
    nearest_index0 = w_pt1_c_round[..., 0] + w_pt1_c_round[..., 1] * w0

    # corner case: out of boundary
    def out_bound_mask(pt, w, h):
        return (pt[..., 0] < 0) + (pt[..., 0] >= w) + (pt[..., 1] < 0) + (pt[..., 1] >= h)
    nearest_index1[out_bound_mask(w_pt0_c_round, w1, h1)] = 0
    nearest_index0[out_bound_mask(w_pt1_c_round, w0, h0)] = 0

    loop_back = torch.stack([nearest_index0[_b][_i] for _b, _i in enumerate(nearest_index1)], dim=0)
    correct_0to1 = loop_back == torch.arange(h0*w0, device=device)[None].repeat(N, 1)
    correct_0to1[:, 0] = False  # ignore the top-left corner

    # 4. construct a gt conf_matrix
    conf_matrix_gt = torch.zeros(N, h0*w0, h1*w1, device=device)
    b_ids, i_ids = torch.where(correct_0to1 != 0)
    j_ids = nearest_index1[b_ids, i_ids]

    conf_matrix_gt[b_ids, i_ids, j_ids] = 1
    data.update({'conf_matrix_gt': conf_matrix_gt})
    
    
    if len(b_ids) > 0:
        offsets0 = offsets0[b_ids]
        offsets1 = offsets1[b_ids]
        scale0 = scale0[b_ids]
        scale1 = scale1[b_ids]
        
        coords0_d8 = torch.stack([i_ids % w0, torch.div(i_ids, w0,rounding_mode='trunc')],dim=1)
        coords1_d8 = torch.stack([j_ids % w0, torch.div(j_ids, w0,rounding_mode='trunc')],dim=1)
        c0_d2 = (coords0_d8 + 0.5) * 4
        c1_d2 = (coords1_d8 + 0.5) * 4
        window_coords = create_meshgrid(4,4,False,device).flatten(start_dim=1,end_dim=2) + 0.5
        coords0_d2_window = coords0_d8[:,None,:] * 4 + window_coords
        coords1_d2_window = coords1_d8[:,None,:] * 4 + window_coords
        
        coords0_d2_window_i = (coords0_d2_window) * 2 * scale0 + offsets0
        coords1_d2_window_i = (coords1_d2_window) * 2 * scale1 + offsets1

        center0_i = (c0_d2[:,None]) * 2 * scale0 + offsets0
        center1_i = (c1_d2[:,None]) * 2 * scale1 + offsets1
        
        m0 = []
        m1 = []
        w_coords0_i = []
        w_coords1_i = []
        for i in range(N):
            m = (b_ids == i)
            _m0, _w_coords0_i = warp_kpts_window(coords0_d2_window_i[m], data['depth0'][[i]], data['depth1'][[i]], data['T_0to1'][[i]], data['K0'][[i]], data['K1'][[i]])
            m0.append(_m0)
            w_coords0_i.append(_w_coords0_i)
            _m1, _w_coords1_i = warp_kpts_window(coords1_d2_window_i[m], data['depth1'][[i]], data['depth0'][[i]], data['T_1to0'][[i]], data['K1'][[i]], data['K0'][[i]])
            w_coords1_i.append(_w_coords1_i)
            m1.append(_m1)
        w_coords0_i = torch.cat(w_coords0_i,dim=0)
        w_coords1_i = torch.cat(w_coords1_i,dim=0)
        delta0 = (w_coords0_i - center1_i) / scale1 / 2
        delta1 = (w_coords1_i - center0_i) / scale0 / 2
        delta = torch.cat([delta0, delta1],dim=0) / radius1
        m0 = torch.cat(m0,dim=0) 
        m1 = torch.cat(m1,dim=0)
        warp_m = torch.cat([m0,m1],dim=0)


        
        # prepare matches for the second stage (4x4) optimization
        # coords0_d1 = (coords0_d8 + 0.5) * 8
        # coords1_d1 = (coords1_d8 + 0.5) * 8
        random_off = torch.randint_like(coords0_d8,low=3,high=6)
        coords0_d1 = coords0_d8 * 8 + random_off
        coords0_step2_i = (coords0_d1) * scale0[:,0] + offsets0[:,0]
        m0 = []
        w_coords0_i = []
        for i in range(N):
            m = (b_ids == i)
            _m0, _w_coords0_i = warp_kpts(coords0_step2_i[m][None], data['depth0'][[i]], data['depth1'][[i]], data['T_0to1'][[i]], data['K0'][[i]], data['K1'][[i]])
            m0.append(_m0[0])
            w_coords0_i.append(_w_coords0_i[0])
        w_coords0_i = torch.cat(w_coords0_i,dim=0)
        coords1_d1 = ((w_coords0_i - offsets1[:,0]) / scale1[:,0]).round() + torch.randint_like(coords0_d1,low=-1,high=2)

        window_coords = create_meshgrid(2,2,False,device).flatten(start_dim=1,end_dim=2) - 0.5
        coords0_d1_window = coords0_d1[:,None,:] + window_coords
        coords1_d1_window = coords1_d1[:,None,:] + window_coords
        
        coords0_d1_window_i = (coords0_d1_window) * scale0 + offsets0
        coords1_d1_window_i = (coords1_d1_window) * scale1 + offsets1

        center0_i = (coords0_d1[:,None]) * scale0 + offsets0
        center1_i = (coords1_d1[:,None]) * scale1 + offsets1
        
        m0 = []
        m1 = []
        w_coords0_i = []
        w_coords1_i = []
        for i in range(N):
            m = (b_ids == i)
            _m0, _w_coords0_i = warp_kpts_window(coords0_d1_window_i[m], data['depth0'][[i]], data['depth1'][[i]], data['T_0to1'][[i]], data['K0'][[i]], data['K1'][[i]])
            m0.append(_m0)
            w_coords0_i.append(_w_coords0_i)
            _m1, _w_coords1_i = warp_kpts_window(coords1_d1_window_i[m], data['depth1'][[i]], data['depth0'][[i]], data['T_1to0'][[i]], data['K1'][[i]], data['K0'][[i]])
            w_coords1_i.append(_w_coords1_i)
            m1.append(_m1)
        w_coords0_i = torch.cat(w_coords0_i,dim=0)
        w_coords1_i = torch.cat(w_coords1_i,dim=0)
        delta0 = (w_coords0_i - center1_i) / scale1
        delta1 = (w_coords1_i - center0_i) / scale0
        delta_d1 = torch.cat([delta0, delta1],dim=0) / radius2
        m0 = torch.cat(m0,dim=0) 
        m1 = torch.cat(m1,dim=0)
        warp_m_d1 = torch.cat([m0,m1],dim=0)


        delta = torch.cat([delta,delta_d1],dim=1)
        warp_m = torch.cat([warp_m,warp_m_d1],dim=1)
        
        if len(b_ids) > 0:
            data.update({
                'b_ids': b_ids,
                'c0' : c0_d2,
                'c1' : c1_d2,
                'offsets': delta,
                'm' : warp_m,
                'c0_step2' : coords0_d1,
                'c1_step2' : coords1_d1,
                # 'Fm': Fm
            })

def spvs_coarse_together_1641(data,scale=16,radius1=3,radius2=1.5):
    device = data['image0'].device
    N, _, H0, W0 = data['image0'].shape
    _, _, H1, W1 = data['image1'].shape
    
    scale0 = data['scale0'][:,None] if 'scale0' in data else torch.ones((N,1,1),device=device)
    scale1 = data['scale1'][:,None] if 'scale1' in data else torch.ones((N,1,1),device=device)
    offsets0 = data['offsets0'][:,None] if 'offsets0' in data else torch.zeros((N,1,1),device=device)
    offsets1 = data['offsets1'][:,None] if 'offsets1' in data else torch.zeros((N,1,1),device=device)
    h0, w0, h1, w1 = map(lambda x: x // scale, [H0, W0, H1, W1])

    
    grid_pt0_c = create_meshgrid(h0, w0, False, device).reshape(1, h0*w0, 2).repeat(N, 1, 1)    # [N, hw, 2]
    grid_pt0_i = (scale * grid_pt0_c + scale/2) * scale0 + offsets0
    grid_pt1_c = create_meshgrid(h1, w1, False, device).reshape(1, h1*w1, 2).repeat(N, 1, 1)
    grid_pt1_i = (scale * grid_pt1_c + scale/2) * scale1 + offsets1

    if 'mask0' in data:
        grid_pt0_i = mask_pts_at_padded_regions(grid_pt0_i, data['mask0'])
        grid_pt1_i = mask_pts_at_padded_regions(grid_pt1_i, data['mask1'])


    _, w_pt0_i = warp_kpts(grid_pt0_i, data['depth0'], data['depth1'], data['T_0to1'], data['K0'], data['K1'])
    _, w_pt1_i = warp_kpts(grid_pt1_i, data['depth1'], data['depth0'], data['T_1to0'], data['K1'], data['K0'])
    w_pt0_c = ((w_pt0_i - offsets1) / scale1) / scale
    w_pt1_c = ((w_pt1_i - offsets0) / scale0) / scale

    # 3. check if mutual nearest neighbor
    w_pt0_c_round = w_pt0_c[:, :, :].long()
    nearest_index1 = w_pt0_c_round[..., 0] + w_pt0_c_round[..., 1] * w1
    w_pt1_c_round = w_pt1_c[:, :, :].long()
    nearest_index0 = w_pt1_c_round[..., 0] + w_pt1_c_round[..., 1] * w0

    # corner case: out of boundary
    def out_bound_mask(pt, w, h):
        return (pt[..., 0] < 0) + (pt[..., 0] >= w) + (pt[..., 1] < 0) + (pt[..., 1] >= h)
    nearest_index1[out_bound_mask(w_pt0_c_round, w1, h1)] = 0
    nearest_index0[out_bound_mask(w_pt1_c_round, w0, h0)] = 0

    loop_back = torch.stack([nearest_index0[_b][_i] for _b, _i in enumerate(nearest_index1)], dim=0)
    correct_0to1 = loop_back == torch.arange(h0*w0, device=device)[None].repeat(N, 1)
    correct_0to1[:, 0] = False  # ignore the top-left corner

    # 4. construct a gt conf_matrix
    conf_matrix_gt = torch.zeros(N, h0*w0, h1*w1, device=device)
    b_ids, i_ids = torch.where(correct_0to1 != 0)
    j_ids = nearest_index1[b_ids, i_ids]

    conf_matrix_gt[b_ids, i_ids, j_ids] = 1
    data.update({'conf_matrix_gt': conf_matrix_gt})
    
    
    if len(b_ids) > 0:
        offsets0 = offsets0[b_ids]
        offsets1 = offsets1[b_ids]
        scale0 = scale0[b_ids]
        scale1 = scale1[b_ids]
        
        coords0_d8 = torch.stack([i_ids % w0, torch.div(i_ids, w0,rounding_mode='trunc')],dim=1)
        coords1_d8 = torch.stack([j_ids % w0, torch.div(j_ids, w0,rounding_mode='trunc')],dim=1)
        c0_d2 = (coords0_d8 + 0.5) * 4
        c1_d2 = (coords1_d8 + 0.5) * 4
        window_coords = create_meshgrid(4,4,False,device).flatten(start_dim=1,end_dim=2) + 0.5
        coords0_d2_window = coords0_d8[:,None,:] * 4 + window_coords
        coords1_d2_window = coords1_d8[:,None,:] * 4 + window_coords
        
        coords0_d2_window_i = (coords0_d2_window) * (scale/4) * scale0 + offsets0
        coords1_d2_window_i = (coords1_d2_window) * (scale/4) * scale1 + offsets1

        center0_i = (c0_d2[:,None]) * (scale/4) * scale0 + offsets0
        center1_i = (c1_d2[:,None]) * (scale/4) * scale1 + offsets1
        
        m0 = []
        m1 = []
        w_coords0_i = []
        w_coords1_i = []
        for i in range(N):
            m = (b_ids == i)
            _m0, _w_coords0_i = warp_kpts_window(coords0_d2_window_i[m], data['depth0'][[i]], data['depth1'][[i]], data['T_0to1'][[i]], data['K0'][[i]], data['K1'][[i]])
            m0.append(_m0)
            w_coords0_i.append(_w_coords0_i)
            _m1, _w_coords1_i = warp_kpts_window(coords1_d2_window_i[m], data['depth1'][[i]], data['depth0'][[i]], data['T_1to0'][[i]], data['K1'][[i]], data['K0'][[i]])
            w_coords1_i.append(_w_coords1_i)
            m1.append(_m1)
        w_coords0_i = torch.cat(w_coords0_i,dim=0)
        w_coords1_i = torch.cat(w_coords1_i,dim=0)
        delta0 = (w_coords0_i - center1_i) / scale1 / (scale/4)
        delta1 = (w_coords1_i - center0_i) / scale0 / (scale/4)
        delta = torch.cat([delta0, delta1],dim=0) / radius1
        m0 = torch.cat(m0,dim=0) 
        m1 = torch.cat(m1,dim=0)
        warp_m = torch.cat([m0,m1],dim=0)

        # prepare matches for the second stage (3x3) optimization
        random_off = torch.randint_like(coords0_d8,low=int(scale/2-1),high=int(scale/2+1))
        coords0_step2 = coords0_d8 * scale + random_off + 0.5
        coords0_step2_i = (coords0_step2) * scale0[:,0] + offsets0[:,0]
        m0 = []
        w_coords0_i = []
        for i in range(N):
            m = (b_ids == i)
            _m0, _w_coords0_i = warp_kpts(coords0_step2_i[m][None], data['depth0'][[i]], data['depth1'][[i]], data['T_0to1'][[i]], data['K0'][[i]], data['K1'][[i]])
            m0.append(_m0[0])
            w_coords0_i.append(_w_coords0_i[0])
        w_coords0_i = torch.cat(w_coords0_i,dim=0)
        coords1_step2 = ((w_coords0_i - offsets1[:,0]) / scale1[:,0]).int() + torch.randint_like(coords0_step2,low=-1,high=2) + 0.5
        coords1_step2_i = (coords1_step2) * scale1[:,0] + offsets1[:,0]
        
        m1 = []
        w_coords1_i = []
        for i in range(N):
            m = (b_ids == i)
            _m1, _w_coords1_i = warp_kpts(coords1_step2_i[m][None], data['depth1'][[i]], data['depth0'][[i]], data['T_1to0'][[i]], data['K1'][[i]], data['K0'][[i]])
            w_coords1_i.append(_w_coords1_i[0])
            m1.append(_m1[0])
        w_coords1_i = torch.cat(w_coords1_i,dim=0)
        delta0 = (w_coords0_i - coords1_step2_i) / scale1.squeeze(1)
        delta1 = (w_coords1_i - coords0_step2_i) / scale0.squeeze(1)
        delta_step2 = torch.cat([delta0, delta1],dim=0) / radius2
        m0 = torch.cat(m0,dim=0) 
        m1 = torch.cat(m1,dim=0)
        m_step2 = torch.cat([m0,m1],dim=0)


        delta = torch.cat([delta,delta_step2.unsqueeze(1)],dim=1)
        warp_m = torch.cat([warp_m,m_step2.unsqueeze(1)],dim=1)
        
        if len(b_ids) > 0:
            data.update({
                'b_ids': b_ids,
                'c0' : c0_d2,
                'c1' : c1_d2,
                'offsets': delta,
                'm' : warp_m,
                'c0_step2' : coords0_step2,
                'c1_step2' : coords1_step2,
                # 'Fm': Fm
            })


def spvs_coarse_together_3281(data,scale=8,radius1=3,radius2=1.5):
    device = data['image0'].device
    N, _, H0, W0 = data['image0'].shape
    _, _, H1, W1 = data['image1'].shape
    
    scale0 = data['scale0'][:,None] if 'scale0' in data else torch.ones((N,1,1),device=device)
    scale1 = data['scale1'][:,None] if 'scale1' in data else torch.ones((N,1,1),device=device)
    offsets0 = data['offsets0'][:,None] if 'offsets0' in data else torch.zeros((N,1,1),device=device)
    offsets1 = data['offsets1'][:,None] if 'offsets1' in data else torch.zeros((N,1,1),device=device)
    h0, w0, h1, w1 = map(lambda x: x // scale, [H0, W0, H1, W1])
    
    grid_pt0_c = create_meshgrid(h0, w0, False, device).reshape(1, h0*w0, 2).repeat(N, 1, 1)    # [N, hw, 2]
    grid_pt0_i = (scale * grid_pt0_c + 4) * scale0 + offsets0
    grid_pt1_c = create_meshgrid(h1, w1, False, device).reshape(1, h1*w1, 2).repeat(N, 1, 1)
    grid_pt1_i = (scale * grid_pt1_c + 4) * scale1 + offsets1

    if 'mask0' in data:
        grid_pt0_i = mask_pts_at_padded_regions(grid_pt0_i, data['mask0'])
        grid_pt1_i = mask_pts_at_padded_regions(grid_pt1_i, data['mask1'])


    _, w_pt0_i = warp_kpts(grid_pt0_i, data['depth0'], data['depth1'], data['T_0to1'], data['K0'], data['K1'])
    _, w_pt1_i = warp_kpts(grid_pt1_i, data['depth1'], data['depth0'], data['T_1to0'], data['K1'], data['K0'])
    w_pt0_c = ((w_pt0_i - offsets1) / scale1) / scale
    w_pt1_c = ((w_pt1_i - offsets0) / scale0) / scale

    # 3. check if mutual nearest neighbor
    w_pt0_c_round = w_pt0_c[:, :, :].long()
    nearest_index1 = w_pt0_c_round[..., 0] + w_pt0_c_round[..., 1] * w1
    w_pt1_c_round = w_pt1_c[:, :, :].long()
    nearest_index0 = w_pt1_c_round[..., 0] + w_pt1_c_round[..., 1] * w0

    # corner case: out of boundary
    def out_bound_mask(pt, w, h):
        return (pt[..., 0] < 0) + (pt[..., 0] >= w) + (pt[..., 1] < 0) + (pt[..., 1] >= h)
    nearest_index1[out_bound_mask(w_pt0_c_round, w1, h1)] = 0
    nearest_index0[out_bound_mask(w_pt1_c_round, w0, h0)] = 0

    loop_back = torch.stack([nearest_index0[_b][_i] for _b, _i in enumerate(nearest_index1)], dim=0)
    correct_0to1 = loop_back == torch.arange(h0*w0, device=device)[None].repeat(N, 1)
    correct_0to1[:, 0] = False  # ignore the top-left corner

    # 4. construct a gt conf_matrix
    conf_matrix_gt = torch.zeros(N, h0*w0, h1*w1, device=device)
    b_ids, i_ids = torch.where(correct_0to1 != 0)
    j_ids = nearest_index1[b_ids, i_ids]

    conf_matrix_gt[b_ids, i_ids, j_ids] = 1
    data.update({'conf_matrix_gt': conf_matrix_gt})

    ########################## 32 start ###################################
    # prepare coarse match for dino
    H0_32,W0_32,H1_32,W1_32 = map(lambda x: round(x/2/14)*14, [H0, W0, H1, W1])
    h0_32, w0_32, h1_32, w1_32 =  map(lambda x: x//14, [H0_32, W0_32, H1_32, W1_32])
    grid_pt0_c = create_meshgrid(h0_32, w0_32, False, device).reshape(1, h0_32*w0_32, 2).repeat(N, 1, 1)    # [N, hw, 2]
    grid_pt0_i = (14 * grid_pt0_c + 7) / H0_32 * H0 * scale0 + offsets0
    grid_pt1_c = create_meshgrid(h1_32, w1_32, False, device).reshape(1, h1_32*w1_32, 2).repeat(N, 1, 1)
    grid_pt1_i = (14 * grid_pt1_c + 7) / H0_32 * H0 * scale1 + offsets1
    if 'mask0' in data:
        [data['mask0_32'], data['mask1_32']] = F.interpolate(torch.stack([data['mask0'],data['mask1']], dim=0).float(),
                                                       (h0_32,w0_32),
                                                       mode='nearest',
                                                       recompute_scale_factor=False).bool()
        grid_pt0_i = mask_pts_at_padded_regions(grid_pt0_i, data['mask0_32'])
        grid_pt1_i = mask_pts_at_padded_regions(grid_pt1_i, data['mask1_32'])
    _, w_pt0_i = warp_kpts(grid_pt0_i, data['depth0'], data['depth1'], data['T_0to1'], data['K0'], data['K1'])
    _, w_pt1_i = warp_kpts(grid_pt1_i, data['depth1'], data['depth0'], data['T_1to0'], data['K1'], data['K0'])
    w_pt0_c = ((w_pt0_i - offsets1) / scale1) / H0 * H0_32 / 14
    w_pt1_c = ((w_pt1_i - offsets0) / scale0) / H0 * H0_32 / 14

    # 3. check if mutual nearest neighbor
    w_pt0_c_round = w_pt0_c[:, :, :].long()
    nearest_index1 = w_pt0_c_round[..., 0] + w_pt0_c_round[..., 1] * w1_32
    w_pt1_c_round = w_pt1_c[:, :, :].long()
    nearest_index0 = w_pt1_c_round[..., 0] + w_pt1_c_round[..., 1] * w0_32

    # corner case: out of boundary
    def out_bound_mask(pt, w, h):
        return (pt[..., 0] < 0) + (pt[..., 0] >= w) + (pt[..., 1] < 0) + (pt[..., 1] >= h)
    nearest_index1[out_bound_mask(w_pt0_c_round, w1_32, h1_32)] = 0
    nearest_index0[out_bound_mask(w_pt1_c_round, w0_32, h0_32)] = 0

    loop_back = torch.stack([nearest_index0[_b][_i] for _b, _i in enumerate(nearest_index1)], dim=0)
    correct_0to1 = loop_back == torch.arange(h0_32*w0_32, device=device)[None].repeat(N, 1)
    correct_0to1[:, 0] = False  # ignore the top-left corner

    # 4. construct a gt conf_matrix
    conf_matrix_gt = torch.zeros(N, h0_32*w0_32, h1_32*w1_32, device=device)
    b_ids_32, i_ids_32 = torch.where(correct_0to1 != 0)
    j_ids_32 = nearest_index1[b_ids_32, i_ids_32]

    conf_matrix_gt[b_ids_32, i_ids_32, j_ids_32] = 1
    data.update({'conf_matrix_gt_32': conf_matrix_gt})
    ########################## 32 end ###################################
    
    
    if len(b_ids) > 0:
        offsets0 = offsets0[b_ids]
        offsets1 = offsets1[b_ids]
        scale0 = scale0[b_ids]
        scale1 = scale1[b_ids]
        
        coords0_d8 = torch.stack([i_ids % w0, torch.div(i_ids, w0,rounding_mode='trunc')],dim=1)
        coords1_d8 = torch.stack([j_ids % w0, torch.div(j_ids, w0,rounding_mode='trunc')],dim=1)
        c0_d2 = (coords0_d8 + 0.5) * 4
        c1_d2 = (coords1_d8 + 0.5) * 4
        window_coords = create_meshgrid(4,4,False,device).flatten(start_dim=1,end_dim=2) + 0.5
        coords0_d2_window = coords0_d8[:,None,:] * 4 + window_coords
        coords1_d2_window = coords1_d8[:,None,:] * 4 + window_coords
        
        coords0_d2_window_i = (coords0_d2_window) * 2 * scale0 + offsets0
        coords1_d2_window_i = (coords1_d2_window) * 2 * scale1 + offsets1

        center0_i = (c0_d2[:,None]) * 2 * scale0 + offsets0
        center1_i = (c1_d2[:,None]) * 2 * scale1 + offsets1
        
        m0 = []
        m1 = []
        w_coords0_i = []
        w_coords1_i = []
        for i in range(N):
            m = (b_ids == i)
            _m0, _w_coords0_i = warp_kpts_window(coords0_d2_window_i[m], data['depth0'][[i]], data['depth1'][[i]], data['T_0to1'][[i]], data['K0'][[i]], data['K1'][[i]])
            m0.append(_m0)
            w_coords0_i.append(_w_coords0_i)
            _m1, _w_coords1_i = warp_kpts_window(coords1_d2_window_i[m], data['depth1'][[i]], data['depth0'][[i]], data['T_1to0'][[i]], data['K1'][[i]], data['K0'][[i]])
            w_coords1_i.append(_w_coords1_i)
            m1.append(_m1)
        w_coords0_i = torch.cat(w_coords0_i,dim=0)
        w_coords1_i = torch.cat(w_coords1_i,dim=0)
        delta0 = (w_coords0_i - center1_i) / scale1 / 2
        delta1 = (w_coords1_i - center0_i) / scale0 / 2
        delta = torch.cat([delta0, delta1],dim=0) / radius1
        m0 = torch.cat(m0,dim=0) 
        m1 = torch.cat(m1,dim=0)
        warp_m = torch.cat([m0,m1],dim=0)


        # prepare matches for the second stage (3x3) optimization
        random_off = torch.randint_like(coords0_d8,low=0,high=8)
        coords0_step2 = coords0_d8 * 8 + random_off + 0.5
        coords0_step2_i = (coords0_step2) * scale0[:,0] + offsets0[:,0]
        m0 = []
        w_coords0_i = []
        for i in range(N):
            m = (b_ids == i)
            _m0, _w_coords0_i = warp_kpts(coords0_step2_i[m][None], data['depth0'][[i]], data['depth1'][[i]], data['T_0to1'][[i]], data['K0'][[i]], data['K1'][[i]])
            m0.append(_m0[0])
            w_coords0_i.append(_w_coords0_i[0])
        w_coords0_i = torch.cat(w_coords0_i,dim=0)
        coords1_step2 = ((w_coords0_i - offsets1[:,0]) / scale1[:,0]).int() + torch.randint_like(coords0_step2,low=-1,high=2) + 0.5
        coords1_step2_i = (coords1_step2) * scale1[:,0] + offsets1[:,0]
        
        m1 = []
        w_coords1_i = []
        for i in range(N):
            m = (b_ids == i)
            _m1, _w_coords1_i = warp_kpts(coords1_step2_i[m][None], data['depth1'][[i]], data['depth0'][[i]], data['T_1to0'][[i]], data['K1'][[i]], data['K0'][[i]])
            w_coords1_i.append(_w_coords1_i[0])
            m1.append(_m1[0])
        w_coords1_i = torch.cat(w_coords1_i,dim=0)
        delta0 = (w_coords0_i - coords1_step2_i) / scale1.squeeze(1)
        delta1 = (w_coords1_i - coords0_step2_i) / scale0.squeeze(1)
        delta_step2 = torch.cat([delta0, delta1],dim=0) / radius2
        m0 = torch.cat(m0,dim=0) 
        m1 = torch.cat(m1,dim=0)
        m_step2 = torch.cat([m0,m1],dim=0)


        delta = torch.cat([delta,delta_step2.unsqueeze(1)],dim=1)
        warp_m = torch.cat([warp_m,m_step2.unsqueeze(1)],dim=1)
        
                
        # pose = data['T_0to1']
        # R = pose[:,:3,:3]
        # t = pose[:,:3,3]
        # ast = torch.zeros((N,3,3),device=device)
        # ast[:,0,1] = -t[:,2]
        # ast[:,0,2] = t[:,1]
        # ast[:,1,0] = t[:,2]
        # ast[:,1,2] = -t[:,0]
        # ast[:,2,0] = -t[:,1]
        # ast[:,2,1] = t[:,0]
        # Fm = data['K1'].inverse().transpose(1,2) @ ast @ R @ data['K0'].inverse()
        
        if len(b_ids) > 0:
            data.update({
                'b_ids': b_ids,
                'c0' : c0_d2,
                'c1' : c1_d2,
                'offsets': delta,
                'm' : warp_m,
                'c0_step2' : coords0_step2,
                'c1_step2' : coords1_step2,
                # 'Fm': Fm
            })

##############  ↓  Fine-Level supervision  ↓  ##############

@torch.no_grad()
def spvs_fine(data, config):
    """
    Update:
        data (dict):{
            "expec_f_gt": [M, 2]}
    """
    # 1. misc
    # w_pt0_i, pt1_i = data.pop('spv_w_pt0_i'), data.pop('spv_pt1_i')
    w_pt0_i, pt1_i = data['spv_w_pt0_i'], data['spv_pt1_i']
    scale = config['LOFTR']['RESOLUTION'][1]
    radius = config['LOFTR']['FINE_WINDOW_SIZE'] // 2

    # 2. get coarse prediction
    b_ids, i_ids, j_ids = data['b_ids'], data['i_ids'], data['j_ids']

    # 3. compute gt
    scale = scale * data['scale1'][b_ids] if 'scale0' in data else scale
    # `expec_f_gt` might exceed the window, i.e. abs(*) > 1, which would be filtered later
    expec_f_gt = (w_pt0_i[b_ids, i_ids] - pt1_i[b_ids, j_ids]) / scale / radius  # [M, 2]
    data.update({"expec_f_gt": expec_f_gt})


def compute_supervision_fine(data, config):
    data_source = data['dataset_name'][0]
    if data_source.lower() in ['scannet', 'megadepth']:
        spvs_fine(data, config)
    else:
        raise NotImplementedError

@torch.no_grad()
def mean_blur_tensor(tensor_image,k=3):
    kernel = torch.ones((tensor_image.shape[1],1,k,k)) / (k**2)
    kernel = kernel.to(tensor_image.device)
    tensor_image = torch.nn.functional.conv2d(input=tensor_image, weight=kernel,stride=(1,1),padding=(k//2,k//2),groups=tensor_image.shape[1])
    return tensor_image


