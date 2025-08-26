import torch
import numpy as np
import cv2
import math
import time
from tqdm import tqdm

def totensor(data,device):
    for k,v in data.items():
        if isinstance(v,torch.Tensor):
            data[k] = v.to(device)


def cal_reproj_dists_H(p1s, p2s, homography):
    """Compute the reprojection errors using the GT homography"""

    p1s_h = np.concatenate([p1s, np.ones([p1s.shape[0], 1])], axis=1)  # Homogenous
    p2s_proj_h = np.transpose(np.dot(homography, np.transpose(p1s_h)))
    p2s_proj = p2s_proj_h[:, :2] / p2s_proj_h[:, 2:]
    dist = np.sqrt(np.sum((p2s - p2s_proj) ** 2, axis=1))
    return dist

def relative_pose_error(T_0to1, R, t, ignore_gt_t_thr=0.0):
    # angle error between 2 vectors
    t_gt = T_0to1[:3, 3]
    n = np.linalg.norm(t) * np.linalg.norm(t_gt)
    t_err = np.rad2deg(np.arccos(np.clip(np.dot(t, t_gt) / n, -1.0, 1.0)))
    t_err = np.minimum(t_err, 180 - t_err)  # handle E ambiguity
    if np.linalg.norm(t_gt) < ignore_gt_t_thr:  # pure rotation is challenging
        t_err = 0

    # angle error between 2 rotation matrices
    R_gt = T_0to1[:3, :3]
    cos = (np.trace(np.dot(R.T, R_gt)) - 1) / 2
    cos = np.clip(cos, -1., 1.)  # handle numercial errors
    R_err = np.rad2deg(np.abs(np.arccos(cos)))

    return t_err, R_err

def estimate_pose(kpts0, kpts1, K0, K1, thresh, conf=0.99999):
    if len(kpts0) < 5:
        return None
    # normalize keypoints
    kpts0 = (kpts0 - K0[[0, 1], [2, 2]][None]) / K0[[0, 1], [0, 1]][None]
    kpts1 = (kpts1 - K1[[0, 1], [2, 2]][None]) / K1[[0, 1], [0, 1]][None]

    # normalize ransac threshold
    ransac_thr = thresh / np.mean([K0[0, 0], K0[1, 1], K1[0, 0], K1[1, 1]])
    # compute pose with cv2
    E, mask = cv2.findEssentialMat(kpts0, kpts1, np.eye(3), threshold=ransac_thr, prob=conf, method=cv2.RANSAC)
    if E is None:
        print("\nE is None while trying to recover pose.\n")
        return None

    # recover pose from E
    best_num_inliers = 0
    ret = None
    for _E in np.split(E, len(E) / 3):
        n, R, t, _ = cv2.recoverPose(_E, kpts0, kpts1, np.eye(3), 1e9, mask=mask)
        if n > best_num_inliers:
            ret = (R, t[:, 0], mask.ravel() > 0)
            best_num_inliers = n

    return ret

def corner_error(w,h, H_pred, H_gt):
    corners = np.array([[0,0,1],[w-1,0,1],[w-1,h-1,1],[0,h-1,1]],np.float32)
    w_pt_pred = corners @ H_pred.T
    w_pt_pred = w_pt_pred[:,:2] / w_pt_pred[:,[-1]]
    w_pt_gt = corners @ H_gt.T
    w_pt_gt = w_pt_gt[:,:2] / w_pt_gt[:,[-1]]
    error = np.sqrt(np.power(w_pt_gt - w_pt_pred,2).sum(axis=-1)).mean()
    return error

def error_auc(errors, thresholds=[1,3,5,10,20]):
    """
    Args:
        errors (list): [N,]
        thresholds (list)
    """
    errors = [0] + sorted(list(errors))
    recall = list(np.linspace(0, 1, len(errors)))

    aucs = []
    for thr in thresholds:
        last_index = np.searchsorted(errors, thr)
        y = recall[:last_index] + [recall[last_index-1]]
        x = errors[:last_index] + [thr]
        aucs.append(np.trapz(y, x) / thr)
    return aucs

def sample_kpts(pt0,pt1,std=0.1,neightbor=6.5,chunk_size=5000,keep_size=5000):
    if not isinstance(pt0, torch.Tensor):
        pt0, pt1 = torch.from_numpy(pt0), torch.from_numpy(pt1)
    pt = torch.cat([pt0,pt1],dim=-1)
    density = []
    num_matches = len(pt)
    chunks = math.ceil(num_matches / chunk_size)
    for i in range(chunks):
        _density = None
        for j in range(chunks):
            dist = torch.pow(pt[i*chunk_size:min((i+1)*chunk_size,num_matches)].unsqueeze(1) 
                                - pt[j*chunk_size:min((j+1)*chunk_size,num_matches)].unsqueeze(0),2).sum(dim=-1)
            if _density is None:
                _density = torch.exp(-dist / (2*std**2)).sum(dim=-1)
            else:
                _density = _density + torch.exp(-dist / (2*std**2)).sum(dim=-1)
        density.append(_density)
    density = torch.cat(density,dim=0)
    p = 1 / (density+1)
    # drop_mask = density < neightbor
    # p[drop_mask] = 1e-7 # Basically should have at least 10 perfect neighbours, or around 100 ok ones
    balanced_samples = torch.multinomial(p,  num_samples = min(keep_size,len(pt)), replacement=False)
    return balanced_samples

def ncm_metric(src_pts, dst_pts, mat, error=None,w=512,h=512):
    src_pts = np.concatenate([src_pts, np.ones((len(src_pts),1))],axis=-1)
    dst_pts_gt = src_pts @ mat.T
    dst_pts_gt = dst_pts_gt[:,:2] / dst_pts_gt[:,2:]
    
    dist = np.linalg.norm(dst_pts - dst_pts_gt,axis=-1)
    NCM = np.sum(dist < 3)
    # NFMS = len(dist) - NCMS
    RCM = NCM / max(len(dist),1)
    
    correct_dist = dist[dist < 3]
    RMSE = math.sqrt((correct_dist ** 2).sum() / max(len(correct_dist),1) + 1e-6)
    if len(correct_dist) >= 1:
        # SR = 1
        RMSE = math.sqrt((correct_dist ** 2).sum() / max(len(correct_dist),1) + 1e-6)
    else:
        # SR = 0
        RMSE = 3
    
    if error is not None:
        SR = 1. if error < 3 else 0.
    else:
        H_pred, _ = cv2.findHomography(src_pts,dst_pts,cv2.RANSAC,3.0)
        error  = corner_error(w,h,H_pred,mat)
        SR = 1. if error < 3 else 0.
    return NCM, RCM, RMSE, SR

@torch.no_grad()
def eval_auc(cfg, model, eval_loader, shuffle_times=1):
    model.eval()
    R_errors, t_errors, inliers = [],[],[]
    tbar = tqdm(eval_loader)
    total_matches = 0
    start_time = time.time() 
    infer_time = 0
    estimate_pose_time = 0
    for i,data in enumerate(tbar):
        totensor(data, cfg['device'])
        _t = time.time()
        with torch.no_grad():
            # with torch.amp.autocast(cfg['device']):
            src_pts, dst_pts = model.forward_test_nll(data, 
                                                thresh=cfg['thresh'],
                                                high_thresh=cfg['high_thresh'],
                                                mode=cfg['mode'],
                                                topk=cfg['topk'],
                                                )
            infer_time += (time.time() - _t)
            total_matches += len(src_pts)
            if len(src_pts) > 5000:
                sample_index = sample_kpts(src_pts/cfg['test_img_resize'],dst_pts/cfg['test_img_resize'])
                src_pts = src_pts[sample_index]
                dst_pts = dst_pts[sample_index]
            
        scale0 = data['scale0'][0] if 'scale0' in data else 1
        scale1 = data['scale1'][0] if 'scale1' in data else 1
        src_pts = (src_pts * scale0).cpu().numpy()
        dst_pts = (dst_pts * scale1).cpu().numpy()
        # infer_time += (time.time() - _t)
        
        
        T = data['T_0to1'][0].cpu().numpy()
        k0 = data['K0'][0].cpu().numpy()
        k1 = data['K1'][0].cpu().numpy()
        _t = time.time()
        for _ in range(shuffle_times):
            shuffling = np.random.permutation(np.arange(len(src_pts)))
            src_pts = src_pts[shuffling]
            dst_pts = dst_pts[shuffling]
            ret = estimate_pose(src_pts, dst_pts, k0, k1,thresh=0.5)
            if ret is None:
                R_errors.append(90)
                t_errors.append(90)
            else:
                R, t, _inliers = ret
                t_err, R_err = relative_pose_error(T, R, t, ignore_gt_t_thr=0.0)
                R_errors.append(R_err)
                t_errors.append(t_err)
        estimate_pose_time += (time.time() - _t)

    mean_matches_per_pair = total_matches / len(eval_loader)     
    R_errors = np.array(R_errors,dtype=np.float32)
    t_errors = np.array(t_errors,dtype=np.float32)
    # print(np.median(R_errors),np.median(t_errors))
    thresholds = [5, 10, 20, 30, 40, 50, 60, 70]
    # rauc = error_auc(R_errors, thresholds)
    # tauc = error_auc(t_errors, thresholds)
    # print(rauc)
    # print(tauc)
    pose_errors = np.maximum(R_errors,t_errors)
    aucs = error_auc(pose_errors, thresholds)
    cost_time = time.time() - start_time
    return aucs, mean_matches_per_pair, infer_time, estimate_pose_time, cost_time