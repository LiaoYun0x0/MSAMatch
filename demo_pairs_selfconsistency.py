'''
test and show maching results on howp and cosfm datasets
'''
import os
import time
import numpy as np
import math
import cv2
import torch
from tqdm import tqdm
import json
from src.mathcer import Matcher
from src.validate_utils import totensor,  corner_error, sample_kpts
from src.cross_modality_datasets.image_augmentation import resize_image, crop_and_rotation_for_test

mean=[0.485, 0.456, 0.406]
std=[0.229, 0.224, 0.225]

weight_path = 'weights/best.ckpt'
cfg_path = f'{os.path.dirname(weight_path)}/cfg.json'
with open(cfg_path,'r') as f:
    cfg = json.load(f)

cfg['thresh'] = 0.2
cfg['high_thresh'] = 0.5
cfg['topk'] = 0

def prepare_pairs_COFSM():
    pairs = []
    data_dir = '/data2/data/remote_sceneing_dataset/MRSIDatasets'
    types = ['1optical-optical','2infrared-optical','3depth-optical','4map-optical','5SAR-optical','6day-night']
    for type in types:
        type_dir = os.path.join(data_dir, type)
        names = os.listdir(type_dir)
        names = [v for v in names if '-1' in v or '-3' in v]
        for name in names:
            p0 = os.path.join(type_dir, name)
            p1 = p0.replace('-1', '-2').replace('-3','-4')
            if not os.path.exists(p1):
                if 'jpg' in p1:
                    p1 = p1.replace('jpg','png')
                else:
                    p1 = p1.replace('png','jpg')
            pairs.append((p0,p1))
    return pairs

def prepare_pairs_HOWP():
    pairs = []
    data_dir = '/data2/data/remote_sceneing_dataset/Datasets'
    types = [v for v in os.listdir(data_dir) if v != 'Ground_truth']
    for type in types:
        type_dir = os.path.join(data_dir, type)
        names = os.listdir(type_dir)
        names = [v for v in names if '-1' in v or '-3' in v]
        for name in names:
            p0 = os.path.join(type_dir, name)
            p1 = p0.replace('-1', '-2').replace('-3', '-4')
            p1_name = os.path.splitext(p1)[0]
            for ext in ['.jpg','.JPG','.png','.PNG','.tif']:
                p1 = p1_name + ext
                if os.path.exists(p1):
                    break
            pairs.append((p0,p1))
    return pairs

def load_pair(pair, size=672):
    path0, path1 = pair
    img0 = cv2.imread(path0, 1)[...,::-1]
    img0, _ = resize_image(img0, size) 
    img1 = cv2.imread(path1, 1)[...,::-1]
    img1, _ = resize_image(img1, size)
    
    img2,M1to2 = crop_and_rotation_for_test(img0,crop_rate=0.9,degree=15)  
    img2,Mr = resize_image(img2,size)
    M1to2 = Mr @ M1to2
    img0 = img0 / 255.
    img1 = img1 / 255.
    img2 = img2 / 255.
    if len(img0.shape) == 3:
        img0 = (img0 - mean) / std 
        img1 = (img1 - mean) / std
        img2 = (img2 - mean) / std
        img0 = img0.transpose(2,0,1)[None]
        img1 = img1.transpose(2,0,1)[None]
        img2 = img2.transpose(2,0,1)[None]
    else:
        img0 = img0[None,None]
        img1 = img1[None,None]
        img2 = img2[None,None]
    data = {
            "image0" : torch.from_numpy(img0).float(),
            "image1" : torch.from_numpy(img1).float(),
            "image2" : torch.from_numpy(img2).float(),
            "M1to2" : torch.from_numpy(M1to2).float()
        }
    return data

def draw_image(img0,img1,qs,rs,lines=None,mask=None,skip=1):
    h0,w0,c0 = img0.shape
    h1,w1,c1 = img1.shape
    green = (0,255,0)
    red = (0,0,255)
    blue = (255,0,0)
    assert c0 == c1,'assert error'
    if lines is not None:
        for line in lines:
            line[:2] += 1e-6
            line[:2] = line[:2] / 8
            if np.abs(line[1]) >= np.abs(line[0]):
                p0 = (0,-line[2]/line[1])
                p1 = (1000,(-line[2]-1000*line[0])/line[1])
            else:
                p0 = (-line[2]/line[0],0)
                p1 = ((-line[2]-1000*line[1])/line[0],1000)
            cv2.line(img1,(int(p0[0]),int(p0[1])),(int(p1[0]),int(p1[1])),blue,1)
    oimg = np.zeros((max(h0,h1),w0+w1,c0),np.uint8)
    oimg[:h0,:w0,:] = img0
    oimg[:h1,w0:w0+w1,:] = img1
    for i,(q,r) in enumerate(zip(qs,rs)):
        if i % skip == 0:
            if mask is None:
                cv2.line(oimg,(int(q[0]),int(q[1])),(int(r[0]+w0),int(r[1])),green,1)
            else:
                if mask[i]:
                    cv2.line(oimg,(int(q[0]),int(q[1])),(int(r[0]+w0),int(r[1])),green,1)
    return oimg 

@torch.no_grad()
def eval(model, pairs, device, thresh=0.2, show=False):
    model.eval()
    infer_time = 0
    estimate_matrix_time = 0
    tbar = tqdm(pairs)
    ncms, rcms,rmses,srs = [],[],[],[]
    for pair in tbar:
        data = load_pair(pair)
        totensor(data,device)
        t1 = time.time()
        with torch.no_grad():
            src_pts_01, dst_pts_01 = model.forward_test(
                {"image0":data['image0'], "image1":data['image1']},
                thresh=thresh,topk=cfg['topk'],mode='lr')
            src_pts_02, dst_pts_02 = model.forward_test(
                {"image0":data['image2'], "image1":data['image1']},
                thresh=thresh,topk=cfg['topk'],mode='lr')
        
        h,w = data['image0'].shape[-2:]
        src_pts_01 = src_pts_01.cpu().numpy()
        dst_pts_01 = dst_pts_01.cpu().numpy()
        src_pts_02 = src_pts_02.cpu().numpy()
        dst_pts_02 = dst_pts_02.cpu().numpy()
        t2 = time.time()
        infer_time += (t2 - t1)

        try:
            H01, mask01 = cv2.findHomography(src_pts_01,dst_pts_01,cv2.RANSAC,3.0)
        except:
            H01 = None
        try:
            H02, mask02 = cv2.findHomography(src_pts_02,dst_pts_02,cv2.RANSAC,3.0)
        except:
            H02 = None

        if H01 is not None:
            ncm = np.sum(mask01)
            mask = (mask01.reshape(-1) ==1)
            rcm = ncm / len(src_pts_01)
            src_inliers = src_pts_01[mask]
            dst_inliers = dst_pts_01[mask]
            warp_src_inliers = np.concatenate([src_inliers, np.ones((len(src_inliers), 1))], axis=-1) @ H01.T
            warp_src_inliers = warp_src_inliers[:,:2] / warp_src_inliers[:,[-1]]
            dist = np.linalg.norm(dst_inliers - warp_src_inliers,axis=-1)
            rmse = math.sqrt((dist ** 2).sum() / max(len(dist),1) + 1e-6)
            if H02 is not None:
                H02_pse_gt = H01 @ np.linalg.inv(data['M1to2'].cpu().numpy())
                error = corner_error(w,h,H02,H02_pse_gt)
                sr = 1 if error < 5 else 0
            else:
                sr = 0
        else:
            ncm, rcm, rmse,sr = 0.,0.,3.,0.
            
            
        ncms.append(ncm)
        rcms.append(rcm)
        rmses.append(rmse)
        srs.append(sr)
        t3 = time.time()
        estimate_matrix_time += (t3 - t2)
        
        if show:
            if data['image0'].shape[1] == 1:
                bgr0 = (data['image0'].cpu().numpy() * 255)[0].transpose(1,2,0)
                bgr1 = (data['image1'].cpu().numpy() * 255)[0].transpose(1,2,0)
            else:
                bgr0 = (data['image0'][0].cpu().numpy().transpose(1,2,0) * std + mean) * 255
                bgr1 = (data['image1'][0].cpu().numpy().transpose(1,2,0) * std + mean) * 255

            if H01 is not None:
                if len(src_inliers) > 200:
                    sample_index = sample_kpts(src_inliers/512,dst_inliers/512, keep_size=200)
                    src_inliers = src_inliers[sample_index]
                    dst_inliers = dst_inliers[sample_index]
                match = draw_image(bgr0, bgr1, src_inliers, dst_inliers,skip=1)
            else:
                if len(src_pts_01) > 200:
                    sample_index = sample_kpts(src_pts_01/512,dst_pts_01/512, keep_size=200)
                    src_pts_01 = src_pts_01[sample_index]
                    dst_pts_01 = dst_pts_01[sample_index]
                match = draw_image(bgr0, bgr1, src_pts_01, dst_pts_01,skip=1)
            
            p0, p1 = pair
            p0s = p0.split('/')
            p1s = p1.split('/')
            name = f"{p0s[-2]}-{p0s[-1].split('.')[0]}_{p1s[-2]}-{p1s[-1].split('.')[0]}.jpg"
            cv2.imwrite(f'test_cross_modality/shows/howp_cosfm_gray/{name}', match)

    aucs = 0
    return aucs, np.mean(ncms), np.mean(rcms), np.mean(rmses), np.mean(srs)
        
        
@torch.no_grad()
def main(cfg):
    model = Matcher(cfg).to(cfg['device'])
    model.eval()
    
    # pairs = prepare_pairs_HOWP()
    pairs = prepare_pairs_COFSM()
    ckpts = torch.load(weight_path,weights_only=True)
    if 'model' in ckpts:
        ckpts = ckpts['model']
    model.load_state_dict(ckpts,strict=False)

    
    auc, ncms, rcms, rmses, srs = eval(model, pairs, cfg['device'])
    cs = f"auc: {str(np.around(auc, decimals=4))}\
                    ncms:{ncms}, rcms:{rcms}, rmses:{rmses}, sr:{srs}\n"
    print(cs)
        
if __name__ == "__main__":
    main(cfg)
