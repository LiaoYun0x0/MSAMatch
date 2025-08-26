'''
show matching results on (Rocket, whu, SEMS) datasets
'''
import os
import numpy as np
import cv2
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import json
from src.mathcer import Matcher
from src.validate_utils import totensor,  sample_kpts
from src.cross_modality_datasets.RocketDataset import RocketDataset
from src.cross_modality_datasets.dataset import WhuDataset,SEMSDataset

mean=[0.485, 0.456, 0.406]
std=[0.229, 0.224, 0.225]

rocket_root_dir = '/data2/ML/WinMRSI/datasets/stage1'

nir_root_dir = '/data2/data/remote_sceneing_dataset/nirscene1'
nir_train_path = 'assets/nir_train.txt'
nir_test_path = 'assets/nir_test.txt'

whu_root_dir = '/data2/data/remote_sceneing_dataset/whu-opt-sar'
whu_train_path = 'assets/whu_train.txt'
whu_test_path = 'assets/whu_test.txt'

sems_root_dir = '/data2/SEMS'
sems_train_path = 'assets/sems_train.txt'
sems_test_path = 'assets/sems_test.txt'


weight_path = 'weights/best.ckpt'
cfg_path = f'{os.path.dirname(weight_path)}/cfg.json'

with open(cfg_path,'r') as f:
    cfg = json.load(f)

cfg['thresh'] = 0.2
cfg['high_thresh'] = 0.5
cfg['topk'] = 0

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
def eval(model, data_name, data_value, device, thresh=0.2):
    model.eval()
    tbar = tqdm(data_value)


    save_dir = f'shows/{data_name}'
    os.makedirs(save_dir, exist_ok=True)
    
    saves = 20
    skip = len(data_value) // saves
    for i,data in enumerate(tbar):
        if i % skip == 0:
            totensor(data, device)
            if data['image0'].shape[1] == 1:
                data['image0'] = torch.tile(data['image0'],(1,3,1,1))
                data['image1'] = torch.tile(data['image1'],(1,3,1,1))
            src_pts, dst_pts = model.forward_test(data,thresh=thresh,topk=cfg['topk'],mode='lr')
                
            src_pts = src_pts.cpu().numpy()
            dst_pts = dst_pts.cpu().numpy()
            if data['image0'].shape[1] == 1:
                bgr0 = (data['image0'].cpu().numpy() * 255)[0].transpose(1,2,0)
                bgr1 = (data['image1'].cpu().numpy() * 255)[0].transpose(1,2,0)
            else:
                bgr0 = (data['image0'][0].cpu().numpy().transpose(1,2,0) * std + mean) * 255
                bgr1 = (data['image1'][0].cpu().numpy().transpose(1,2,0) * std + mean) * 255
                bgr0 = np.uint8(bgr0[...,::-1])
                bgr1 = np.uint8(bgr1[...,::-1])

            if len(src_pts) > 10:
                H,m = cv2.findHomography(src_pts, dst_pts,cv2.RANSAC,3)
                m = (m.reshape(-1) ==1)
                src_pts = src_pts[m]
                dst_pts = dst_pts[m]

            if len(src_pts) > 200:
                sample_index = sample_kpts(src_pts/512,dst_pts/512, keep_size=200)
                src_pts = src_pts[sample_index]
                dst_pts = dst_pts[sample_index]
            match = draw_image(bgr0, bgr1, src_pts, dst_pts,skip=1)
            cv2.imwrite(f'{save_dir}/{i}.jpg',match)
        
        
@torch.no_grad()
def main(cfg):
    model = Matcher(cfg).to(cfg['device'])
    model.eval()
    ckpts = torch.load(weight_path,weights_only=True)
    if 'model' in ckpts:
        ckpts = ckpts['model']
    model.load_state_dict(ckpts,strict=False)

    dataset_test_rocket = RocketDataset(rocket_root_dir,mode='test')
    dataset_test_whu = WhuDataset(whu_root_dir, whu_test_path, mode='test')
    dataset_test_sems_opt_sar = SEMSDataset(sems_root_dir, sems_test_path, mode='test',pair_type='opt-sar')
    dataset_test_sems_nir_sar = SEMSDataset(sems_root_dir, sems_test_path, mode='test',pair_type='nir-sar')
    dataset_test_sems_swir_sar = SEMSDataset(sems_root_dir, sems_test_path, mode='test',pair_type='swir-sar')
    dataset_test_sems_nir_swir = SEMSDataset(sems_root_dir, sems_test_path, mode='test',pair_type='nir-swir')
    dataset_test_sems_opt_nir = SEMSDataset(sems_root_dir, sems_test_path, mode='test',pair_type='opt-nir')
    dataset_test_sems_opt_aerosol = SEMSDataset(sems_root_dir, sems_test_path, mode='test',pair_type='opt-aerosol')
    dataset_test_sems_opt_vapor = SEMSDataset(sems_root_dir, sems_test_path, mode='test',pair_type='opt-vapor')

    test_loader_rocket = DataLoader(dataset_test_rocket,shuffle=False)
    test_loader_whu = DataLoader(dataset_test_whu,shuffle=False)
    test_loader_opt_sar = DataLoader(dataset_test_sems_opt_sar,shuffle=False)
    test_loader_nir_sar = DataLoader(dataset_test_sems_nir_sar,shuffle=False)
    test_loader_swir_sar = DataLoader(dataset_test_sems_swir_sar,shuffle=False)
    test_loader_nir_swir = DataLoader(dataset_test_sems_nir_swir,shuffle=False)
    test_loader_opt_nir = DataLoader(dataset_test_sems_opt_nir,shuffle=False)
    test_loader_opt_aerosol = DataLoader(dataset_test_sems_opt_aerosol,shuffle=False)
    test_loader_opt_vapor = DataLoader(dataset_test_sems_opt_vapor,shuffle=False)
    test_loaders = {
        "rocket" : test_loader_rocket, 
        "whu" : test_loader_whu,
        "sems-opt-sar": test_loader_opt_sar,
        "sems-nir-sar": test_loader_nir_sar,
        "sems-swir-sar": test_loader_swir_sar,
        "sems-nir-swir": test_loader_nir_swir,
        "sems-opt-nir": test_loader_opt_nir,
        "sems-opt-aerosol":test_loader_opt_aerosol,
        "sems-opt-vapor":test_loader_opt_vapor,
    }
    
    for k,v in test_loaders.items():
        eval(model, k,v, cfg['device'])
if __name__ == "__main__":
    main(cfg)
