'''
'''
import os
import time
import numpy as np
import cv2
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import json

from src.mathcer import Matcher
from src.validate_utils import totensor, error_auc, corner_error, ncm_metric, cal_reproj_dists_H
from src.cross_modality_datasets.RocketDataset import RocketDataset
from src.cross_modality_datasets.dataset import WhuDataset,SEMSDataset

rocket_root_dir = '/data2/ML/WinMRSI/datasets/stage1'

whu_root_dir = '/data2/data/remote_sceneing_dataset/whu-opt-sar'
whu_train_path = 'assets/whu_train.txt'
whu_test_path = 'assets/whu_test.txt'

sems_root_dir = '/data2/SEMS'
sems_train_path = 'assets/sems_train.txt'
sems_test_path = 'assets/sems_test.txt'

weight_path = 'weights/best.ckpt'
weight_paths = [weight_path]
weight_dir = os.path.dirname(weight_path)
cfg_file = os.path.join(weight_dir,'cfg.json')
with open(cfg_file,'r') as f:
    cfg = json.load(f)

cfg['thresh'] = 0.2
cfg['high_thresh'] = 0.5
cfg['topk'] = 0
cfg['mode'] = 'lr'
cfg['log_file'] = 'eval.log'
cfg['device'] = 'cuda:1'

@torch.no_grad()
def eval(model, test_loader, device, thresh=0.2):
    model.eval()
    infer_time = 0
    estimate_matrix_time = 0
    tbar = tqdm(test_loader)
    ncms, rcms,rmses,srs = [],[],[],[]
    errors = []

    mma_thres_range = np.arange(1, 11)
    mma_err = {thr: 0 for thr in mma_thres_range}
    for i,data in enumerate(tbar):
        totensor(data, device)
        t1 = time.time()
        with torch.no_grad():
            src_pts, dst_pts = model.forward_test(data,thresh=thresh,topk=cfg['topk'],mode='lr')
            
        src_pts = src_pts.cpu().numpy()
        dst_pts = dst_pts.cpu().numpy()
        t2 = time.time()
        infer_time += (t2 - t1)
        H_gt = (data['M1'] @ torch.linalg.inv(data['M0']))[0].cpu().numpy()

        if len(src_pts) == 0:
            dist = np.array([float("inf")])
        else:
            dist = cal_reproj_dists_H(src_pts, dst_pts, H_gt)
        for thr in mma_thres_range:
            mma_err[thr] += np.mean(dist <= thr)

        try:
            H_pred, _ = cv2.findHomography(src_pts,dst_pts,cv2.RANSAC,5.0)
            error = corner_error(512,512,H_pred,H_gt)
            errors.append(error)
        except:
            error = 10000
            errors.append(error)
        
        try:
            ncm, rcm, rmse, sr = ncm_metric(src_pts, dst_pts, H_gt, error=None)
        except:
            ncm, rcm, rmse,sr = 0.,0.,3.,0.
        ncms.append(ncm)
        rcms.append(rcm)
        rmses.append(rmse)
        srs.append(sr)
        t3 = time.time()
        estimate_matrix_time += (t3 - t2)
    thresholds = [1,3,5,10,20]
    aucs = error_auc(errors, thresholds)
    mma = [mma_err[thr] / (len(test_loader)) for thr in mma_thres_range]
    return aucs, np.mean(ncms), np.mean(rcms), np.mean(rmses), np.mean(srs), mma_thres_range, mma
        
        
@torch.no_grad()
def main(cfg):
    model = Matcher(cfg).to(cfg['device'])
    model.eval()

    dataset_test_rocket = RocketDataset(rocket_root_dir,mode='test')
    # dataset_train_nir = NirSceneDataset(nir_root_dir,nir_train_path,mode='train')
    dataset_test_whu = WhuDataset(whu_root_dir, whu_test_path, mode='test')
    # dataset_test_sems_opt_sar = SEMSDataset(sems_root_dir, sems_test_path, mode='test',pair_type='opt-sar')
    # dataset_test_sems_nir_sar = SEMSDataset(sems_root_dir, sems_test_path, mode='test',pair_type='nir-sar')
    # dataset_test_sems_swir_sar = SEMSDataset(sems_root_dir, sems_test_path, mode='test',pair_type='swir-sar')
    dataset_test_sems_nir_swir = SEMSDataset(sems_root_dir, sems_test_path, mode='test',pair_type='nir-swir')
    dataset_test_sems_opt_nir = SEMSDataset(sems_root_dir, sems_test_path, mode='test',pair_type='opt-nir')
    dataset_test_sems_opt_aerosol = SEMSDataset(sems_root_dir, sems_test_path, mode='test',pair_type='opt-aerosol')
    dataset_test_sems_opt_vapor = SEMSDataset(sems_root_dir, sems_test_path, mode='test',pair_type='opt-vapor')
    dataset_test_sems_opt_swir = SEMSDataset(sems_root_dir, sems_test_path, mode='test',pair_type='opt-swir')
    dataset_test_sems_nir_aerosol = SEMSDataset(sems_root_dir, sems_test_path, mode='test',pair_type='nir-aerosol')
    dataset_test_sems_swir_aerosol = SEMSDataset(sems_root_dir, sems_test_path, mode='test',pair_type='swir-aerosol')

    test_loader_rocket = DataLoader(dataset_test_rocket,shuffle=False)
    test_loader_whu = DataLoader(dataset_test_whu,shuffle=False)
    # test_loader_opt_sar = DataLoader(dataset_test_sems_opt_sar,shuffle=False)
    # test_loader_nir_sar = DataLoader(dataset_test_sems_nir_sar,shuffle=False)
    # test_loader_swir_sar = DataLoader(dataset_test_sems_swir_sar,shuffle=False)
    test_loader_nir_swir = DataLoader(dataset_test_sems_nir_swir,shuffle=False)
    test_loader_opt_nir = DataLoader(dataset_test_sems_opt_nir,shuffle=False)
    test_loader_opt_aerosol = DataLoader(dataset_test_sems_opt_aerosol,shuffle=False)
    test_loader_opt_vapor = DataLoader(dataset_test_sems_opt_vapor,shuffle=False)
    test_loader_opt_swir = DataLoader(dataset_test_sems_opt_swir,shuffle=False)
    test_loader_nir_aerosol = DataLoader(dataset_test_sems_nir_aerosol,shuffle=False)
    test_loader_swir_aerosol = DataLoader(dataset_test_sems_swir_aerosol,shuffle=False)
    test_loaders = {
        "rocket" : test_loader_rocket, 
        "whu" : test_loader_whu,
        # "sems-opt-sar": test_loader_opt_sar,
        # "sems-nir-sar": test_loader_nir_sar,
        # "sems-swir-sar": test_loader_swir_sar,
        "sems-nir-swir": test_loader_nir_swir,
        "sems-opt-nir": test_loader_opt_nir,
        "sems-opt-aerosol":test_loader_opt_aerosol,
        "sems-opt-vapor":test_loader_opt_vapor,
        "sems-opt-swir": test_loader_opt_swir,
        "sems-nir-aerosol":test_loader_nir_aerosol,
        "sems-swir-aerosol":test_loader_swir_aerosol,
    }


    print(len(test_loaders))
    with open(cfg['log_file'],'a') as txt:
            txt.write('\n{}, thresh={}, high_thresh={}, k={}, add_matches={}, mode={}, steps={}, size={}\n'.format(
                len(test_loaders), cfg['thresh'],cfg['high_thresh'],cfg['topk'],cfg['add_matches'],cfg['mode'],cfg['steps'],cfg['test_img_resize']))
    
    
    for weight_path  in weight_paths:
        print(weight_path)
        with open(cfg['log_file'],'a') as txt:
            txt.write(weight_path+'\n')
        ckpts = torch.load(weight_path,weights_only=True)
        if 'model' in ckpts:
            ckpts = ckpts['model']
        model.load_state_dict(ckpts,strict=False)
        for data_name, data_value in test_loaders.items():
            auc, ncms, rcms, rmses, srs, mma_thresh, mma = eval(model,data_value,cfg['device'])
            cs = f"auc: {str(np.around(auc, decimals=4))}\
                        ncms:{ncms}, rcms:{rcms}, rmses:{rmses}, sr:{srs}\n"
            with open(cfg['log_file'],'a') as txt:
                txt.write(cs)
            
            print(data_name)
            print("aucs:", auc)
            print("ncms:{}, rcms:{}, rmses:{}, srs:{}".format(np.mean(ncms), np.mean(rcms),np.mean(rmses),np.mean(srs)))
            print("mma:",mma)
            print("mma_thres:", mma_thresh)
            
        
if __name__ == "__main__":
    main(cfg)
