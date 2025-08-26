import os
import time
import numpy as np
import random
import torch
from torch.utils.data import DataLoader,ConcatDataset
import json
import cv2
from tqdm import tqdm
from src.mathcer import Matcher
from src.losses import MatchingLoss
from src.cross_modality_datasets.sampler import RandomConcatSampler
from src.validate_utils import totensor, error_auc, corner_error, ncm_metric
from src.cross_modality_datasets.RocketDataset import RocketDataset
from src.cross_modality_datasets.util import build_label
from src.cross_modality_datasets.dataset import WhuDataset,SEMSDataset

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


@torch.no_grad()
def eval(model, test_loaders, device, thresh=0.2):
    model.eval()
    
    metrics = {}
    for data_name, data_val in test_loaders.items():
        errors = []
        ncms, rcms,rmses,srs = [],[],[],[]
        tbar = tqdm(data_val)
        for i,data in enumerate(tbar):
            totensor(data, device)
            with torch.no_grad():
                src_pts, dst_pts = model.forward_test(data,thresh=thresh,topk=0,mode='lr')
                
            src_pts = src_pts.cpu().numpy()
            dst_pts = dst_pts.cpu().numpy()

            H_gt = (data['M1'] @ torch.linalg.inv(data['M0']))[0].cpu().numpy()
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
                ncm, rcm, rmse,sr = 0,0,3,0
            ncms.append(ncm)
            rcms.append(rcm)
            rmses.append(rmse)
            srs.append(sr)
               
        thresholds = [1,3,5,10,20]
        aucs = error_auc(errors, thresholds)
        metrics[data_name] = {
            'auc': aucs,
            'ncm': np.mean(ncms),
            'rcm': np.mean(rcms),
            'rmse': np.mean(rmses),
            'sr': np.mean(srs)
        }
    return metrics


def save_weights(model,weight_dir,model_name,epoch,loss,optimizer,lr_scheduler):
    checkpoints = {
        'epoch':epoch,
        "model":model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "lr_scheduler":lr_scheduler.state_dict()
    }
    weight_path = '{}/{}_{}_{:.4f}.pth'.format(weight_dir,model_name,epoch,loss)
    torch.save(checkpoints, weight_path)
    return weight_path     

            
def train(cfg):
    if not os.path.exists(cfg["weights_dir"]):
        os.makedirs(cfg["weights_dir"])

    with open("{}/cfg.json".format(cfg['weights_dir']),'w') as f:
        json.dump(cfg,f,indent=4)

    model = Matcher(cfg).to(cfg['device'])
    model.train()

    # loading dataset
    dataset_train_rocket = RocketDataset(rocket_root_dir,mode='train')
    dataset_train_whu = WhuDataset(whu_root_dir, whu_train_path, mode='train')
    dataset_train_sems_opt_sar = SEMSDataset(sems_root_dir, sems_train_path, mode='train',pair_type='opt-sar')
    dataset_train_sems_nir_sar = SEMSDataset(sems_root_dir, sems_train_path, mode='train',pair_type='nir-sar')
    dataset_train_sems_swir_sar = SEMSDataset(sems_root_dir, sems_train_path, mode='train',pair_type='swir-sar')
    dataset_train_sems_nir_swir = SEMSDataset(sems_root_dir, sems_train_path, mode='train',pair_type='nir-swir')
    dataset_train = ConcatDataset([
        dataset_train_rocket,
        dataset_train_whu,
        dataset_train_sems_opt_sar,
        dataset_train_sems_nir_sar,
        dataset_train_sems_swir_sar,
        dataset_train_sems_nir_swir
    ])
    train_sampler = RandomConcatSampler(dataset_train, n_samples_per_subset=1000, seed=cfg['seed'])
    train_loaders = DataLoader(
        dataset_train,
        batch_size=cfg['batch_size'],
        num_workers=4,
        pin_memory=True,
        sampler=train_sampler
    )

    dataset_test_rocket = RocketDataset(rocket_root_dir,mode='test')
    # dataset_train_nir = NirSceneDataset(nir_root_dir,nir_train_path,mode='train')
    dataset_test_whu = WhuDataset(whu_root_dir, whu_test_path, mode='test')
    # dataset_test_sems_opt_sar = SEMSDataset(sems_root_dir, sems_test_path, mode='test',pair_type='opt-sar')
    # dataset_test_sems_nir_sar = SEMSDataset(sems_root_dir, sems_test_path, mode='test',pair_type='nir-sar')
    # dataset_test_sems_swir_sar = SEMSDataset(sems_root_dir, sems_test_path, mode='test',pair_type='swir-sar')
    # dataset_test_sems_nir_swir = SEMSDataset(sems_root_dir, sems_test_path, mode='test',pair_type='nir-swir')

    test_loader_rocket = DataLoader(dataset_test_rocket,shuffle=False)
    test_loader_whu = DataLoader(dataset_test_whu,shuffle=False)
    # test_loader_opt_sar = DataLoader(dataset_test_sems_opt_sar,shuffle=False)
    # test_loader_nir_sar = DataLoader(dataset_test_sems_nir_sar,shuffle=False)
    # test_loader_swir_sar = DataLoader(dataset_test_sems_swir_sar,shuffle=False)
    # test_loader_nir_swir = DataLoader(dataset_test_sems_nir_swir,shuffle=False)
    test_loaders = {
        "rocket" : test_loader_rocket, 
        "whu" : test_loader_whu,
        # "sems-opt-sar": test_loader_opt_sar,
        # "sems-nir-sar": test_loader_nir_sar,
        # "sems-swir-sar": test_loader_swir_sar,
        # "sems-nir-swir": test_loader_nir_swir,
    }
    
    steps_per_epoch = len(train_loaders)
    print('steps per epoch:',steps_per_epoch)
     
    warming_up_steps = steps_per_epoch * cfg['warming_up_epochs']
    total_steps = len(train_loaders)* cfg['epochs']
    print('total steps: %d'%total_steps)

    # train_parameters = list(model.parameters())
    train_parameters = [p for p in model.parameters() if p.requires_grad]
    warm_up_optimizer = torch.optim.AdamW(train_parameters, lr=cfg["init_lr"], weight_decay=cfg["weight_decay"])
    warm_up_lr_scheduler = torch.optim.lr_scheduler.LinearLR(warm_up_optimizer,0.1,1,warming_up_steps)

    optimizer = torch.optim.AdamW(train_parameters,lr=cfg['init_lr'], weight_decay=cfg['weight_decay'])
    lr_scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=cfg['milestones'], gamma=0.5)
    
    # recovery train state
    trained_epochs = 0
    if os.path.exists(cfg["restore_weight"]):
        ckpts = torch.load(cfg["restore_weight"],weights_only=True)
        model.load_state_dict(ckpts['model'])
        print('restore model!')
        trained_epochs = ckpts['epoch']
        if trained_epochs <= cfg["warming_up_epochs"]:
            state =  warm_up_lr_scheduler.state_dict()
            for k in ckpts['optimizer']:
                print(k)
                if k not in state:
                    print(k)
            warm_up_optimizer.load_state_dict(ckpts["optimizer"])
            
            warm_up_lr_scheduler.load_state_dict(ckpts["lr_scheduler"])
            print("restore warming_up_optimizer and warmming_up_lr_scheduler!")
        else:
            optimizer.load_state_dict(ckpts["optimizer"])
            lr_scheduler.load_state_dict(ckpts["lr_scheduler"])
            print("restore optimizer and lr_scheduler")
    
    metrics = eval(model,test_loaders,cfg['device'])
    model.train()
    with open(cfg['test_log'],'a') as txt:
        txt.write(f"epoch: {trained_epochs}, metrics: {json.dumps(metrics)}\n")

    window_size = cfg['model']['window_sizes']
    radius1 = window_size[0]/2
    radius2 = window_size[1]/2
    moving_mean_loss = 0
    momentum = 0.999
    criterion = MatchingLoss(use_nll=cfg['use_nll'],use_epipolar=cfg['use_epipolar'])
    fine_increase_ratio = 1 / steps_per_epoch
    iter_step = steps_per_epoch * trained_epochs
    best_mean_auc = 0
    for epoch in range(trained_epochs + 1, cfg['epochs']+1):
        for i,data in enumerate(train_loaders):
            start = time.time()
            totensor(data,cfg['device'])
            build_label(data,8,radius1,radius2)
            model.forward(data)
            loss = criterion(data)
            fine_ratio = min(fine_increase_ratio * iter_step, 1)
            loss_coarse = [v for k,v in loss.items() if k.startswith('coarse')]
            loss_fine = [v for k,v in loss.items() if k.startswith('fine')]
            loss_total = sum(loss_coarse) + fine_ratio * sum(loss_fine)
            if epoch <= cfg["warming_up_epochs"]:
                using_optimizer = warm_up_optimizer
                using_scheduler = warm_up_lr_scheduler
            else:
                using_optimizer = optimizer
                using_scheduler = lr_scheduler


            using_optimizer.zero_grad()
            loss_total.backward()
            torch.nn.utils.clip_grad_norm_(train_parameters,max_norm=1,norm_type=2)
            using_optimizer.step()
            
            if epoch <= cfg["warming_up_epochs"]:
                using_scheduler.step()

            loss_val = loss_total.item()
            moving_mean_loss = moving_mean_loss * momentum + loss_val * (1-momentum)
            
            if iter_step % 20 == 0:
                message = ['step:{}, loss:{:.3f}'.format(iter_step,moving_mean_loss)]
                for k,v in loss.items():
                    message.append("{}:{:.3f}".format(k,v.item()))
                message.append('lr:{:.7f}, time:{:.3f}'.format(using_scheduler._last_lr[0], time.time() - start))
                message = ", ".join(message)
                print(message, flush=True)
            iter_step += 1
            
        if epoch > cfg['warming_up_epochs']:
            lr_scheduler.step()
        
        metrics = eval(model,test_loaders,cfg['device'])
        model.train()
        with open(cfg['test_log'],'a') as txt:
            txt.write(f"epoch: {epoch}, metrics: {json.dumps(metrics)}\n")

        aucs = []
        for k,v in metrics.items():
            aucs.append(v['auc'])
        auc = np.mean(aucs)
        if auc > best_mean_auc:
            best_mean_auc = auc
            torch.save(model.state_dict(), os.path.join(cfg['weights_dir'], 'best.ckpt'))
            stop_count = 0
        else:
            stop_count += 1


        if epoch % 10 == 0:
            save_weights(model,cfg["weights_dir"],'model',epoch, moving_mean_loss, using_optimizer, using_scheduler)

        torch.cuda.empty_cache()
        
        
    path = save_weights(model,cfg["weights_dir"],'model',iter_step,moving_mean_loss,using_optimizer,using_scheduler)
    print("save_weights to %s"%path)
    print("training process finished!")
    
def random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed) 
        
if __name__ == "__main__":
    restore_weight = ''
    if os.path.exists(restore_weight):
        weight_dir = os.path.dirname(restore_weight)
        cfg_file = os.path.join(weight_dir,'cfg.json')
        with open(cfg_file,'r') as f:
            cfg = json.load(f)
    else:
        cfg_path = 'configs/register_attn_cross_modality.json'
        with open(cfg_path,'r') as f:
            cfg = json.load(f)
        random_seed(cfg['seed'])
    cfg['device'] = 'cuda:1'
    cfg['batch_size'] = 8
    cfg['weights_dir'] = "weights2"
    cfg['restore_weight'] = restore_weight
    cfg['test_log'] = f'{cfg["weights_dir"]}/eval.log'
    train(cfg)