from torch.utils.data import Dataset
import torch
import numpy as np
import os
import cv2
import pywt
from kornia.utils.grid import create_meshgrid
from .image_augmentation import crop_and_rotation, resize_pad_image
from .util import sar_denoise_wavelet

class RocketDataset(Dataset):
    def __init__(self,data_dir,size=512,mode='train'):
        super().__init__()
        assert mode in ['train', 'test'], 'only support mode ["train","test"]'
        self.size = size
        self.mode = mode
        self.clahe = cv2.createCLAHE(clipLimit=2.0,tileGridSize=(8,8))
        test_dir = os.path.join(data_dir, 'shift_optcrop')
        test_names = os.listdir(test_dir)
        data_dir = os.path.join(data_dir,'train')
        cache_path = os.path.join(data_dir,'cache_train_test_rgb.npz')
        # cache_path = os.path.join(data_dir,'cache_train_test_onlyopt.npz')
        if not os.path.exists(cache_path):
            train_opts,train_sars,train_offsets = [],[],[]
            test_opts,test_sars,test_offsets = [],[],[]
            opt_dir = os.path.join(data_dir,'optical')
            sar_dir = os.path.join(data_dir,'sar')
            label_dir = os.path.join(data_dir, 'label')
            label_file_names = os.listdir(label_dir)
            for i,lfn in enumerate(label_file_names):
                label_path = os.path.join(label_dir, lfn)
                lfn_to_test = lfn.replace('_sar_','_').rstrip('.txt')
                with open(label_path,'r') as f:
                    line = f.readline().rstrip('\n')
                    opt_name, sar_name, dx, dy = line.split(' ')
                    opt_path = os.path.join(opt_dir, opt_name)
                    sar_path = os.path.join(sar_dir, sar_name)
                    opt = cv2.imread(opt_path,1)[...,::-1]
                    sar = cv2.imread(sar_path,1)[...,::-1]
                    # sar = opt[int(dy):int(dy)+512,int(dx):int(dx)+512]
                    if lfn_to_test in test_names:
                        test_offsets.append([int(dx), int(dy)])
                        test_opts.append(opt)
                        test_sars.append(sar)
                    else:
                        train_offsets.append([int(dx), int(dy)])
                        train_opts.append(opt)
                        train_sars.append(sar)
            train_opts = np.stack(train_opts, axis=0)
            train_sars = np.stack(train_sars, axis=0)
            train_offsets = np.asarray(train_offsets,np.int32)
            test_opts = np.stack(test_opts, axis=0)
            test_sars = np.stack(test_sars, axis=0)
            test_offsets = np.asarray(test_offsets,np.int32)
            np.savez_compressed(cache_path, 
                                train_opts=train_opts, train_sars=train_sars, train_offsets=train_offsets,
                                test_opts=test_opts, test_sars=test_sars, test_offsets=test_offsets)
            if mode == 'train':
                self.opts = train_opts
                self.sars = train_sars
                self.offsets = train_offsets
            else:
                self.opts = test_opts
                self.sars = test_sars
                self.offsets = test_offsets
        else:
            data = np.load(cache_path)
            if mode == 'train':
                self.opts = data['train_opts']
                self.sars = data['train_sars']
                self.offsets = data['train_offsets']
            else:
                self.opts = data['test_opts']
                self.sars = data['test_sars']
                self.offsets = data['test_offsets']
        
        self.num_samples = len(self.offsets)
        self.sars = self.sars

    def __len__(self):
        return self.num_samples

    def __getitem__(self,idx):
        opt = self.opts[idx]
        sar = self.sars[idx]
        dxy = self.offsets[idx]

        M_off = np.array([[1,0,-dxy[0]],
                          [0,1,-dxy[1]],
                          [0,0,1]],np.float32)

        if self.mode == 'train':
            opt, Mo = crop_and_rotation(opt,0.5,45)
            opt, Mo2, mask0 = resize_pad_image(opt, self.size, return_mask=True)
            Mo = Mo2 @ Mo
            if np.random.rand(1) > 0.8:
                sar, Ms = crop_and_rotation(sar,minimum_crop_rate=0.75,max_degree=45)
                sar, Ms2, mask1 = resize_pad_image(sar, self.size, return_mask=True)
                Ms = Ms2 @ Ms @ M_off
            else:
                Ms = M_off
                mask1 = np.ones((self.size,self.size),dtype=np.bool_)

        else:
            opt = opt[144:144+512, 144:144+512] # crop the center
            Mo = np.array([[1,0,-144],
                          [0,1,-144],
                          [0,0,1]],np.float32)
            Mo = Mo
            Ms = M_off
            mask0,mask1 = None,None

        # # process
        # sar = self.clahe.apply(sar_denoise_wavelet(sar))
        # opt = self.clahe.apply(opt)

        mean=[0.485, 0.456, 0.406]
        std=[0.229, 0.224, 0.225]
        opt = (opt / 255. - mean) / std
        sar = (sar / 255. - mean) / std
        opt = opt.transpose(2,0,1)
        sar = sar.transpose(2,0,1)


        data = {
            "image0" : torch.from_numpy(opt).float(),
            "image1" : torch.from_numpy(sar).float(),
            "M0" : torch.from_numpy(Mo).float(),
            "M1" : torch.from_numpy(Ms).float(),
        }
        if mask0 is not None:
            data.update({
                'mask0' : torch.from_numpy(mask0),
                'mask1' : torch.from_numpy(mask1),
            }) 
        return data



    


        