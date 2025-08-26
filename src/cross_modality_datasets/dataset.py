from torch.utils.data import Dataset
import torch
import os
import cv2
from abc import ABC,abstractmethod
from skimage import io
import numpy as np
from .image_augmentation import crop_and_rotation, resize_pad_image,resize_image
from .util import sar_denoise_wavelet

# class DatasetAbstract(ABC,Dataset):
#     def __init__(self, data_dir:str, path:str, size:int=512, mode:str='train', **kwargs):
#         '''
#         data_dir: path-to-the-data-dir.
#         path: which records the pair path relative to the data_dir.
#         size: size process the image to.
#         mode : ['train', 'test'], use image augmentation for training. 
#         '''
#         super().__init__(**kwargs)
#         assert mode in ['train', 'test'], 'only support mode ["train","test"]'
#         self.size = size
#         self.mode = mode
#         with open(path, 'r') as txt:
#             lines = txt.readlines()
#         self.pairs = []
#         for line in lines:
#             path0, path1 = line.rstrip('\n').split(' ')
#             path0 = os.path.join(data_dir, path0)
#             path1 = os.path.join(data_dir, path1)
#             self.pairs.append((path0, path1))
#         self.num_samples = len(self.pairs)

#     def __len__(self):
#         return self.num_samples
    
#     @abstractmethod
#     def read_pair(self,pair):
#         pass
    
#     @abstractmethod
#     def preprocess(self,image):
#         pass

#     def __getitem__(self,idx):
#         img0,img1 = self.read_pair(self.pairs[idx])

#         if self.mode == 'train':
#             img0, M00 = crop_and_rotation(img0, 0.75)
#             img0, M01, mask0 = resize_pad_image(img0, self.size, return_mask = True)
#             M0 = M01 @ M00

#             img1, M10 = crop_and_rotation(img1, 0.75)
#             img1, M11, mask1 = resize_pad_image(img1, self.size, return_mask=True)
#             M1 = M11 @ M10

#         else:
#             # img0, M0,mask0 = resize_pad_image(img0,self.size,return_mask=True)
#             # # img1, M1 = resize_pad_image(img1)
#             # pad1 = np.ones_like(img1) * 128
#             # pad1[:-32, :-32] = img1[32:,32:]
#             # _M1 = np.array([[1,0,-32],[0,1,-32],[0,0,1]],dtype=np.float32)
#             # img1, M1,mask1 = resize_pad_image(pad1,self.size,return_mask=True)
#             # M1 = M1 @ _M1

#             mask0, mask1 = None, None
#             img0, M0 = resize_image(img0, self.size) 
#             img1, M1 = resize_image(img1, self.size)
#             pad1 = np.ones_like(img1) * 128
#             pad1[:-32, :-32] = img1[32:,32:]
#             _M1 = np.array([[1,0,-32],[0,1,-32],[0,0,1]],dtype=np.float32)
#             M1 = _M1 @ M1
#             img1 = pad1

#         # img0, img1 = self.preprocess(img0,img1)
        
#         data = {
#             "image0" : torch.from_numpy(img0[None]).float() / 255,
#             "image1" : torch.from_numpy(img1[None]).float() / 255,
#             "M0" : torch.from_numpy(M0).float(),
#             "M1" : torch.from_numpy(M1).float(),
#         }
#         if mask0 is not None:
#             data.update({
#                 'mask0' : torch.from_numpy(mask0),
#                 'mask1' : torch.from_numpy(mask1),
#             }) 
#         return data

# class NirSceneDataset(DatasetAbstract):
#     def __init__(self, data_dir, path, size=512, mode='train'):
#         super().__init__(data_dir=data_dir,path=path,size=size,mode=mode)
#         self.clahe = cv2.createCLAHE(clipLimit=2.0,tileGridSize=(8,8))

#     def preprocess(self, image0, image1):
#         image0 = self.clahe.apply(image0)
#         image1 = self.clahe.apply(image1)
#         return image0, image1

#     def read_pair(self, pair):
#         path0, path1 = pair
#         image0 = cv2.imread(path0, 0)
#         image1 = cv2.imread(path1, 0)
#         return image0, image1
    
# class WhuDataset(DatasetAbstract):
#     def __init__(self, data_dir, path, size=512, mode='train'):
#         super().__init__(data_dir=data_dir,path=path,size=size,mode=mode)
#         self.clahe = cv2.createCLAHE(clipLimit=2.0,tileGridSize=(8,8))

#     def preprocess(self, image0, image1):
#         image0 = self.clahe.apply(image0)
#         image1 = self.clahe.apply(sar_denoise_wavelet(image1))
#         # image0 = cv2.equalizeHist(image0)
#         # image1 = cv2.equalizeHist(sar_denoise_wavelet(image1))
#         return image0, image1

#     def read_pair(self, pair):
#         path0, path1 = pair
#         image0 = cv2.imread(path0, 0)
#         image1 = cv2.imread(path1, 0)
#         return image0, image1


# class SEMSDataset(DatasetAbstract):
#     def __init__(self, data_dir, path, size=512, mode='train', pair_type='opt-sar'):
#         super().__init__(data_dir=data_dir,path=path,size=size,mode=mode)
#         assert pair_type in ['opt-sar', 'opt-nir', 'nir-sar', 'swir-sar','nir-swir']
#         self.pair_type = pair_type
#         self.clahe = cv2.createCLAHE(clipLimit=2.0,tileGridSize=(8,8))

#     def preprocess(self, image0, image1):
#         # image0 = self.clahe.apply(image0)
#         # if 'sar' in self.pair_type:
#         #     image1 = sar_denoise_wavelet(image1)
#         # image1 = self.clahe.apply(image1)
#         return image0, image1

#     def read_pair(self, pair):
#         path0, path1 = pair
#         s1 = None
#         if 'sar' in self.pair_type:
#             s1 = io.imread(path0)
#         s2 = io.imread(path1)
#         if self.pair_type == 'opt-sar':
#             bgr = s2[...,1:4]
#             bgr = cv2.normalize(bgr, None, alpha=0,beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8UC3)
#             image0 = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
#             image1 = cv2.normalize(s1[...,0], None, alpha=0,beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8UC3)
#         elif self.pair_type == 'opt-nir':
#             bgr = s2[...,1:4]
#             bgr = cv2.normalize(bgr, None, alpha=0,beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8UC3)
#             image0 = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
#             image1 = s2[...,7]
#             image1 = cv2.normalize(image1, None, alpha=0,beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8UC1)
#         elif self.pair_type == 'nir-sar':
#             image0 = s2[...,7]
#             image0 = cv2.normalize(image0, None, alpha=0,beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8UC1)
#             image1 = cv2.normalize(s1[...,0], None, alpha=0,beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8UC3)

#         elif self.pair_type == 'swir-sar':
#             image0 = s2[...,11]
#             image0 = cv2.normalize(image0, None, alpha=0,beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8UC1)
#             image1 = cv2.normalize(s1[...,0], None, alpha=0,beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8UC3)
        
#         elif self.pair_type == 'nir-swir':
#             image0 = s2[...,7]
#             image0 = cv2.normalize(image0, None, alpha=0,beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8UC1)
#             image1 = s2[...,11]
#             image1 = cv2.normalize(image1, None, alpha=0,beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8UC1)
        
#         return image0, image1











class DatasetAbstract(ABC,Dataset):
    def __init__(self, data_dir:str, path:str, size:int=512, mode:str='train', **kwargs):
        '''
        data_dir: path-to-the-data-dir.
        path: which records the pair path relative to the data_dir.
        size: size process the image to.
        mode : ['train', 'test'], use image augmentation for training. 
        '''
        super().__init__(**kwargs)
        assert mode in ['train', 'test'], 'only support mode ["train","test"]'
        self.size = size
        self.mode = mode
        with open(path, 'r') as txt:
            lines = txt.readlines()
        self.pairs = []
        for line in lines:
            path0, path1 = line.rstrip('\n').split(' ')
            path0 = os.path.join(data_dir, path0)
            path1 = os.path.join(data_dir, path1)
            self.pairs.append((path0, path1))
        self.num_samples = len(self.pairs)

    def __len__(self):
        return self.num_samples
    
    @abstractmethod
    def read_pair(self,pair):
        pass
    
    @abstractmethod
    def preprocess(self,image):
        pass

    def __getitem__(self,idx):
        img0,img1 = self.read_pair(self.pairs[idx])

        if self.mode == 'train':
            img0, M00 = crop_and_rotation(img0, 0.75)
            img0, M01, mask0 = resize_pad_image(img0, self.size, return_mask = True)
            M0 = M01 @ M00

            img1, M10 = crop_and_rotation(img1, 0.75)
            img1, M11, mask1 = resize_pad_image(img1, self.size, return_mask=True)
            M1 = M11 @ M10

        else:
            # img0, M0,mask0 = resize_pad_image(img0,self.size,return_mask=True)
            # # img1, M1 = resize_pad_image(img1)
            # pad1 = np.ones_like(img1) * 128
            # pad1[:-32, :-32] = img1[32:,32:]
            # _M1 = np.array([[1,0,-32],[0,1,-32],[0,0,1]],dtype=np.float32)
            # img1, M1,mask1 = resize_pad_image(pad1,self.size,return_mask=True)
            # M1 = M1 @ _M1

            mask0, mask1 = None, None
            img0, M0 = resize_image(img0, self.size) 
            img1, M1 = resize_image(img1, self.size)
            pad1 = np.ones_like(img1) * 128
            pad1[:-32, :-32] = img1[32:,32:]
            _M1 = np.array([[1,0,-32],[0,1,-32],[0,0,1]],dtype=np.float32)
            M1 = _M1 @ M1
            img1 = pad1

        mean=[0.485, 0.456, 0.406]
        std=[0.229, 0.224, 0.225]
        img0 = (img0 / 255. - mean) / std
        img1 = (img1 / 255. - mean) / std
        img0 = img0.transpose(2,0,1)
        img1 = img1.transpose(2,0,1)
        
        data = {
            "image0" : torch.from_numpy(img0).float(),
            "image1" : torch.from_numpy(img1).float(),
            "M0" : torch.from_numpy(M0).float(),
            "M1" : torch.from_numpy(M1).float(),
        }
        if mask0 is not None:
            data.update({
                'mask0' : torch.from_numpy(mask0),
                'mask1' : torch.from_numpy(mask1),
            }) 
        return data

class NirSceneDataset(DatasetAbstract):
    def __init__(self, data_dir, path, size=512, mode='train'):
        super().__init__(data_dir=data_dir,path=path,size=size,mode=mode)
        self.clahe = cv2.createCLAHE(clipLimit=2.0,tileGridSize=(8,8))

    def preprocess(self, image0, image1):
        image0 = self.clahe.apply(image0)
        image1 = self.clahe.apply(image1)
        return image0, image1

    def read_pair(self, pair):
        path0, path1 = pair
        image0 = cv2.imread(path0, 1)
        image1 = cv2.imread(path1, 1)
        return image0, image1
    
class WhuDataset(DatasetAbstract):
    def __init__(self, data_dir, path, size=512, mode='train'):
        super().__init__(data_dir=data_dir,path=path,size=size,mode=mode)
        self.clahe = cv2.createCLAHE(clipLimit=2.0,tileGridSize=(8,8))

    def preprocess(self, image0, image1):
        image0 = self.clahe.apply(image0)
        image1 = self.clahe.apply(sar_denoise_wavelet(image1))
        # image0 = cv2.equalizeHist(image0)
        # image1 = cv2.equalizeHist(sar_denoise_wavelet(image1))
        return image0, image1

    def read_pair(self, pair):
        path0, path1 = pair
        image0 = cv2.imread(path0, 1)
        image1 = cv2.imread(path1, 1)
        return image0, image1


class SEMSDataset(DatasetAbstract):
    def __init__(self, data_dir, path, size=512, mode='train', pair_type='opt-sar'):
        super().__init__(data_dir=data_dir,path=path,size=size,mode=mode)
        supported_pair_types = [
            'opt-aerosol',
            'opt-vapor',
            'opt-sar', 
            'opt-nir', 
            'nir-sar', 
            'swir-sar',
            'nir-swir',

            'opt-swir',
            'nir-aerosol',
            'swir-aerosol',
        ]
        assert pair_type in supported_pair_types, "not supported pair type"
        self.pair_type = pair_type
        self.clahe = cv2.createCLAHE(clipLimit=2.0,tileGridSize=(8,8))

    def preprocess(self, image0, image1):
        # image0 = self.clahe.apply(image0)
        # if 'sar' in self.pair_type:
        #     image1 = sar_denoise_wavelet(image1)
        # image1 = self.clahe.apply(image1)
        return image0, image1

    def read_pair(self, pair):
        path0, path1 = pair
        s1 = None
        if 'sar' in self.pair_type:
            s1 = io.imread(path0)
        s2 = io.imread(path1)
        if self.pair_type == 'opt-sar':
            bgr = cv2.normalize(s2[...,1:4], None, alpha=0,beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8UC3)
            image0 = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            image1 = cv2.normalize(s1[...,0], None, alpha=0,beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8UC3)
            image1 = cv2.cvtColor(image1, cv2.COLOR_GRAY2RGB)
            
        elif self.pair_type == 'opt-nir':
            bgr = cv2.normalize(s2[...,1:4], None, alpha=0,beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8UC3)
            image0 = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            image1 = s2[...,7]
            image1 = cv2.normalize(image1, None, alpha=0,beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8UC1)
            image1 = cv2.cvtColor(image1, cv2.COLOR_GRAY2RGB)
        elif self.pair_type == 'nir-sar':
            image0 = cv2.normalize(s2[...,7], None, alpha=0,beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8UC1)
            image1 = cv2.normalize(s1[...,0], None, alpha=0,beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8UC3)
            image0 = cv2.cvtColor(image0, cv2.COLOR_GRAY2RGB)
            image1 = cv2.cvtColor(image1, cv2.COLOR_GRAY2RGB)

        elif self.pair_type == 'swir-sar':
            image0 = cv2.normalize(s2[...,11], None, alpha=0,beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8UC1)
            image1 = cv2.normalize(s1[...,0], None, alpha=0,beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8UC3)
            image0 = cv2.cvtColor(image0, cv2.COLOR_GRAY2RGB)
            image1 = cv2.cvtColor(image1, cv2.COLOR_GRAY2RGB)
        
        elif self.pair_type == 'nir-swir':
            image0 = cv2.normalize(s2[...,7], None, alpha=0,beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8UC1)
            image1 = cv2.normalize(s2[...,11], None, alpha=0,beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8UC1)
            image0 = cv2.cvtColor(image0, cv2.COLOR_GRAY2RGB)
            image1 = cv2.cvtColor(image1, cv2.COLOR_GRAY2RGB)

        
        elif self.pair_type == 'opt-aerosol':
            bgr = s2[...,1:4]
            bgr = cv2.normalize(bgr, None, alpha=0,beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8UC3)
            image0 = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            image1 = cv2.normalize(s2[...,0], None, alpha=0,beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8UC3)
            image1 = cv2.cvtColor(image1, cv2.COLOR_GRAY2RGB)
        
        elif self.pair_type == 'opt-vapor':
            bgr = cv2.normalize(s2[...,1:4], None, alpha=0,beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8UC3)
            image0 = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            image1 = cv2.normalize(s2[...,9], None, alpha=0,beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8UC3)
            image1 = cv2.cvtColor(image1, cv2.COLOR_GRAY2RGB)

        elif self.pair_type == 'opt-swir':
            bgr = cv2.normalize(s2[...,1:4], None, alpha=0,beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8UC3)
            image0 = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            image1 = cv2.normalize(s2[...,11], None, alpha=0,beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8UC3)
            image1 = cv2.cvtColor(image1, cv2.COLOR_GRAY2RGB)

        elif self.pair_type == 'nir-aerosol':
            image0 = cv2.normalize(s2[...,7], None, alpha=0,beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8UC1)
            image1 = cv2.normalize(s2[...,0], None, alpha=0,beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8UC3)
            image0 = cv2.cvtColor(image0, cv2.COLOR_GRAY2RGB)
            image1 = cv2.cvtColor(image1, cv2.COLOR_GRAY2RGB)
        
        elif self.pair_type == 'swir-aerosol':
            image0 = cv2.normalize(s2[...,11], None, alpha=0,beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8UC1)
            image1 = cv2.normalize(s2[...,0], None, alpha=0,beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8UC3)
            image0 = cv2.cvtColor(image0, cv2.COLOR_GRAY2RGB)
            image1 = cv2.cvtColor(image1, cv2.COLOR_GRAY2RGB)
        
        return image0, image1




    


        