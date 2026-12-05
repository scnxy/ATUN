import numpy as np
import torch
from torch.utils.data import Dataset
import nibabel as nib
import random
import lmdb
import pandas as pd
from monai import transforms
from scipy import ndimage


def downsample_4x_3d(img, factor=4, annotation=False):
    """Simulate clinical thick-slice MRI via 4-slice averaging along the axial (I-S) axis.

    In standardized MNI152 (91, 109, 91) orientation (X=L-R, Y=P-A, Z=I-S),
    averaging consecutive groups of `factor=4` slices along axis 2 (the Z /
    inferior-superior axis) approximates 4.0-5.0 mm clinical slice thickness
    before resizing back to the standardized 2 mm grid.
    """
    depth, height, width = img.shape

    # 计算新的深度、高度和宽度，使其可以整除 factor
    new_depth = depth // factor * factor
    new_height = height // factor * factor
    new_width = width // factor * factor

    # 裁剪图像以确保每个维度都能被 factor 整除
    img = img[:new_depth, :new_height, :new_width]
    if annotation == True:
        print(f'---------测试代码: 裁剪图像后{img.shape}')

    # 对每 4 层、4 行、4 列进行池化
    # 对深度进行压缩
    # img = img.reshape(new_depth // factor, factor, new_height, new_width)  # 重新排列为 (depth//factor, factor, height, width)
    # img = img.mean(axis=1)  # 对深度轴进行池化，计算每 4 层的平均
    # if annotation == True:
    #     print(f'---------测试代码: 深度轴进行压缩后{img.shape}')

    # 对高度进行压缩
    # img = img.reshape(new_depth // factor, new_height // factor, factor, new_width)  # 重新排列为 (depth, height//factor, factor, width)
    # img = img.mean(axis=2)  # 对高度轴进行池化，计算每 4 行的平均
    # if annotation == True:
    #     print(f'---------测试代码: 高度轴进行压缩后{img.shape}')

#     # 对宽度进行压缩
#     img = img.reshape(new_depth // factor, new_height // factor, new_width // factor, factor)  # 重新排列为 (depth, height, width//factor, factor)
#     img = img.mean(axis=3)  # 对宽度轴进行池化，计算每 4 列的平均
#     if annotation == True:
#         print(f'---------测试代码: 宽度轴进行压缩后{img.shape}')


    # 对宽度进行压缩
    img = img.reshape(new_depth, new_height, new_width // factor, factor)  # 重新排列为 (depth, height, width//factor, factor)
    img = img.mean(axis=3)  # 对宽度轴进行池化，计算每 4 列的平均
    if annotation == True:
        print(f'---------测试代码: 宽度轴进行压缩后{img.shape}')
    # 对高度进行压缩
#     img = img.reshape(new_depth, new_height // factor, factor, new_width)  # 重新排列为 (depth, height//factor, factor, width)
#     img = img.mean(axis=2)  # 对高度轴进行池化，计算每 4 行的平均
#     if annotation == True:
#         print(f'---------测试代码: 高度轴进行压缩后{img.shape}')


    return img

class MyDataseGM(Dataset):

    def __init__(self, data_list_path=None, env=None, train=False,datatype=None,Data=None, shape=[128,128,128]):
        # self.data_list = np.loadtxt(data_list_path, str, delimiter=",")
        # 有表头用下面的
        self.Type = datatype
        if self.Type == None:
            self.data_list = np.genfromtxt(data_list_path, dtype=str, delimiter=',', skip_header=1)
        else:
            self.data = Data
        self.env = env
        self.train = train
        self.aug_mode = random.randint(0, 12)
        self.shape = shape
        nifti_image = nib.load("/home/caojiaxiang/brain age/Third/ROI_MNI_V4.nii")
        self.aaldata = np.array(nifti_image.get_fdata())
        self.affine = nifti_image.affine

    def __len__(self):  # 返回整个数据集的大小
        if self.Type == None:
            return len(self.data_list)
        else:
            return len(self.data)
        

    def __getitem__(self, index):  # 根据索引index返回dataset[index]
        # dataset_id, site_id, pid, age, gender = self.data_list[index]
        if self.Type == None:
            dataset_id, dataset, site_name, site_id, pid, age, gender = self.data_list[index]
        else:
            pid, age= self.data.iloc[index]
        # pid, age = self.data_list[index]
        



        with self.env.begin(write=False) as txn:
#             buf = txn.get(pid.encode())
            buf = txn.get(f"{pid}_gm".encode())
        img_flat = np.frombuffer(buf, dtype=np.float32)
        x = img_flat.copy().reshape(91, 109, 91)
#         img = (x-np.min(x))/(np.max(x)-np.min(x))
        img = x
        '''translate 10'''
        # if self.train:
        #     coordinateTransformWrapper(img, maxDeg=0, maxShift=10, mirror_prob=0.)

        img = np.expand_dims(img, 0)
        img = torch.from_numpy(img)



        '''3d，数据增强  random value '''
        if self.train:
            img = self.apply_augment(img)
        else:
            resize_op = transforms.Resize(self.shape)
            img = resize_op(img)
        
        label = torch.FloatTensor([float(age)])
        sample = img, label

        return sample
    def apply_augment(self, img):
        if self.aug_mode == 1:
            x, y, z = gen_cord(imgsize=(91, 109, 91))
            crop_op = transforms.CenterSpatialCrop([x, y, z])
            img = crop_op(img)
        elif self.aug_mode == 2:
            rotate_op = transforms.Rotate(angle=[random.randint(0, 45),random.randint(0, 45),random.randint(0, 45)])
            img = rotate_op(img)
        elif self.aug_mode == 3:
            flip_op = transforms.Flip(spatial_axis=None)
            img = flip_op(img)
        elif self.aug_mode == 4:
            flip_op = transforms.RandFlip(prob=0.5, spatial_axis=random.randint(0, 2))
            img = flip_op(img)
        elif self.aug_mode == 5:
            flip_op = transforms.RandAxisFlip(prob=0.5)
            img = flip_op(img)
        elif self.aug_mode == 6:
            gaussian_op = transforms.RandGaussianNoise(std=0.02)
            img = gaussian_op(img)
        elif self.aug_mode == 7:
            gaussian_op = transforms.RandGaussianNoise(std=0.1)
            img = gaussian_op(img)
        elif self.aug_mode == 8:
            x, y, z = gen_cord(imgsize=(91, 109, 91))
            crop_op = transforms.CenterSpatialCrop([x, y, z])
            img = crop_op(img)
            flip_op = transforms.RandFlip(prob=0.5, spatial_axis=random.randint(0, 2))
            img = flip_op(img)
        resize_op = transforms.Resize(self.shape)
        return resize_op(img)
    

class MyDataseWM(MyDataseGM):
    def __getitem__(self, index):
        if self.Type is None:
            dataset_id, dataset, site_name, site_id, pid, age, gender = self.data_list[index]
        else:
            pid, age = self.data.iloc[index]

        with self.env.begin(write=False) as txn:
            buf = txn.get(f"{pid}_wm".encode())
        img_flat = np.frombuffer(buf, dtype=np.float32)
        x = img_flat.copy().reshape(91, 109, 91)
        img = (x - np.min(x)) / (np.max(x) - np.min(x))
        img = np.expand_dims(img, 0)
        img = torch.from_numpy(img)

        if self.train:
            img = self.apply_augment(img)
        else:
            resize_op = transforms.Resize(self.shape)
            img = resize_op(img)

        label = torch.FloatTensor([float(age)])
        sample = img, label
        return sample
    

class MyDataseCSF(MyDataseGM):
    def __getitem__(self, index):
        if self.Type is None:
            dataset_id, dataset, site_name, site_id, pid, age, gender = self.data_list[index]
        else:
            pid, age = self.data.iloc[index]

        with self.env.begin(write=False) as txn:
            buf = txn.get(f"{pid}_csf".encode())
        img_flat = np.frombuffer(buf, dtype=np.float32)
        x = img_flat.copy().reshape(91, 109, 91)
        img = (x - np.min(x)) / (np.max(x) - np.min(x))
        img = np.expand_dims(img, 0)
        img = torch.from_numpy(img)

        if self.train:
            img = self.apply_augment(img)
        else:
            resize_op = transforms.Resize(self.shape)
            img = resize_op(img)

        label = torch.FloatTensor([float(age)])
        sample = img, label
        return sample
    

class MyDataseGmWmCsf(MyDataseGM):
    def __getitem__(self, index):
        if self.Type is None:
            dataset_id, dataset, site_name, site_id, pid, age, gender = self.data_list[index]
        else:
            pid, age = self.data.iloc[index]

        with self.env.begin(write=False) as txn:
            buf_gm = txn.get(f"{pid}_gm".encode())
            buf_wm = txn.get(f"{pid}_wm".encode())
            buf_csf = txn.get(f"{pid}_csf".encode())

        gm = np.frombuffer(buf_gm, dtype=np.float32).reshape(91, 109, 91)
        wm = np.frombuffer(buf_wm, dtype=np.float32).reshape(91, 109, 91)
        csf = np.frombuffer(buf_csf, dtype=np.float32).reshape(91, 109, 91)

        # Normalize each modality separately
        def norm(img):
            return (img - np.min(img)) / (np.max(img) - np.min(img))

        gm = norm(gm)
        wm = norm(wm)
        csf = norm(csf)

        img = np.stack([gm, wm, csf], axis=0)  # Shape: [3, 91, 109, 91]
        img = torch.from_numpy(img)

#         if self.train:
#             img = self.apply_augment(img)
#         else:
#             resize_op = transforms.Resize([3, 91, 91, 109])
#             img = resize_op(img)

        label = torch.FloatTensor([float(age)])
        sample = img, label
        return sample
    

class MyDataseGmWmCsfT1w(MyDataseGM):
    def __init__(self, data_list_path=None, env=None, train=False, datatype=None, Data=None, shape=[128,128,128], env2=None):
        super().__init__(data_list_path=data_list_path, env=env, train=train, datatype=datatype, Data=Data, shape=shape)
        self.env2 = env2
    def __getitem__(self, index):
        if self.Type is None:
            dataset_id, dataset, site_name, site_id, pid, age, gender = self.data_list[index]
        else:
            pid, age = self.data.iloc[index]

        with self.env.begin(write=False) as txn:
            buf_gm = txn.get(f"{pid}_gm".encode())
            buf_wm = txn.get(f"{pid}_wm".encode())
            buf_csf = txn.get(f"{pid}_csf".encode())
        with self.env2.begin(write=False) as txn:
            buf = txn.get(pid.encode())
        gm = np.frombuffer(buf_gm, dtype=np.float32).reshape(91, 109, 91)
        wm = np.frombuffer(buf_wm, dtype=np.float32).reshape(91, 109, 91)
        csf = np.frombuffer(buf_csf, dtype=np.float32).reshape(91, 109, 91)
        t1 = np.frombuffer(buf, dtype=np.float32).reshape(91, 109, 91)

        # Normalize each modality separately
        def norm(img):
            return (img - np.min(img)) / (np.max(img) - np.min(img))

        gm = norm(gm)
        wm = norm(wm)
        csf = norm(csf)
        t1 = norm(t1)

        img = np.stack([gm, wm, csf,t1], axis=0)  # Shape: [3, 91, 109, 91]
        img = torch.from_numpy(img)

#         if self.train:
#             img = self.apply_augment(img)
#         else:
#             resize_op = transforms.Resize([3, 91, 91, 109])
#             img = resize_op(img)

        label = torch.FloatTensor([float(age)])
        sample = img, label
        return sample
    
    
class MyDataseGmWm(MyDataseGM):
    def __getitem__(self, index):
        if self.Type is None:
            dataset_id, dataset, site_name, site_id, pid, age, gender = self.data_list[index]
        else:
            pid, age = self.data.iloc[index]

        with self.env.begin(write=False) as txn:
            buf_gm = txn.get(f"{pid}_gm".encode())
            buf_wm = txn.get(f"{pid}_wm".encode())


        gm = np.frombuffer(buf_gm, dtype=np.float32).reshape(91, 109, 91)
        wm = np.frombuffer(buf_wm, dtype=np.float32).reshape(91, 109, 91)

        # Normalize each modality separately
        def norm(img):
            return (img - np.min(img)) / (np.max(img) - np.min(img))

        gm = norm(gm)
        wm = norm(wm)


        img = np.stack([gm, wm], axis=0)  # Shape: [2, 91, 109, 91]
        img = torch.from_numpy(img)

#         if self.train:
#             img = self.apply_augment(img)
#         else:
#             resize_op = transforms.Resize([3, 91, 91, 109])
#             img = resize_op(img)

        label = torch.FloatTensor([float(age)])
        sample = img, label
        return sample
    
    
# class MyDataseT1w(MyDataseGM):
#     def __getitem__(self, index):
#         if self.Type is None:
#             pid, age= self.data_list[index]
#         else:
#             pid, age = self.data.iloc[index]

#         with self.env.begin(write=False) as txn:
#             buf = txn.get(pid.encode())
#         img_flat = np.frombuffer(buf, dtype=np.float32)
#         x = img_flat.copy().reshape(91, 109, 91)
#         img = (x - np.min(x)) / (np.max(x) - np.min(x))
#         img = np.expand_dims(img, 0)
#         img = torch.from_numpy(img)

#         if self.train:
#             img = self.apply_augment(img)
#         else:
#             resize_op = transforms.Resize(self.shape)
#             img = resize_op(img)

#         label = torch.FloatTensor([float(age)])
#         sample = img, label
#         return sample
    
    
class MyDataseT1w(Dataset):

    def __init__(self, data_list_path=None, env=None, train=False,datatype=None,Data=None, shape=[128,128,128]):
        # self.data_list = np.loadtxt(data_list_path, str, delimiter=",")
        # 有表头用下面的
        self.Type = datatype
        if self.Type == None:
            self.data_list = np.genfromtxt(data_list_path, dtype=str, delimiter=',', skip_header=1)
        else:
            self.data = Data
        self.env = env
        self.train = train
        self.shape = shape
    
        # 被注释的两个变换的计算量太大
        self.train_transforms = transforms.Compose([
            transforms.RandSpatialCrop(roi_size=(80, 96, 80), random_center=True, random_size=False),
            transforms.Resize(spatial_size=shape),
            transforms.RandFlip(prob=0.5, spatial_axis=0),
            transforms.RandFlip(prob=0.5, spatial_axis=1),
            transforms.RandRotate(range_x=0.1, range_y=0.1, range_z=0.1, prob=0.5),
            transforms.RandAffine(prob=0.3, translate_range=(5,5,5), scale_range=(0.05,0.05,0.05)),
            transforms.RandGaussianNoise(prob=0.3, std=0.05),
            transforms.RandBiasField(prob=0.3),
            transforms.RandAdjustContrast(prob=0.2, gamma=(0.7, 1.5)),
            transforms.NormalizeIntensity(nonzero=True, channel_wise=True)
        ])
        self.test_transforms = transforms.Compose([
            transforms.Resize(spatial_size=shape),
            transforms.NormalizeIntensity(nonzero=True, channel_wise=True)
        ])

    def __len__(self):  # 返回整个数据集的大小
        if self.Type == None:
            return len(self.data_list)
        else:
            return len(self.data)
        

    def __getitem__(self, index):  # 根据索引index返回dataset[index]
        # dataset_id, site_id, pid, age, gender = self.data_list[index]
        if self.Type == None:
            pid, age= self.data_list[index]
        else:
            pid, age= self.data.iloc[index]
        # pid, age = self.data_list[index]
        



        with self.env.begin(write=False) as txn:
            buf = txn.get(pid.encode())
        img_flat = np.frombuffer(buf, dtype=np.float32)
        x = img_flat.copy().reshape(91, 109, 91)



        img = np.expand_dims(x, 0)
        img = torch.from_numpy(img)



        '''3d，数据增强  random value '''
        if self.train:
            img = self.train_transforms(img)
            
        else:
            img = self.test_transforms(img)

        label = torch.FloatTensor([float(age)])
        sample = img, label

        return sample




class MyDataseT1wRBA(Dataset):

    def __init__(self, data_list_path=None, env=None, train=False,datatype=None,Data=None, shape=[128,128,128]):
        # self.data_list = np.loadtxt(data_list_path, str, delimiter=",")
        # 有表头用下面的
        self.Type = datatype
        if self.Type == None:
            self.data_list = np.genfromtxt(data_list_path, dtype=str, delimiter=',', skip_header=1)
        else:
            self.data = Data
        self.env = env
        self.train = train
        self.shape = shape
        self.region_tensor = torch.load("/home/cjx/afterHW/ATUN/AAL_regions_116.pt")  # [116, 91, 109, 91]



    
        # 被注释的两个变换的计算量太大
        self.train_transforms = transforms.Compose([
            transforms.RandSpatialCrop(roi_size=(80, 96, 80), random_center=True, random_size=False),
            transforms.Resize(spatial_size=shape),
            transforms.RandFlip(prob=0.5, spatial_axis=0),
            transforms.RandFlip(prob=0.5, spatial_axis=1),
            transforms.RandRotate(range_x=0.1, range_y=0.1, range_z=0.1, prob=0.5),
            transforms.RandAffine(prob=0.3, translate_range=(5,5,5), scale_range=(0.05,0.05,0.05)),
            transforms.RandGaussianNoise(prob=0.3, std=0.05),
            transforms.RandBiasField(prob=0.3),
            transforms.RandAdjustContrast(prob=0.2, gamma=(0.7, 1.5)),
            transforms.NormalizeIntensity(nonzero=True, channel_wise=True)
        ])
        self.test_transforms = transforms.Compose([
            transforms.Resize(spatial_size=shape),
            transforms.NormalizeIntensity(nonzero=True, channel_wise=True)
        ])

    def __len__(self):  # 返回整个数据集的大小
        if self.Type == None:
            return len(self.data_list)
        else:
            return len(self.data)
        

    def __getitem__(self, index):  # 根据索引index返回dataset[index]
        # dataset_id, site_id, pid, age, gender = self.data_list[index]
        if self.Type is None:
            pid, age= self.data_list[index]
        else:
            pid, age= self.data.iloc[index]
        # pid, age = self.data_list[index]
        



        with self.env.begin(write=False) as txn:
            buf = txn.get(pid.encode())
        img_flat = np.frombuffer(buf, dtype=np.float32)
        x = img_flat.copy().reshape(91, 109, 91)



        img = np.expand_dims(x, axis=0)
        img = torch.from_numpy(img)



        '''3d，数据增强  random value '''
        if self.train:
            img = self.train_transforms(img)
            
        else:
            img = self.test_transforms(img)

        label = torch.FloatTensor([float(age)])

        # 创建全零张量
        rba_age = torch.zeros(117, dtype=torch.float32)

        # 将 age 复制到第1~116列
        rba_age[1:] = label.repeat(116)

        rand_region_idx = torch.randint(0, 117, (1,)).item()
        region_mask = self.region_tensor[rand_region_idx, :, :, :].float()  # [D, H, W]
        noise = torch.randn_like(region_mask) * 0.3 * region_mask
        noise_img = img.clone()

        noise_img = noise_img + noise.unsqueeze(0)
        # print(noise_img.shape)
        sample = img, label, self.region_tensor,rba_age,noise_img,rand_region_idx

        return sample


class MyDataseT1w_iD(Dataset):

    def __init__(self, data_list_path=None, env=None, train=False,datatype=None,Data=None, shape=[128,128,128]):
        # self.data_list = np.loadtxt(data_list_path, str, delimiter=",")
        # 有表头用下面的
        self.Type = datatype
        if self.Type == None:
            self.data_list = np.genfromtxt(data_list_path, dtype=str, delimiter=',', skip_header=1)
        else:
            self.data = Data
        self.env = env
        self.train = train
        self.shape = shape
    
        # 被注释的两个变换的计算量太大
        self.train_transforms = transforms.Compose([
            transforms.RandSpatialCrop(roi_size=(80, 96, 80), random_center=True, random_size=False),
            transforms.Resize(spatial_size=shape),
            transforms.RandFlip(prob=0.5, spatial_axis=0),
            transforms.RandFlip(prob=0.5, spatial_axis=1),
            transforms.RandRotate(range_x=0.1, range_y=0.1, range_z=0.1, prob=0.5),
            transforms.RandAffine(prob=0.3, translate_range=(5,5,5), scale_range=(0.05,0.05,0.05)),
            transforms.RandGaussianNoise(prob=0.3, std=0.05),
            transforms.RandBiasField(prob=0.3),
            transforms.RandAdjustContrast(prob=0.2, gamma=(0.7, 1.5)),
            transforms.NormalizeIntensity(nonzero=True, channel_wise=True)
        ])
        self.test_transforms = transforms.Compose([
            transforms.Resize(spatial_size=shape),
            transforms.NormalizeIntensity(nonzero=True, channel_wise=True)
        ])

    def __len__(self):  # 返回整个数据集的大小
        if self.Type == None:
            return len(self.data_list)
        else:
            return len(self.data)
        

    def __getitem__(self, index):  # 根据索引index返回dataset[index]
        # dataset_id, site_id, pid, age, gender = self.data_list[index]
        if self.Type == None:
            pid, age= self.data_list[index]
        else:
            pid, age= self.data.iloc[index]
        # pid, age = self.data_list[index]
        



        with self.env.begin(write=False) as txn:
            buf = txn.get(pid.encode())
        img_flat = np.frombuffer(buf, dtype=np.float32)
        x = img_flat.copy().reshape(91, 109, 91)



        img = np.expand_dims(x, 0)
        img = torch.from_numpy(img)



        '''3d，数据增强  random value '''
        if self.train:
            img = self.train_transforms(img)
            
        else:
            img = self.test_transforms(img)

        label = torch.FloatTensor([float(age)])
        sample = img, label,pid

        return sample


class MyDataseT1w_4to1(Dataset):

    def __init__(self, data_list_path=None, env=None, train=False,datatype=None,Data=None, shape=[128,128,128]):
        # self.data_list = np.loadtxt(data_list_path, str, delimiter=",")
        # 有表头用下面的
        self.Type = datatype
        if self.Type == None:
            self.data_list = np.genfromtxt(data_list_path, dtype=str, delimiter=',', skip_header=1)
        else:
            self.data = Data
        self.env = env
        self.train = train
        self.shape = shape
    
        # 被注释的两个变换的计算量太大
        self.train_transforms = transforms.Compose([
            transforms.RandSpatialCrop(roi_size=(80, 96, 80), random_center=True, random_size=False),
            transforms.Resize(spatial_size=shape),
            transforms.RandFlip(prob=0.5, spatial_axis=0),
            transforms.RandFlip(prob=0.5, spatial_axis=1),
            transforms.RandRotate(range_x=0.1, range_y=0.1, range_z=0.1, prob=0.5),
            transforms.RandAffine(prob=0.3, translate_range=(5,5,5), scale_range=(0.05,0.05,0.05)),
            transforms.RandGaussianNoise(prob=0.3, std=0.05),
            transforms.RandBiasField(prob=0.3),
            transforms.RandAdjustContrast(prob=0.2, gamma=(0.7, 1.5)),
            transforms.NormalizeIntensity(nonzero=True, channel_wise=True)
        ])
        self.test_transforms = transforms.Compose([
            transforms.Resize(spatial_size=shape),
            transforms.NormalizeIntensity(nonzero=True, channel_wise=True)
        ])

    def __len__(self):  # 返回整个数据集的大小
        if self.Type == None:
            return len(self.data_list)
        else:
            return len(self.data)
        

    def __getitem__(self, index):  # 根据索引index返回dataset[index]
        # dataset_id, site_id, pid, age, gender = self.data_list[index]
        if self.Type == None:
            pid, age= self.data_list[index]
        else:
            pid, age= self.data.iloc[index]
        # pid, age = self.data_list[index]
        



        with self.env.begin(write=False) as txn:
            buf = txn.get(pid.encode())
        img_flat = np.frombuffer(buf, dtype=np.float32)
        x = img_flat.copy().reshape(91, 109, 91)
        x = downsample_4x_3d(x, factor=4)



        img = np.expand_dims(x, 0)
        img = torch.from_numpy(img)



        '''3d，数据增强  random value '''
        if self.train:
            img = self.train_transforms(img)
            
        else:
            img = self.test_transforms(img)

        label = torch.FloatTensor([float(age)])
        sample = img, label

        return sample



class DanRBADataset(Dataset):

    def __init__(self, data_list_path, env, train=False,shape=[91,109,91],i=0):
        # self.data_list = np.loadtxt(data_list_path, str, delimiter=",")
        # 有表头用下面的
        self.data_list = np.genfromtxt(data_list_path, dtype=str, delimiter=',', skip_header=1) 
        self.env = env
        self.train = train
        self.i = i
        self.dim = shape
        self.image_path1 = "/home/cjx/Im/ROI_MNI_V4.nii"
        self.image_obj1 = nib.load(self.image_path1)
        self.image_data1 = np.array(self.image_obj1.get_fdata())
        self.train_transforms = transforms.Compose([
            # transforms.RandSpatialCrop(roi_size=(80, 96, 80), random_center=True, random_size=False),
            transforms.Resize(spatial_size=shape),
            transforms.RandFlip(prob=0.5, spatial_axis=0),
            transforms.RandFlip(prob=0.5, spatial_axis=1),
            transforms.RandRotate(range_x=0.1, range_y=0.1, range_z=0.1, prob=0.5),
            transforms.RandAffine(prob=0.3, translate_range=(5,5,5), scale_range=(0.05,0.05,0.05)),
            transforms.RandGaussianNoise(prob=0.3, std=0.05),
            transforms.RandBiasField(prob=0.3),
            transforms.RandAdjustContrast(prob=0.2, gamma=(0.7, 1.5)),
            transforms.NormalizeIntensity(nonzero=True, channel_wise=True)
        ])
        self.test_transforms = transforms.Compose([
            transforms.Resize(spatial_size=shape),
            transforms.NormalizeIntensity(nonzero=True, channel_wise=True)
        ])

    def __len__(self):  # 返回整个数据集的大小
        return len(self.data_list)

    def __getitem__(self, index):  # 根据索引index返回dataset[index]
        # dataset_id, site_id, pid, age, gender = self.data_list[index]
        pid, age= self.data_list[index]
        # pid, age = self.data_list[index]




        with self.env.begin(write=False) as txn:
            buf = txn.get(pid.encode())
        img_flat = np.frombuffer(buf, dtype=np.float32)
        img = img_flat.copy().reshape(91, 109, 91)
        img[~(self.image_data1 == self.i)] = 0
        '''translate 10'''
        # if self.train:
        #     coordinateTransformWrapper(img, maxDeg=0, maxShift=10, mirror_prob=0.)

        img = np.expand_dims(img, 0)
        img = torch.from_numpy(img)



        '''3d，数据增强  random value '''
        if self.train:
            img = self.train_transforms(img)
            
        else:
            img = self.test_transforms(img)


        label = torch.FloatTensor([float(age)])
        sample = img, label

        return sample


class ClinicalMRIDataset(Dataset):
    """Generic LMDB dataset for clinical FLAIR / T1w fine-tuning and evaluation.

    Supports both pickled/zlib-compressed volumes and raw float32 buffers stored
    under keys `{subjid}`, `{subjid}_{cat}`, or `{subjid}{cat}`.
    """

    def __init__(self, df: pd.DataFrame, env: lmdb.Environment, cat: str = "flair", train: bool = False, shape=(91, 109, 91)):
        import pickle
        import zlib
        self._pickle = pickle
        self._zlib = zlib
        self.df = df.reset_index(drop=True)
        self.env = env
        self.cat = cat
        self.train = train
        self.shape = list(shape)

        id_col = "subjid" if "subjid" in self.df.columns else ("Subject ID" if "Subject ID" in self.df.columns else self.df.columns[0])
        self.ids = self.df[id_col].astype(str).tolist()
        self.ages = pd.to_numeric(self.df["age"], errors="coerce").values.astype(np.float32)

        self.train_transforms = transforms.Compose([
            transforms.Resize(spatial_size=self.shape),
            transforms.RandFlip(prob=0.5, spatial_axis=0),
            transforms.RandGaussianNoise(prob=0.2, std=0.03),
            transforms.NormalizeIntensity(nonzero=True, channel_wise=True),
        ])
        self.test_transforms = transforms.Compose([
            transforms.Resize(spatial_size=self.shape),
            transforms.NormalizeIntensity(nonzero=True, channel_wise=True),
        ])

    def __len__(self):
        return len(self.ids)

    def _load_volume(self, sid: str) -> np.ndarray:
        candidates = [sid, f"{sid}_{self.cat}", f"{sid}{self.cat}", f"{sid}_{self.cat.upper()}", f"{sid}{self.cat.upper()}"]
        with self.env.begin(write=False) as txn:
            buf = None
            for k in candidates:
                buf = txn.get(k.encode())
                if buf is not None:
                    break
        if buf is None:
            raise KeyError(f"Subject key not found in LMDB for id={sid!r} (tried {candidates})")
        try:
            arr = self._pickle.loads(self._zlib.decompress(buf))
        except Exception:
            arr = np.frombuffer(buf, dtype=np.float32).copy().reshape(91, 109, 91)
        arr = np.asarray(arr, dtype=np.float32)
        if arr.ndim == 3:
            arr = np.expand_dims(arr, 0)
        return arr

    def __getitem__(self, index):
        img = torch.from_numpy(self._load_volume(self.ids[index]))
        img = self.train_transforms(img) if self.train else self.test_transforms(img)
        label = torch.tensor([float(self.ages[index])], dtype=torch.float32)
        return img, label


# Backward-compatible aliases for legacy fine-tuning imports
dataGeneratorADNI = ClinicalMRIDataset
dataGeneratorClinal = ClinicalMRIDataset
dataGeneratorClinalHighTrainDistill = ClinicalMRIDataset
