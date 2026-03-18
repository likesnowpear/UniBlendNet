import os
import numpy as np
import torch.utils.data as data
import torchvision
import torchvision.transforms as transforms
from random import random, choice
from PIL import Image
from torchvision.transforms import InterpolationMode

class TestSet(data.Dataset):
    def __init__(self, set_path, set_type):
        path_dir = f"{set_path}/{set_type}"
        self.img_list = sorted([
            os.path.join(path_dir, f)
            for f in os.listdir(path_dir)
            if f.endswith(".png")
        ])


    def __len__(self):
        return len(self.img_list)

    def __getitem__(self, index):
        img_path = self.img_list[index]
        filename = os.path.basename(img_path)

        img = Image.open(img_path).convert('RGB')
        img = transforms.ToTensor()(img)

        return img, filename



class ImageSet(data.Dataset):
    def __init__(self, set_path, set_type, aug=True):
        path_dir = '{}/{}'.format(set_path, set_type)

        self.aug = aug

        self.gt_list = []
        self.inp_list = []
        self.num_samples = 0

        file_list = [f for f in os.listdir(path_dir) if f.endswith("gt.png")]

        for f in file_list:
            inp_path = os.path.join(path_dir, f.replace("gt", "in"))
            gt_path = os.path.join(path_dir, f)

            self.inp_list.append(inp_path)
            self.gt_list.append(gt_path)
            self.num_samples += 1

        assert len(self.inp_list) == len(self.gt_list)
        assert len(self.inp_list) == self.num_samples

    def __len__(self):
        return self.num_samples

    def augs(self, inp, gt):

        # no crop / no resize → full image training

        if random() < 0.5:
            inp = torchvision.transforms.functional.hflip(inp)
            gt = torchvision.transforms.functional.hflip(gt)

        if random() < 0.5:
            inp = torchvision.transforms.functional.vflip(inp)
            gt = torchvision.transforms.functional.vflip(gt)

        return inp, gt

    def __getitem__(self, index):
        inp_data = Image.open(self.inp_list[index])
        gt_data = Image.open(self.gt_list[index])

        to_tensor = transforms.ToTensor()

        if self.aug:
            inp_data, gt_data = self.augs(inp_data, gt_data)

        return to_tensor(inp_data), to_tensor(gt_data)
