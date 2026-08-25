"""
BESTIE
Copyright (c) 2022-present NAVER Corp.
MIT License
"""

import os
from PIL import Image
import numpy as np

import torch
import torchvision.transforms.functional as TF
from .transforms import transforms as T

from torch.utils.data import Dataset
from .utils import gaussian, pseudo_label_generation

# Added for native COCO parsing
from pycocotools.coco import COCO 


def get_dataset(args, mode):
    # Differentiate normalization statistics based on the dataset
    if 'coco' in args.dataset:
        mean_vals = [0.471, 0.448, 0.408]
        std_vals = [0.234, 0.239, 0.242]
    else:
        mean_vals = [0.485, 0.456, 0.406]
        std_vals = [0.229, 0.224, 0.225]
        
    if mode == 'train':
        crop_size = int(args.crop_size)
        input_size = crop_size + 64
    
        min_resize_value = input_size
        max_resize_value = input_size
        resize_factor = 32

        min_scale = 0.7
        max_scale = 1.3
        scale_step_size = 0.1
        crop_h, crop_w = crop_size, crop_size

        pad_value = tuple([int(v * 255) for v in mean_vals])
        ignore_label = (0, 0, 0)

        transform = T.Compose(
            [
                T.PhotometricDistort(),
                T.Resize(min_resize_value, 
                         max_resize_value, 
                         resize_factor),
                T.RandomScale(
                    min_scale,
                    max_scale,
                    scale_step_size
                ),
                T.RandomCrop(
                    crop_h,
                    crop_w,
                    pad_value,
                    ignore_label,
                    random_pad=True
                ),
                T.ToTensor(),
                T.RandomHorizontalFlip(),
                T.Normalize(
                    mean_vals,
                    std_vals
                )
            ]
        )
        
        if 'coco' in args.dataset:
            # Native COCO routing
            ann_file = os.path.join(args.root_dir, 'annotations/instances_train2017.json')
            img_dir = os.path.join(args.root_dir, 'train2017')
            
            dataset = COCODataset(ann_file, 
                                  img_dir,
                                  root_dir=args.root_dir, 
                                  num_classes=args.num_classes, 
                                  transform=transform, 
                                  sup=args.sup,
                                  sigma=args.sigma, 
                                  point_thresh=args.pseudo_thresh)
        else:
            # Original VOC routing
            data_list = "data/train_cls.txt"
            
            dataset = VOCDataset(data_list, 
                                 root_dir=args.root_dir, 
                                 num_classes=args.num_classes, 
                                 transform=transform, 
                                 sup=args.sup,
                                 sigma=args.sigma, 
                                 point_thresh=args.pseudo_thresh)
            
    else:
        if 'coco' in args.dataset:
            # Native COCO validation routing
            ann_file = os.path.join(args.root_dir, 'annotations/instances_val2017.json')
            img_dir = os.path.join(args.root_dir, 'val2017')
            
            dataset = COCOTestDataset(ann_file, 
                                      img_dir,
                                      root_dir=args.root_dir, 
                                      num_classes=args.num_classes,
                                      mean=mean_vals,
                                      std=std_vals)
        else:
            # Original VOC validation routing
            data_list = "data/val_cls.txt"
            
            dataset = VOCTestDataset(data_list, 
                                     root_dir=args.root_dir, 
                                     num_classes=args.num_classes)

    return dataset


class COCODataset(Dataset):
    def __init__(self, ann_file, img_dir, root_dir, num_classes=80, 
                 transform=None, sup='cls', sigma=8, point_thresh=0.5):
        
        self.num_classes = num_classes
        self.transform = transform
        self.sigma = sigma
        self.sup = sup
        self.point_thresh = point_thresh
        self.img_dir = img_dir
        self.root_dir = root_dir
        
        self.g = gaussian(sigma)
        
        self.coco = COCO(ann_file)
        self.img_ids = self.coco.getImgIds()
        
        self.cat_ids = sorted(self.coco.getCatIds())
        self.cat2idx = {cat_id: i for i, cat_id in enumerate(self.cat_ids)}
        
        self.valid_img_ids = []
        for img_id in self.img_ids:
            ann_ids = self.coco.getAnnIds(imgIds=img_id)
            if len(ann_ids) > 0:
                self.valid_img_ids.append(img_id)

        # --- Start of Validation Block ---
        print("Validating WSSS maps...")
        new_valid_img_ids = []
        missing_count = 0
        seg_map_dir = os.path.join(self.root_dir, "WSSS_maps")
        
        for img_id in self.valid_img_ids: 
            # Get the base name exactly as __getitem__ does
            img_info = self.coco.loadImgs(img_id)[0]
            file_name = img_info['file_name']
            base_name = file_name.split('.')[0]
            
            # Construct the path to the expected segmentation map
            seg_map_path = os.path.join(seg_map_dir, base_name + '.png')
            
            if os.path.exists(seg_map_path):
                new_valid_img_ids.append(img_id)
            else:
                missing_count += 1
                print(seg_map_path)
        
        # Reassign the filtered list back to the correct dataset variable
        self.valid_img_ids = new_valid_img_ids
        print(f"⚠️ Found and removed {missing_count} missing WSSS maps from the dataset.")
        # --- End of Validation Block ---
                
    def __len__(self):
        return len(self.valid_img_ids)

    def __getitem__(self, idx):
        img_id = self.valid_img_ids[idx]
        img_info = self.coco.loadImgs(img_id)[0]
        file_name = img_info['file_name']
        base_name = file_name.split('.')[0]
        
        img_path = os.path.join(self.img_dir, file_name)
        
        seg_map_dir = os.path.join(self.root_dir, "WSSS_maps")
        if self.sup == 'point':
            point_dir = os.path.join(self.root_dir, "Center_points")
        else:    
            point_dir = os.path.join(self.root_dir, "Peak_points")
            
        seg_map_path = os.path.join(seg_map_dir, base_name + '.png')
        point_txt = os.path.join(point_dir, base_name + '.txt')

        ann_ids = self.coco.getAnnIds(imgIds=img_id)
        anns = self.coco.loadAnns(ann_ids)
        
        cls_label = np.zeros((self.num_classes,), dtype=np.float32)
        for ann in anns:
            cls_idx = self.cat2idx[ann['category_id']]
            cls_label[cls_idx] = 1.

        with open(point_txt, 'r') as pf:
            points = pf.read().splitlines()
            points = [p.strip().split(" ") for p in points]
            points = [[float(p[0]), float(p[1]), int(p[2]), float(p[3])] 
                      for p in points if float(p[3]) > self.point_thresh]

        img = np.uint8(Image.open(img_path).convert("RGB"))
        seg_map = np.uint8(Image.open(seg_map_path))
        
        if self.transform is not None:
            img, seg_map, points = self.transform(img, seg_map, points)

        center_map, offset_map, weight = pseudo_label_generation(
            self.sup, seg_map.numpy(), points, cls_label, 
            self.num_classes, self.sigma, self.g)
        
        point_list = self.make_class_wise_point_list(points)
        
        seg_map = seg_map.long()
        center_map = torch.from_numpy(center_map)
        offset_map = torch.from_numpy(offset_map)
        weight = torch.from_numpy(weight)
        point_list = torch.from_numpy(point_list)
        
        return img, cls_label, seg_map, center_map, offset_map, weight, point_list

    def make_class_wise_point_list(self, points):
        MAX_NUM_POINTS = 128
        point_list = np.zeros((self.num_classes, MAX_NUM_POINTS, 2), dtype=np.int32)
        point_count = [0 for _ in range(self.num_classes)]
        
        for (x, y, cls, _) in points:
            if point_count[cls] < MAX_NUM_POINTS:
                point_list[cls][point_count[cls]] = [y, x]
                point_count[cls] += 1
            
        return point_list


class COCOTestDataset(Dataset):
    def __init__(self, ann_file, img_dir, root_dir, num_classes=80,
                 mean=[0.471, 0.448, 0.408], std=[0.234, 0.239, 0.242]):
        
        self.num_classes = num_classes
        self.img_dir = img_dir
        self.root_dir = root_dir
        self.mean = mean
        self.std = std
        
        self.coco = COCO(ann_file)
        self.img_ids = self.coco.getImgIds()
        
        self.cat_ids = sorted(self.coco.getCatIds())
        self.cat2idx = {cat_id: i for i, cat_id in enumerate(self.cat_ids)}
        
        self.valid_img_ids = []
        for img_id in self.img_ids:
            ann_ids = self.coco.getAnnIds(imgIds=img_id)
            if len(ann_ids) > 0:
                self.valid_img_ids.append(img_id)
                
    def __len__(self):
        return len(self.valid_img_ids)

    def __getitem__(self, idx):
        img_id = self.valid_img_ids[idx]
        img_info = self.coco.loadImgs(img_id)[0]
        file_name = img_info['file_name']
        base_name = file_name.split('.')[0]
        
        img_path = os.path.join(self.img_dir, file_name)
        
        point_dir = os.path.join(self.root_dir, "Center_points")
        point_txt = os.path.join(point_dir, base_name + '.txt')

        ann_ids = self.coco.getAnnIds(imgIds=img_id)
        anns = self.coco.loadAnns(ann_ids)
        
        cls_label = np.zeros((self.num_classes,), dtype=np.float32)
        for ann in anns:
            cls_idx = self.cat2idx[ann['category_id']]
            cls_label[cls_idx] = 1.

        points_cls = [[] for _ in range(self.num_classes)]
        if os.path.exists(point_txt):
            with open(point_txt, 'r') as pf:
                points = pf.read().splitlines()
                points = [p.strip().split(" ") for p in points]
                for p in points:
                    x, y, cls_idx, _ = float(p[0]), float(p[1]), int(p[2]), float(p[3])
                    points_cls[cls_idx].append((y, x))

        img = Image.open(img_path).convert("RGB")
        ori_w, ori_h = img.size

        new_h = (ori_h + 31) // 32 * 32
        new_w = (ori_w + 31) // 32 * 32

        img = img.resize((new_w, new_h), Image.BILINEAR)
        img = TF.to_tensor(img)
        img = TF.normalize(img, mean=self.mean, std=self.std)
        
        return img, cls_label, points_cls, base_name, (ori_h, ori_w)


class VOCDataset(Dataset):
    def __init__(self, datalist_file, root_dir, num_classes=20, 
                 transform=None, sup='cls', sigma=8, point_thresh=0.5):
        
        self.num_classes = num_classes
        self.transform = transform
        self.sigma = sigma
        self.sup = sup
        self.point_thresh = point_thresh
        
        self.g = gaussian(sigma)
        
        self.dat_list = self.read_labeled_image_list(root_dir, datalist_file)
        
    def __getitem__(self, idx):
        img_path = self.dat_list["img"][idx]
        seg_map_path = self.dat_list["seg_map"][idx]
        cls_label = self.dat_list["cls_label"][idx]
        points = self.dat_list["point"][idx]
        
        img = np.uint8(Image.open(img_path).convert("RGB"))
        seg_map = np.uint8(Image.open(seg_map_path))
        
        if self.transform is not None:
            img, seg_map, points = self.transform(img, seg_map, points)

        center_map, offset_map, weight = pseudo_label_generation(self.sup,
                                                                  seg_map.numpy(), 
                                                                  points, 
                                                                  cls_label, 
                                                                  self.num_classes, 
                                                                  self.sigma, 
                                                                  self.g)
        
        point_list = self.make_class_wise_point_list(points)
        
        seg_map = seg_map.long()
        center_map = torch.from_numpy(center_map)
        offset_map = torch.from_numpy(offset_map)
        weight = torch.from_numpy(weight)
        point_list = torch.from_numpy(point_list)
        
        return img, cls_label, seg_map, center_map, offset_map, weight, point_list
        
    def make_class_wise_point_list(self, points):
        MAX_NUM_POINTS = 128
        
        point_list = np.zeros((self.num_classes, MAX_NUM_POINTS, 2), dtype=np.int32)
        point_count = [0 for _ in range(self.num_classes)]
        
        for (x, y, cls, _ ) in points:
            point_list[cls][point_count[cls]] = [y, x]
            point_count[cls] += 1
            
        return point_list
        
    def read_labeled_image_list(self, root_dir, data_list):
        img_dir = os.path.join(root_dir, "JPEGImages")
        seg_map_dir = os.path.join(root_dir, "WSSS_maps")
        
        if self.sup == 'point':
            point_dir = os.path.join(root_dir, "Center_points")
        else:    
            point_dir = os.path.join(root_dir, "Peak_points")
            
        with open(data_list, 'r') as f:
            lines = f.read().splitlines()
            
        img_list = []
        label_list = []
        seg_map_list = []
        point_list = []
        
        np.random.shuffle(lines)
        
        for line in lines:
            fields = line.strip().split(" ")
            
            image_path = os.path.join(img_dir, fields[0] + '.jpg')
            seg_map_path = os.path.join(seg_map_dir, fields[0] + '.png')
            point_txt = os.path.join(point_dir, fields[0] + '.txt')
            
            labels = np.zeros((self.num_classes,), dtype=np.float32)
            for i in range(len(fields)-1):
                index = int(fields[i+1])
                labels[index] = 1.
                
            with open(point_txt, 'r') as pf:
                points = pf.read().splitlines()
                points = [p.strip().split(" ") for p in points]
                points = [ [float(p[0]), float(p[1]), int(p[2]), float(p[3])] for p in points if float(p[3]) > self.point_thresh]
                
            img_list.append(image_path)
            seg_map_list.append(seg_map_path)
            point_list.append(points)
            label_list.append(labels)
            
        return {"img": img_list, 
                "cls_label": label_list, 
                "seg_map": seg_map_list, 
                "point": point_list}
    
    def __len__(self):
        return len(self.dat_list["img"])
        

class VOCTestDataset(Dataset):
    def __init__(self, datalist_file, root_dir, num_classes=20):
        
        self.num_classes = num_classes
        self.dat_list = self.read_labeled_image_list(root_dir, datalist_file)
        
    def __getitem__(self, idx):
        fname = self.dat_list["fname"][idx]
        img_path = self.dat_list["img"][idx]
        cls_label = self.dat_list["cls_label"][idx]
        points = self.dat_list["point"][idx]
        
        img = Image.open(img_path).convert("RGB")
        
        ori_w, ori_h = img.size

        new_h = (ori_h + 31) // 32 * 32
        new_w = (ori_w + 31) // 32 * 32

        img = img.resize((new_w, new_h), Image.BILINEAR)
        img = TF.to_tensor(img)
        img = TF.normalize(img, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        
        return img, cls_label, points, fname, (ori_h, ori_w)
        
    def read_labeled_image_list(self, root_dir, data_list):
        img_dir = os.path.join(root_dir, "JPEGImages")
        mask_dir = os.path.join(root_dir, "SegmentationObjectAug")
        point_dir = os.path.join(root_dir, "Center_points")
            
        with open(data_list, 'r') as f:
            lines = f.read().splitlines()
            
        fname_list = []
        img_list = []
        mask_list = []
        label_list = []
        point_list = []
        
        for line in lines:
            fields = line.strip().split(" ")
            
            image_path = os.path.join(img_dir, fields[0] + '.jpg')
            mask_path = os.path.join(mask_dir, fields[0] + '.png')
            point_txt = os.path.join(point_dir, fields[0] + '.txt')
            
            labels = np.zeros((self.num_classes,), dtype=np.float32)
            for i in range(len(fields)-1):
                index = int(fields[i+1])
                labels[index] = 1.
                
            with open(point_txt, 'r') as pf:
                points = pf.read().splitlines()
                points = [p.strip().split(" ") for p in points]
                points = [ [float(p[0]), float(p[1]), int(p[2]), float(p[3])] for p in points]
                
                points_cls = [[] for _ in range(self.num_classes)]
                for (x, y, cls, _ ) in points:
                    points_cls[cls].append((y, x))
                
            fname_list.append(fields[0])
            img_list.append(image_path)
            mask_list.append(mask_path)
            point_list.append(points_cls)
            label_list.append(labels)
            
        return {"img": img_list, 
                "mask": mask_list,
                "cls_label": label_list, 
                "point": point_list, 
                "fname": fname_list}
    
    def __len__(self):
        return len(self.dat_list["img"])