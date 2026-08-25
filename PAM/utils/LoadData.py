# ------------------------------------------------------------------------------
# Reference: https://github.com/qjadud1994/DRS/blob/main/utils/LoadData.py
# Modified to support both VOC (via .txt lists) and COCO (via pycocotools)
# ------------------------------------------------------------------------------

from .transforms import transforms
from torch.utils.data import DataLoader, Dataset
import torch
import numpy as np
import os
from PIL import Image

try:
    from pycocotools.coco import COCO
except ImportError:
    print("Please install pycocotools: pip install pycocotools")


def train_data_loader(args):
    mean_vals = [0.485, 0.456, 0.406]
    std_vals = [0.229, 0.224, 0.225]
        
    input_size = int(args.input_size)
    crop_size = int(args.crop_size)
    tsfm_train = transforms.Compose(
        [
            transforms.Resize(input_size),  
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
            transforms.RandomCrop(crop_size),
            transforms.ToTensor(),
            transforms.Normalize(mean_vals, std_vals),
        ]
    )

    if args.dataset == 'coco':
        # Assumes standard COCO structure: root_dir/train2017 and root_dir/annotations/instances_train2017.json
        img_dir = os.path.join(args.root_dir, "train2017")
        ann_file = os.path.join(args.root_dir, "annotations", "instances_train2017.json")
        img_train = COCODataset(img_dir, ann_file, transform=tsfm_train, num_classes=args.num_classes)
    else:
        train_list = os.path.join(args.root_dir, "ImageSets/Segmentation/train_cls.txt")
        img_train = VOCDataset(train_list, crop_size, root_dir=args.root_dir, num_classes=args.num_classes, transform=tsfm_train, mode='train')

    train_loader = DataLoader(img_train, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True,persistent_workers=True)

    return train_loader


def test_data_loader(args):
    mean_vals = [0.485, 0.456, 0.406]
    std_vals = [0.229, 0.224, 0.225]
        
    input_size = int(args.input_size)
    crop_size = int(args.crop_size)

    tsfm_test = transforms.Compose(
        [
            transforms.Resize(crop_size),  
            transforms.ToTensor(),
            transforms.Normalize(mean_vals, std_vals),
        ]
    )

    if args.dataset == 'coco':
        # Assumes standard COCO structure: root_dir/val2017 and root_dir/annotations/instances_val2017.json
        img_dir = os.path.join(args.root_dir, "val2017")
        ann_file = os.path.join(args.root_dir, "annotations", "instances_val2017.json")
        img_test = COCODataset(img_dir, ann_file, transform=tsfm_test, num_classes=args.num_classes)
    else:
        test_list = os.path.join(args.root_dir, "ImageSets/Segmentation/val_cls.txt") # Updated to typically use val_cls.txt for testing/validation
        img_test = VOCDataset(test_list, crop_size, root_dir=args.root_dir, num_classes=args.num_classes, transform=tsfm_test, mode='test')

    test_loader = DataLoader(img_test, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True, persistent_workers=True)

    return test_loader


import os
from torch.utils.data import DataLoader, ConcatDataset
from torchvision import transforms

def all_data_loader(args):
    mean_vals = [0.485, 0.456, 0.406]
    std_vals = [0.229, 0.224, 0.225]
        
    input_size = int(args.input_size)
    crop_size = int(args.crop_size)

    # Standard testing/validation transforms
    tsfm_test = transforms.Compose(
        [
            transforms.Resize(crop_size),  
            transforms.ToTensor(),
            transforms.Normalize(mean_vals, std_vals),
        ]
    )

    if args.dataset == 'coco':
        coco_datasets = []
        splits = ['train2017', 'val2017']
        
        for split in splits:
            img_dir = os.path.join(args.root_dir, split)
            
            # NOTE: The test2017 set does not have public "instances" annotations.
            # Standard COCO uses 'image_info_test2017.json' for the test set. 
            if split == 'test2017':
                ann_file = os.path.join(args.root_dir, "annotations", "image_info_test2017.json")
            else:
                ann_file = os.path.join(args.root_dir, "annotations", f"instances_{split}.json")
            
            # Create a dataset for the current split and add it to our list
            dataset = COCODataset(img_dir, ann_file, transform=tsfm_test, num_classes=args.num_classes)
            coco_datasets.append(dataset)
            
        # Combine all three datasets into one
        img_test = ConcatDataset(coco_datasets)
        
    else:
        test_list = os.path.join(args.root_dir, "ImageSets/Segmentation/val_cls.txt") 
        img_test = VOCDataset(test_list, crop_size, root_dir=args.root_dir, num_classes=args.num_classes, transform=tsfm_test, mode='test')

    # Pass the concatenated dataset (or VOC dataset) to the DataLoader
    test_loader = DataLoader(
        img_test, 
        batch_size=args.batch_size, 
        shuffle=False, 
        num_workers=args.num_workers, 
        pin_memory=True, 
        persistent_workers=True
    )

    return test_loader



class VOCDataset(Dataset):
    def __init__(self, datalist_file, input_size, root_dir, num_classes=20, transform=None, mode='train'):
        self.root_dir = root_dir
        self.mode = mode
        self.datalist_file =  datalist_file
        self.transform = transform
        self.num_classes = num_classes

        self.image_list, self.label_list = self.read_labeled_image_list(self.root_dir, self.datalist_file)
            
        
    def __len__(self):
        return len(self.image_list)

    
    def __getitem__(self, idx):
        img_name =  self.image_list[idx]
        image = Image.open(img_name).convert('RGB')
        
        meta = {"img_name": img_name, "ori_size": image.size}
        
        if self.transform is not None:
            image = self.transform(image)
            
        return image, self.label_list[idx], meta

    
    def read_labeled_image_list(self, data_dir, data_list):
        img_dir = os.path.join(data_dir, "JPEGImages")
        
        with open(data_list, 'r') as f:
            lines = f.readlines()
            
        img_name_list = []
        img_labels = []
        
        for line in lines:
            fields = line.strip().split()
            image = fields[0] + '.jpg'
            
            labels = np.zeros((self.num_classes,), dtype=np.float32)
            for i in range(len(fields)-1):
                index = int(fields[i+1])
                labels[index] = 1.
                
            img_name_list.append(os.path.join(img_dir, image))
            img_labels.append(labels)
            
        return img_name_list, img_labels


class COCODataset(Dataset):
    def __init__(self, img_dir, ann_file, transform=None, num_classes=80):
        self.img_dir = img_dir
        self.transform = transform
        self.num_classes = num_classes
        
        # Initialize COCO api for instance annotations
        self.coco = COCO(ann_file)
        
        # Get all valid image IDs
        self.img_ids = list(self.coco.imgs.keys())
        
        # COCO has 90 category IDs but only 80 valid categories. 
        # We map the non-continuous IDs to 0-79 continuous indices.
        cats = self.coco.loadCats(self.coco.getCatIds())
        self.cat_to_id = {cat['id']: i for i, cat in enumerate(cats)}

    def __len__(self):
        return len(self.img_ids)

    def __getitem__(self, idx):
        img_id = self.img_ids[idx]
        img_info = self.coco.loadImgs(img_id)[0]
        
        # Load Image
        img_path = os.path.join(self.img_dir, img_info['file_name'])
        image = Image.open(img_path).convert('RGB')
        meta = {"img_name": img_path, "ori_size": image.size}
        
        # Create Multi-hot Label Vector
        ann_ids = self.coco.getAnnIds(imgIds=img_id)
        anns = self.coco.loadAnns(ann_ids)
        
        labels = np.zeros((self.num_classes,), dtype=np.float32)
        for ann in anns:
            # We only count labels that map to valid objects (ignoring crowd regions if necessary, though standard for cls is to include them)
            cat_id = ann['category_id']
            continuous_id = self.cat_to_id[cat_id]
            labels[continuous_id] = 1.
            
        # Apply Transforms
        if self.transform is not None:
            image = self.transform(image)
            
        return image, labels, meta