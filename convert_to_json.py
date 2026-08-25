import os
import json
import torch
import numpy as np
import argparse
from tqdm import tqdm
from torch.utils.data import DataLoader
import pycocotools.mask as mask_util
import cv2
# Import your existing project modules
from models import model_factory
from utils.LoadData import get_dataset
from utils.utils import get_ins_map

# Kept strictly to retrieve the original string IDs for the JSON export
from chainercv.datasets import VOCInstanceSegmentationDataset

np.bool = bool

def parse_eval_args():
    parser = argparse.ArgumentParser(description='BESTIE JSON Export')
    parser.add_argument("--root_dir", type=str, default='coco_dataset', help='Root dir for the project')
    parser.add_argument('--sup', type=str, help='supervision source', choices=["cls", "point"])
    parser.add_argument("--dataset", type=str, default='coco', choices=["voc", "coco"])
    parser.add_argument("--backbone", type=str, default='resnet50', choices=["resnet50", "resnet101", "hrnet34", "hrnet48"])
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--crop_size", type=int, default=416)
    parser.add_argument("--num_classes", type=int, default=80)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--weight_decay", type=float, default=0)
    parser.add_argument("--train_iter", type=int, default=50000)
    parser.add_argument("--warm_iter", type=int, default=2000, help='warm-up iterations')
    parser.add_argument("--train_epoch", type=int, default=0)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument('--resume', default=None, type=str, help='weight restore')

    parser.add_argument('--save_folder', default='checkpoints/test1', help='Location to save checkpoint models')
    parser.add_argument('--print_freq', default=200, type=int, help='interval of showing training conditions')
    parser.add_argument('--save_freq', default=10000, type=int, help='interval of save checkpoint models')
    parser.add_argument("--cur_iter", type=int, default=0, help='current training interations')
    
    parser.add_argument("--gamma", type=float, default=0.9, help='learning rate decay power')
    parser.add_argument("--pseudo_thresh", type=float, default=0.7, help='threshold for pseudo-label generation')
    parser.add_argument("--refine_thresh", type=float, default=0.3, help='threshold for refined-label generation')
    parser.add_argument("--kernel", type=int, default=41, help='kernel size for point extraction')
    parser.add_argument("--sigma", type=int, default=6, help='sigma of 2D gaussian kernel')
    parser.add_argument("--beta", type=float, default=3.0, help='parameter for center-clustering')
    parser.add_argument("--bn_momentum", type=float, default=0.01)
    parser.add_argument('--refine', type=bool, default=True, help='enable self-refinement.')
    parser.add_argument("--refine_iter", type=int, default=0, help='self-refinement running iteration')
    parser.add_argument("--seg_weight", type=float, default=1.0, help='loss weight for segmantic segmentation map')
    parser.add_argument("--center_weight", type=float, default=200.0, help='loss weight for center map')
    parser.add_argument("--offset_weight", type=float, default=0.01, help='loss weight for offset map')
    
    parser.add_argument('--val_freq', default=1000, type=int, help='interval of model validation')
    parser.add_argument("--val_thresh", type=float, default=0.1, help='threhsold for instance-groupping in validation phase')
    parser.add_argument("--val_kernel", type=int, default=41, help='kernsl size for point extraction in validation phase')
    parser.add_argument('--val_flip', type=bool, default=False, help='enable flip test-time augmentation in vadliation phase')
    parser.add_argument('--val_clean', type=bool, default=False, help='cleaning pseudo-labels using image-level labels')
    parser.add_argument('--val_ignore', type=bool, default=False, help='ignore')
    parser.add_argument('--max_save', type=int, default=1500, help='ignore')
    
    parser.add_argument("--random_seed", type=int, default=1)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--world_size", type=int, default=1)
    return parser.parse_args()

def main():
    args = parse_eval_args()
    print("Initializing with args:", args)
    device = torch.device(f"cuda:{args.gpu}")

    # 1. Load Model
    model = model_factory(args)
    checkpoint = torch.load(args.resume, map_location=device)
    # Using strict=False just in case there are minor prefix mismatches between saved weights and constructed model
    model.load_state_dict(checkpoint['model'] if 'model' in checkpoint else checkpoint, strict=False)
    model.to(device).eval()

    # 2. Load Data
    valid_dataset = get_dataset(args, mode='val')
    valid_loader = DataLoader(valid_dataset, batch_size=1, shuffle=False)
    
    # --- FIX 1: Dynamically grab the image IDs depending on the dataset ---
    if args.dataset == 'voc':
        from chainercv.datasets import VOCInstanceSegmentationDataset
        ins_dataset = VOCInstanceSegmentationDataset(split='val', data_dir=args.root_dir)
        dataset_ids = ins_dataset.ids
    elif args.dataset == 'coco':
        from pycocotools.coco import COCO
        ann_file = os.path.join(args.root_dir, 'annotations', 'instances_val2017.json')
        coco_api = COCO(ann_file)
        dataset_ids = coco_api.getImgIds()
    else:
        raise ValueError(f"Unsupported dataset: {args.dataset}")
    # ----------------------------------------------------------------------

    # 3. Inference & RLE Encoding
    coco_json_results = []
    print("Running Model Inference and Exporting to JSON...")
    
    with torch.no_grad():
        for i, (img, cls_label, _, _, tsize) in enumerate(tqdm(valid_loader)):
            # tsize is the processed/padded size (e.g., 480x640)
            t_size = (int(tsize[0]), int(tsize[1]))
            out = model(img.to(device), target_shape=t_size)
            _, label, mask, score = get_ins_map(out, cls_label, t_size, device, args)

            # --- FIX: Extract exact ID and TRUE original dimensions ---
            if args.dataset == 'voc':
                img_id_str = dataset_ids[i]
                image_id = int("".join(img_id_str.split('_')[-2]))
                true_h, true_w = t_size[0], t_size[1]  # Fallback for VOC
            elif args.dataset == 'coco':
                image_id = dataset_ids[i]
                # Bypass the dataloader entirely and ask COCO for the real dimensions!
                img_info = coco_api.loadImgs(image_id)[0]
                true_h, true_w = img_info['height'], img_info['width']
            # ----------------------------------------------------------
            
            # Iterate through predicted instances for this image
            for j in range(mask.shape[0]):
                m = mask[j].astype(np.uint8)
                
                # --- FIX: Force mask back to the native image resolution ---
                if m.shape[0] != true_h or m.shape[1] != true_w:
                    # Note: cv2.resize takes dimensions as (width, height)
                    m = cv2.resize(m, (true_w, true_h), interpolation=cv2.INTER_NEAREST)
                # -----------------------------------------------------------
                
                m = np.asfortranarray(m)
                rle = mask_util.encode(m)
                rle['counts'] = rle['counts'].decode('utf-8')
                
                coco_json_results.append({
                    "image_id": image_id,
                    "score": float(score[j]),
                    "category_id": int(label[j]) + 1, # +1 for 1-indexed COCO categories
                    "segmentation": {
                        "size": rle["size"],
                        "counts": rle["counts"]
                    }
                })

    # 4. Save the accumulated JSON objects to a file
    output_file = f"BESTIE_{args.dataset.upper()}.json"
    print(f"Saving predictions to {output_file}...")
    with open(output_file, "w") as f:
        json.dump(coco_json_results, f)

    print("Done!")

if __name__ == '__main__':
    main()