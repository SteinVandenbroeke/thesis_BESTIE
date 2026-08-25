import os
import cv2
import torch
import argparse
import numpy as np

# Import your existing project modules
from models import model_factory
from utils.utils import get_ins_map

def parse_args():
    parser = argparse.ArgumentParser(description='BESTIE Single Image Visualization')
    
    # 1. Our Custom Args for this script
    parser.add_argument("--img_name", type=str, required=True, help='File name of the image (e.g., test.jpg)')
    
    # 2. ALL the original args from testing2(1).py to keep model_factory happy
    parser.add_argument("--root_dir", type=str, default='', help='Root dir for the project')
    parser.add_argument('--sup', type=str, default='point', choices=["cls", "point"])
    parser.add_argument("--dataset", type=str, default='voc') 
    parser.add_argument("--backbone", type=str, default='hrnet48', choices=["resnet50", "resnet101", "hrnet34", "hrnet48"])
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--crop_size", type=int, default=416)
    parser.add_argument("--num_classes", type=int, default=20)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--weight_decay", type=float, default=0)
    parser.add_argument("--train_iter", type=int, default=50000)
    parser.add_argument("--warm_iter", type=int, default=2000, help='warm-up iterations')
    parser.add_argument("--train_epoch", type=int, default=0)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument('--resume', default=None, type=str, help='weight restore')
    parser.add_argument('--save_folder', default='checkpoints/test1')
    parser.add_argument('--print_freq', default=200, type=int)
    parser.add_argument('--save_freq', default=10000, type=int)
    parser.add_argument("--cur_iter", type=int, default=0)
    parser.add_argument("--gamma", type=float, default=0.9)
    parser.add_argument("--pseudo_thresh", type=float, default=0.7)
    parser.add_argument("--refine_thresh", type=float, default=0.3)
    parser.add_argument("--kernel", type=int, default=41)
    parser.add_argument("--sigma", type=int, default=6)
    parser.add_argument("--beta", type=float, default=3.0)
    parser.add_argument("--bn_momentum", type=float, default=0.01)
    parser.add_argument('--refine', type=bool, default=True)
    parser.add_argument("--refine_iter", type=int, default=0)
    parser.add_argument("--seg_weight", type=float, default=1.0)
    parser.add_argument("--center_weight", type=float, default=200.0)
    parser.add_argument("--offset_weight", type=float, default=0.01)
    parser.add_argument('--val_freq', default=1000, type=int)
    parser.add_argument("--val_thresh", type=float, default=0.1)
    parser.add_argument("--val_kernel", type=int, default=41)
    parser.add_argument('--val_flip', type=bool, default=False)
    parser.add_argument('--val_clean', type=bool, default=False)
    parser.add_argument('--val_ignore', type=bool, default=False)
    parser.add_argument('--max_save', type=int, default=1500)
    parser.add_argument("--random_seed", type=int, default=1)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--world_size", type=int, default=1)
    
    return parser.parse_args()

def draw_masks(base_img, masks, title):
    """Draws masks over the base image with distinct colors and alpha blending."""
    canvas = base_img.copy()
    h, w = canvas.shape[:2]
    
    if len(masks) == 0:
        cv2.putText(canvas, title, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        return canvas

    for m in masks:
        if m.shape[0] != h or m.shape[1] != w:
            m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
        
        color = [int(c) for c in np.random.randint(0, 255, 3)]
        mask_bool = (m > 0).astype(np.uint8)
        
        contours, _ = cv2.findContours(mask_bool, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(canvas, contours, -1, color, 2)
        
        overlay = canvas.copy()
        cv2.drawContours(overlay, contours, -1, color, -1)
        overlay[mask_bool == 1] = color
        cv2.addWeighted(overlay, 0.3, canvas, 0.7, 0, canvas)
        
    cv2.putText(canvas, title, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.putText(canvas, title, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 1) 
            
    return canvas

def main():
    args = parse_args()
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")

    # 1. Resolve Paths Automatically
    img_path = os.path.join(args.root_dir, 'images', args.img_name)
    if not os.path.exists(img_path):
        # Fallback to standard VOC naming convention if 'images' folder isn't found
        img_path = os.path.join(args.root_dir, 'JPEGImages', args.img_name)
        
    gt_name = args.img_name.replace('.jpg', '.png')
    gt_path = os.path.join(args.root_dir, 'SegmentationClass', gt_name)

    print(f"Loading image from: {img_path}")
    print(f"Loading GT mask from: {gt_path}")

    # 2. Load Model
    model = model_factory(args)
    checkpoint = torch.load(args.resume, map_location=device)
    model.load_state_dict(checkpoint['model'] if 'model' in checkpoint else checkpoint)
    model.to(device).eval()

    # 3. Prepare Input Image
    img_bgr = cv2.imread(img_path)
    if img_bgr is None:
        raise FileNotFoundError(f"CRITICAL: Could not load image at {img_path}")
    
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_tensor = torch.from_numpy(img_rgb.transpose(2, 0, 1)).float().unsqueeze(0)
    img_tensor = img_tensor / 255.0 
    
    # 4. Model Inference
    t_size = (img_rgb.shape[0], img_rgb.shape[1])
    with torch.no_grad():
        out = model(img_tensor.to(device), target_shape=t_size)
        _, label, mask, score = get_ins_map(out, torch.tensor([0]), t_size, device, args)

    # 5. Process the different mask types
    all_masks = mask
    
    if len(score) > 0:
        best_idx = np.argmax(score)
        best_mask = mask[best_idx:best_idx+1]
        
        combined_mask_2d = np.any(mask, axis=0)
        combined_mask = np.expand_dims(combined_mask_2d, axis=0)
    else:
        best_mask = np.empty((0, t_size[0], t_size[1]), dtype=bool)
        combined_mask = np.empty((0, t_size[0], t_size[1]), dtype=bool)

    # 6. Load Ground Truth Mask
    m_np = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)
    if m_np is None:
        raise FileNotFoundError(f"CRITICAL: Could not load GT mask at {gt_path}")
    m_np = (m_np > 0).astype(bool)
    gt_masks = np.expand_dims(m_np, axis=0)

    # 7. Generate Vis
    img_draw = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    
    viz_gt = draw_masks(img_draw, gt_masks, "Ground Truth")
    viz_all = draw_masks(img_draw, all_masks, f"All Masks (Count: {len(all_masks)})")
    viz_best = draw_masks(img_draw, best_mask, "Best Mask")
    viz_comb = draw_masks(img_draw, combined_mask, "Combined Mask")

    # 8. Stack and Save
    final_grid = np.hstack((viz_gt, viz_all, viz_best, viz_comb))

    out_filename = f"viz_grid_{args.img_name}"
    cv2.imwrite(out_filename, final_grid)
    print(f"Successfully saved visualization to {out_filename}")

if __name__ == '__main__':
    main()