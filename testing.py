import os
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from collections import Counter
import pickle
import argparse
from tqdm import tqdm
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

# Import your existing project modules
from models import model_factory
from utils.LoadData import get_dataset
from utils.utils import get_ins_map, get_ins_map_with_point
import chainercv
from chainercv.datasets import VOCInstanceSegmentationDataset
from chainercv.evaluations import eval_detection_voc
from chainercv.utils import bbox_iou
import cv2

np.bool = bool

def parse_eval_args():
    parser = argparse.ArgumentParser(description='BESTIE Evaluation')
    parser.add_argument("--root_dir", type=str, default='', help='Root dir for the project')
    parser.add_argument('--sup', type=str, help='supervision source', choices=["cls", "point"])
    parser.add_argument("--dataset", type=str, default='voc', choices=["voc", "coco"])
    parser.add_argument("--backbone", type=str, default='resnet50', choices=["resnet50", "resnet101", "hrnet34", "hrnet48"])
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

def masks_to_bboxes(mask_batch):
    """
    Converts a batch of masks to ChainerCV bounding boxes (ymin, xmin, ymax, xmax).
    """
    bbox_batch = []
    for masks in mask_batch:
        n_instances = masks.shape[0]
        bboxes = np.zeros((n_instances, 4), dtype=np.float32)
        for i in range(n_instances):
            pos = np.where(masks[i])
            if pos[0].size > 0:
                ymin, xmin = np.min(pos, axis=1)
                ymax, xmax = np.max(pos, axis=1)
                bboxes[i] = [ymin, xmin, ymax, xmax]
        bbox_batch.append(bboxes)
    return bbox_batch

def fast_opencv_save(img_tensor, p_masks, gt_masks, p_labels, gt_labels, map_score, best_map, combined_map, ag_map, ag_best, ag_combined, save_path):
    # 1. Prepare Base Image
    img = img_tensor[0].cpu().numpy().transpose(1, 2, 0)
    img = (img - img.min()) / (img.max() - img.min() + 1e-8)
    img = (img * 255).astype(np.uint8)
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    def draw_masks(base_img, masks, labels):
        canvas = base_img.copy()
        h, w = canvas.shape[:2]
        for i, m in enumerate(masks):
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
            
            # Add class label text near the top of the largest contour
            if labels is not None and i < len(labels) and len(contours) > 0:
                class_id = labels[i]
                largest_contour = max(contours, key=cv2.contourArea)
                x, y, w_box, h_box = cv2.boundingRect(largest_contour)
                
                text = f"Class {class_id}"
                text_pos = (x, max(20, y - 5))
                cv2.putText(canvas, text, text_pos, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
                cv2.putText(canvas, text, text_pos, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                
        return canvas

    gt_side = draw_masks(img, gt_masks, gt_labels)
    pred_side = draw_masks(img, p_masks, p_labels)

    # 2. Add text info
    cv2.putText(gt_side, f"", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.putText(pred_side, "Aware / Agnostic (mAP@50)", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.putText(pred_side, f"All M: {map_score:.1f} / {ag_map:.1f}", (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(pred_side, f"Best : {best_map:.1f} / {ag_best:.1f}", (10, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(pred_side, f"Comb : {combined_map:.1f} / {ag_combined:.1f}", (10, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    # 3. Stack and save
    combined = np.hstack((gt_side, pred_side))
    cv2.imwrite(save_path, combined)

def plot_error_dist(diff_list, title, filename):
    counts = Counter(diff_list)
    x_vals = sorted(list(counts.keys()))
    y_vals = [counts[x] for x in x_vals]
    
    plt.figure(figsize=(8, 5))
    bar_colors = ['#2ca02c' if x == 0 else '#d62728' for x in x_vals]
    bars = plt.bar(x_vals, y_vals, color=bar_colors, edgecolor='black')
    
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, yval + (max(y_vals)*0.01), int(yval), ha='center', va='bottom', fontsize=10)

    plt.title(title, fontsize=14, fontweight='bold')
    plt.xlabel('Difference (Predicted Count - GT Count)', fontsize=12)
    plt.ylabel('Amount of Images', fontsize=12)
    
    if len(x_vals) > 0:
        plt.xticks(range(min(x_vals), max(x_vals) + 1))
        
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    
    legend_elements = [Patch(facecolor='#2ca02c', edgecolor='black', label='Perfect Match (0)'),
                       Patch(facecolor='#d62728', edgecolor='black', label='Error (<0 or >0)')]
    plt.legend(handles=legend_elements, loc='upper right')
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()

def autolabel(rects, ax_obj):
    for rect in rects:
        height = rect.get_height()
        ax_obj.annotate(f'{height:.1f}',
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3), 
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=10)
    
def main():
    args = parse_eval_args()
    print(args)
    device = torch.device(f"cuda:{args.gpu}")

    # 1. Load Model
    model = model_factory(args)
    checkpoint = torch.load(args.resume, map_location=device)
    model.load_state_dict(checkpoint['model'] if 'model' in checkpoint else checkpoint)
    model.to(device).eval()

    # 2. Load Data
    valid_dataset = get_dataset(args, mode='val')
    valid_loader = DataLoader(valid_dataset, batch_size=1, shuffle=False)

    # -------------------------------------------------------------
    # Load GT Class IDs from text file
    # -------------------------------------------------------------
    gt_class_dict = {}
    test_list_path = os.path.join('data', 'test_list.txt')
    try:
        with open(test_list_path, 'r') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split(';')
                if len(parts) == 2:
                    filename = parts[0].strip()
                    class_id = int(parts[1].strip())
                    gt_class_dict[filename] = class_id
    except FileNotFoundError:
        print(f"CRITICAL: Could not find GT class list at {test_list_path}")
        return

    # -------------------------------------------------------------
    # Lists to store the entire dataset for final evaluation
    # -------------------------------------------------------------
    dataset_gt_bboxes, dataset_gt_labels, dataset_gt_labels_ag = [], [], []
    
    dataset_p_bboxes_all, dataset_p_labels_all, dataset_p_scores_all, dataset_p_labels_all_ag = [], [], [], []
    dataset_p_bboxes_best, dataset_p_labels_best, dataset_p_scores_best, dataset_p_labels_best_ag = [], [], [], []
    dataset_p_bboxes_comb, dataset_p_labels_comb, dataset_p_scores_comb, dataset_p_labels_comb_ag = [], [], [], []
    
    diff_all, diff_best, diff_comb = [], [], []

    print("Step 1/4: Running Model Inference & Collecting Results...")
    with torch.no_grad():
        for i, pack in enumerate(tqdm(valid_loader)):
            img = pack[0]
            cls_label = pack[1]
            img_id = pack[3][0] if isinstance(pack[3], (list, tuple)) else pack[3]
            img_id = str(img_id)
            
            t_size = (int(pack[4][0]), int(pack[4][1]))
            out = model(img.to(device), target_shape=t_size)
            
            _, label, mask, score = get_ins_map(out, cls_label, t_size, device, args)
            
            # Load the GT mask
            if 'images' in img_id:
                mask_path = img_id.replace('images', 'SegmentationClass').replace('.jpg', '.png')
            else:
                mask_path = os.path.join(args.root_dir, 'SegmentationClass', img_id.replace('.jpg', '.png'))
                if not mask_path.endswith('.png'):
                    mask_path += '.png'
                    
            m_np = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            if m_np is None:
                raise FileNotFoundError(f"CRITICAL: Could not find GT mask on disk at: {mask_path}")
            
            # Create binary mask for CUB dataset
            m_np = (m_np > 0).astype(bool)
            img_gt_masks = np.expand_dims(m_np, axis=0)
            
            # Extract filename from img_id to look up the exact GT class ID
            base_filename = os.path.basename(img_id)
            if not base_filename.endswith('.jpg'):
                base_filename += '.jpg'
                
            if base_filename in gt_class_dict:
                bird_id = gt_class_dict[base_filename]
            else:
                print(f"Warning: {base_filename} not found in test_list.txt. Defaulting to class 0.")
                bird_id = 0
            
            l_np = np.array([bird_id], dtype=np.int32)
            dummy_l_np = np.zeros_like(l_np)
            gt_bboxes = masks_to_bboxes([img_gt_masks])
            
            dataset_gt_bboxes.append(gt_bboxes[0])
            dataset_gt_labels.append(l_np)
            dataset_gt_labels_ag.append(dummy_l_np)
            
            # ---------------------------------------------------------
            # 1. LOGIC FOR 'ALL' MASKS
            # ---------------------------------------------------------
            p_bboxes = masks_to_bboxes([mask])
            dummy_label = np.zeros_like(label)
            
            dataset_p_bboxes_all.append(p_bboxes[0])
            dataset_p_labels_all.append(label)
            dataset_p_scores_all.append(score)
            dataset_p_labels_all_ag.append(dummy_label)
            diff_all.append(len(mask) - len(img_gt_masks))

            current_map = (eval_detection_voc(p_bboxes, [label], [score], gt_bboxes, [l_np], iou_thresh=0.5)['map'] or 0.0) * 100
            ag_map = (eval_detection_voc(p_bboxes, [dummy_label], [score], gt_bboxes, [dummy_l_np], iou_thresh=0.5)['map'] or 0.0) * 100

            # ---------------------------------------------------------
            # 2. LOGIC FOR 'BEST' MASK
            # ---------------------------------------------------------
            if len(score) > 0:
                best_idx = np.argmax(score)
                best_mask = mask[best_idx:best_idx+1]
                best_label = label[best_idx:best_idx+1]
                best_score = score[best_idx:best_idx+1]
            else:
                best_mask = np.empty((0, img_gt_masks.shape[1], img_gt_masks.shape[2]), dtype=bool)
                best_label = np.array([], dtype=np.int32)
                best_score = np.array([], dtype=np.float32)

            best_p_bboxes = masks_to_bboxes([best_mask])
            dummy_best_label = np.zeros_like(best_label)
            
            dataset_p_bboxes_best.append(best_p_bboxes[0])
            dataset_p_labels_best.append(best_label)
            dataset_p_scores_best.append(best_score)
            dataset_p_labels_best_ag.append(dummy_best_label)
            diff_best.append(len(best_mask) - len(img_gt_masks))

            best_map = (eval_detection_voc(best_p_bboxes, [best_label], [best_score], gt_bboxes, [l_np], iou_thresh=0.5)['map'] or 0.0) * 100
            ag_best = (eval_detection_voc(best_p_bboxes, [dummy_best_label], [best_score], gt_bboxes, [dummy_l_np], iou_thresh=0.5)['map'] or 0.0) * 100

            # ---------------------------------------------------------
            # 3. LOGIC FOR 'COMBINED' MASK
            # ---------------------------------------------------------
            if len(score) > 0:
                combined_mask_2d = np.any(mask, axis=0) 
                combined_mask = np.expand_dims(combined_mask_2d, axis=0)
                combined_label = label[0:1] 
                combined_score = np.array([np.max(score)], dtype=np.float32) 
            else:
                combined_mask = np.empty((0, img_gt_masks.shape[1], img_gt_masks.shape[2]), dtype=bool)
                combined_label = np.array([], dtype=np.int32)
                combined_score = np.array([], dtype=np.float32)

            combined_p_bboxes = masks_to_bboxes([combined_mask])
            dummy_combined_label = np.zeros_like(combined_label)
            
            dataset_p_bboxes_comb.append(combined_p_bboxes[0])
            dataset_p_labels_comb.append(combined_label)
            dataset_p_scores_comb.append(combined_score)
            dataset_p_labels_comb_ag.append(dummy_combined_label)
            diff_comb.append(len(combined_mask) - len(img_gt_masks))

            combined_map = (eval_detection_voc(combined_p_bboxes, [combined_label], [combined_score], gt_bboxes, [l_np], iou_thresh=0.5)['map'] or 0.0) * 100
            ag_combined = (eval_detection_voc(combined_p_bboxes, [dummy_combined_label], [combined_score], gt_bboxes, [dummy_l_np], iou_thresh=0.5)['map'] or 0.0) * 100

            # Generate visualization
            os.makedirs("example_images", exist_ok=True)
            save_path = os.path.join("example_images", f"img_{i:04d}_map_{img_id}.png")
            if i < 250:
                fast_opencv_save(img, mask, img_gt_masks, label, l_np, current_map, best_map, combined_map, ag_map, ag_best, ag_combined, save_path)

    print("\nStep 2/4: Calculating Overall Dataset mAPs (@30, @50, @75)...")
    
    iou_thresholds = [0.3, 0.5, 0.75]
    results_list = []

    for iou in iou_thresholds:
        # All Masks
        res_all = eval_detection_voc(dataset_p_bboxes_all, dataset_p_labels_all, dataset_p_scores_all, dataset_gt_bboxes, dataset_gt_labels, iou_thresh=iou)
        map_all_aw = (res_all['map'] if res_all['map'] is not None else 0.0) * 100
        
        res_all_ag = eval_detection_voc(dataset_p_bboxes_all, dataset_p_labels_all_ag, dataset_p_scores_all, dataset_gt_bboxes, dataset_gt_labels_ag, iou_thresh=iou)
        map_all_ag = (res_all_ag['map'] if res_all_ag['map'] is not None else 0.0) * 100

        # Best Mask
        res_best = eval_detection_voc(dataset_p_bboxes_best, dataset_p_labels_best, dataset_p_scores_best, dataset_gt_bboxes, dataset_gt_labels, iou_thresh=iou)
        map_best_aw = (res_best['map'] if res_best['map'] is not None else 0.0) * 100

        res_best_ag = eval_detection_voc(dataset_p_bboxes_best, dataset_p_labels_best_ag, dataset_p_scores_best, dataset_gt_bboxes, dataset_gt_labels_ag, iou_thresh=iou)
        map_best_ag = (res_best_ag['map'] if res_best_ag['map'] is not None else 0.0) * 100

        # Combined Mask
        res_comb = eval_detection_voc(dataset_p_bboxes_comb, dataset_p_labels_comb, dataset_p_scores_comb, dataset_gt_bboxes, dataset_gt_labels, iou_thresh=iou)
        map_comb_aw = (res_comb['map'] if res_comb['map'] is not None else 0.0) * 100

        res_comb_ag = eval_detection_voc(dataset_p_bboxes_comb, dataset_p_labels_comb_ag, dataset_p_scores_comb, dataset_gt_bboxes, dataset_gt_labels_ag, iou_thresh=iou)
        map_comb_ag = (res_comb_ag['map'] if res_comb_ag['map'] is not None else 0.0) * 100

        results_list.extend([
            {"Method": "All Masks", "Evaluation_Type": "Class-Aware", "IoU": iou, "mAP": map_all_aw},
            {"Method": "All Masks", "Evaluation_Type": "Class-Agnostic", "IoU": iou, "mAP": map_all_ag},
            {"Method": "Best Mask", "Evaluation_Type": "Class-Aware", "IoU": iou, "mAP": map_best_aw},
            {"Method": "Best Mask", "Evaluation_Type": "Class-Agnostic", "IoU": iou, "mAP": map_best_ag},
            {"Method": "Combined Mask", "Evaluation_Type": "Class-Aware", "IoU": iou, "mAP": map_comb_aw},
            {"Method": "Combined Mask", "Evaluation_Type": "Class-Agnostic", "IoU": iou, "mAP": map_comb_ag},
        ])

    # Export to CSV
    results_df = pd.DataFrame(results_list)
    results_df.to_csv("overall_mAP_scores.csv", index=False)
    print("-> Saved 'overall_mAP_scores.csv'")

    # Plot mAP Bar Charts (1x2 layout for Aware and Agnostic)
    labels = ["All Masks", "Best Mask", "Combined Mask"]
    x = np.arange(len(labels))
    width = 0.25

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    for ax_obj, eval_type in zip([ax1, ax2], ["Class-Aware", "Class-Agnostic"]):
        df_sub = results_df[results_df["Evaluation_Type"] == eval_type]
        
        map30 = df_sub[df_sub["IoU"] == 0.3]["mAP"].values
        map50 = df_sub[df_sub["IoU"] == 0.5]["mAP"].values
        map75 = df_sub[df_sub["IoU"] == 0.75]["mAP"].values
        
        r1 = ax_obj.bar(x - width, map30, width, label='mAP@30', color='#1f77b4')
        r2 = ax_obj.bar(x, map50, width, label='mAP@50', color='#ff7f0e')
        r3 = ax_obj.bar(x + width, map75, width, label='mAP@75', color='#2ca02c')
        
        ax_obj.set_ylabel('mAP Score (%)', fontsize=12)
        ax_obj.set_title(f'Overall Dataset mAP ({eval_type})', fontsize=14, fontweight='bold')
        ax_obj.set_xticks(x)
        ax_obj.set_xticklabels(labels, fontsize=12)
        ax_obj.legend()
        ax_obj.set_ylim(0, 105)
        ax_obj.grid(axis='y', linestyle='--', alpha=0.7)
        
        autolabel(r1, ax_obj)
        autolabel(r2, ax_obj)
        autolabel(r3, ax_obj)

    fig.tight_layout()
    plt.savefig('overall_mAP_scores.png')
    plt.close(fig)
    print("-> Saved 'overall_mAP_scores.png'")

    print("\nStep 3/4: Calculating Localization Metrics (Top-1, Top-5, GT-Known)...")
    
    def calculate_wsol_metrics(p_bboxes, p_labels, p_scores, gt_bboxes, gt_labels, iou_thresh=0.5):
        top1_loc, top5_loc, gt_known_loc = 0, 0, 0
        total = len(gt_bboxes)
        
        for i in range(total):
            gt_box = gt_bboxes[i]
            gt_label = gt_labels[i][0] if len(gt_labels[i]) > 0 else -1
            
            p_box = p_bboxes[i]
            p_lbl = p_labels[i]
            p_scr = p_scores[i]
            
            # Determine Top-1 and Top-5 predicted classes based on max instance scores
            cls_scores = {}
            for j in range(len(p_lbl)):
                c = p_lbl[j]
                if c not in cls_scores or p_scr[j] > cls_scores[c]:
                    cls_scores[c] = p_scr[j]
            
            sorted_classes = sorted(cls_scores.keys(), key=lambda k: cls_scores[k], reverse=True)
            top1_classes = sorted_classes[:1]
            top5_classes = sorted_classes[:5]
            
            # Check localization for GT class (IoU >= threshold)
            localized = False
            if len(p_box) > 0 and len(gt_box) > 0:
                ious = bbox_iou(p_box, gt_box)
                if np.max(ious) >= iou_thresh:
                    localized = True
            
            if localized:
                gt_known_loc += 1
                if gt_label in top1_classes:
                    top1_loc += 1
                if gt_label in top5_classes:
                    top5_loc += 1
                    
        return {
            'Top1': (top1_loc / total) * 100 if total > 0 else 0,
            'Top5': (top5_loc / total) * 100 if total > 0 else 0,
            'GT-known': (gt_known_loc / total) * 100 if total > 0 else 0
        }

    # Calculate metrics for each method
    loc_all = calculate_wsol_metrics(dataset_p_bboxes_all, dataset_p_labels_all, dataset_p_scores_all, dataset_gt_bboxes, dataset_gt_labels)
    loc_best = calculate_wsol_metrics(dataset_p_bboxes_best, dataset_p_labels_best, dataset_p_scores_best, dataset_gt_bboxes, dataset_gt_labels)
    loc_comb = calculate_wsol_metrics(dataset_p_bboxes_comb, dataset_p_labels_comb, dataset_p_scores_comb, dataset_gt_bboxes, dataset_gt_labels)

    # Save to CSV
    loc_df = pd.DataFrame({
        "Method": ["All Masks", "Best Mask", "Combined Mask"],
        "Top1": [loc_all['Top1'], loc_best['Top1'], loc_comb['Top1']],
        "Top5": [loc_all['Top5'], loc_best['Top5'], loc_comb['Top5']],
        "GT-known": [loc_all['GT-known'], loc_best['GT-known'], loc_comb['GT-known']]
    })
    loc_df.to_csv("wsol_localization_scores.csv", index=False)
    print("-> Saved 'wsol_localization_scores.csv'")

    # Plot WSOL Bar Chart
    x_loc = np.arange(3)
    width_loc = 0.25
    
    fig2, ax2 = plt.subplots(figsize=(10, 6))
    rects_t1 = ax2.bar(x_loc - width_loc, loc_df['Top1'], width_loc, label='Top-1', color='#1f77b4')
    rects_t5 = ax2.bar(x_loc, loc_df['Top5'], width_loc, label='Top-5', color='#ff7f0e')
    rects_gt = ax2.bar(x_loc + width_loc, loc_df['GT-known'], width_loc, label='GT-known', color='#2ca02c')
    
    ax2.set_ylabel('Accuracy (%)', fontsize=12)
    ax2.set_title('WSOL Localization Accuracy', fontsize=14, fontweight='bold')
    ax2.set_xticks(x_loc)
    ax2.set_xticklabels(loc_df["Method"], fontsize=12)
    ax2.legend()
    ax2.set_ylim(0, 105)
    ax2.grid(axis='y', linestyle='--', alpha=0.7)
    
    autolabel(rects_t1, ax2)
    autolabel(rects_t5, ax2)
    autolabel(rects_gt, ax2)
    
    fig2.tight_layout()
    plt.savefig('wsol_localization_scores.png')
    plt.close(fig2)
    print("-> Saved 'wsol_localization_scores.png'")

    print("\nStep 4/4: Generating Error Distribution Plots...")
    
    plot_error_dist(diff_all, 'Error Distribution: All Masks', 'mask_error_distribution_all.png')
    plot_error_dist(diff_best, 'Error Distribution: Best Mask', 'mask_error_distribution_best.png')
    plot_error_dist(diff_comb, 'Error Distribution: Combined Mask', 'mask_error_distribution_combined.png')
    
    print("-> Saved 'mask_error_distribution' plots for All, Best, and Combined methods.")
    print("Evaluation Complete!")

if __name__ == '__main__':
    main()