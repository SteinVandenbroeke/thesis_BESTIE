import os
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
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
from chainercv.evaluations import eval_instance_segmentation_voc
import cv2

np.bool = bool

VOC_CLASSES = (
    'aeroplane', 'bicycle', 'bird', 'boat', 'bottle', 'bus', 'car',
    'cat', 'chair', 'cow', 'diningtable', 'dog', 'horse',
    'motorbike', 'person', 'pottedplant', 'sheep', 'sofa', 'train', 'tvmonitor'
)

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
    #parser.add_argument("--local_rank", type=int, default=int(os.environ["LOCAL_RANK"]))
    return parser.parse_args()

import os
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import argparse
from tqdm import tqdm
from torch.utils.data import DataLoader

# BESTIE imports
from models import model_factory
from utils.LoadData import get_dataset
from utils.utils import get_ins_map

import chainercv
from chainercv.datasets import VOCInstanceSegmentationDataset
from chainercv.evaluations import eval_instance_segmentation_voc
import cv2

def plot_class_specific_results(all_results_df, iou_thresholds):
    """
    Generates a separate plot for every class found in the results.
    """
    # Get list of classes from the first result entry (VOC_CLASSES)
    # VOC_CLASSES is defined globally in your script
    
    os.makedirs("class_plots", exist_ok=True)
    
    for idx, class_name in enumerate(VOC_CLASSES):
        plt.figure(figsize=(15, 6))
        
        colors = ['#1f77b4', '#2ca02c', '#d62728'] # Blue, Green, Red
        
        for i, iou in enumerate(iou_thresholds):
            # Filter data for this specific IoU
            df_iou = all_results_df[all_results_df['IoU_Threshold'] == iou]
            
            # Extract the AP for this specific class index across all occlusion percents
            # Note: We ensure the AP was stored in the dataframe during the run
            class_ap = [res[idx] if not np.isnan(res[idx]) else 0.0 for res in df_iou['class_aps']]
            
            plt.plot(df_iou['mAP'], class_ap, label=f'AP @ IoU {iou}', color=colors[i], marker='o', markersize=3)

        plt.title(f'Performance Analysis: {class_name.upper()}', fontsize=14)
        plt.xlabel('Occlusion Percentage (%)', fontsize=12)
        plt.ylabel('Average Precision (AP)', fontsize=12)
        plt.ylim(0, 1.1)
        plt.legend()
        plt.grid(True, linestyle='--', alpha=0.5)
        
        plt.savefig(f"class_plots/{class_name}_occlusion_impact.png")
        plt.close()

def run_occlusion_analysis_with_classes(p_masks, p_labels, p_scores, gt_masks, gt_labels, occ_scores, iou_thresh):
    """
    Bins the ground truth instances by occlusion levels and returns 
    both mAP and per-class AP for each bin.
    """
    import numpy as np

    # Define bins: (lower_bound, upper_bound]
    bins = [(-0.01, 0.0), (0.0, 0.25), (0.25, 0.50), (0.50, 1.0)]
    bin_labels = ["No Overlap", "Low (0-25%)", "Medium (25-50%)", "High (>50%)"]
    
    bin_results = []

    for (low, high), label in zip(bins, bin_labels):
        filtered_gt_masks = []
        filtered_gt_labels = []
        
        for m, l, o in zip(gt_masks, gt_labels, occ_scores):
            # Select instances where occlusion score falls within the current bin
            keep_indices = np.where((o > low) & (o <= high))[0]
            
            if len(keep_indices) > 0:
                filtered_gt_masks.append(m[keep_indices])
                filtered_gt_labels.append(l[keep_indices])
            else:
                # Maintain list length parity for the evaluator
                filtered_gt_masks.append(np.empty((0, m.shape[1], m.shape[2])))
                filtered_gt_labels.append(np.array([], dtype=int))

        print(f"Evaluating instances with {label} occlusion...")
        
        # Run the evaluation for this specific occlusion bin
        res = eval_instance_segmentation_voc(
            p_masks, p_labels, p_scores,
            filtered_gt_masks, filtered_gt_labels, iou_thresh=iou_thresh
        )
        
        # Store results including the per-class AP array
        bin_results.append({
            "Occlusion_Category": label,
            "mAP": res['map'] if res['map'] is not None else 0.0,
            "class_aps": res['ap']  # Array of APs for each class
        })
        
    return bin_results
    
def run_occlusion_analysis_granular_with_classes(p_masks, p_labels, p_scores, gt_masks, gt_labels, occ_scores, iou_thresh):
    """
    Modified to also return per-class AP.
    """
    bin_results = []
    for i in range(101):
        filtered_gt_masks, filtered_gt_labels = [], []
        for m, l, o in zip(gt_masks, gt_labels, occ_scores):
            keep_indices = np.where(np.round(o * 100) == i)[0]
            if len(keep_indices) > 0:
                filtered_gt_masks.append(m[keep_indices])
                filtered_gt_labels.append(l[keep_indices])
            else:
                filtered_gt_masks.append(np.empty((0, m.shape[1], m.shape[2])))
                filtered_gt_labels.append(np.array([]))

        res = eval_instance_segmentation_voc(
            p_masks, p_labels, p_scores,
            filtered_gt_masks, filtered_gt_labels, iou_thresh=iou_thresh
        )
        
        bin_results.append({
            "Occlusion_Percent": i,
            "mAP": res['map'] if res['map'] is not None else 0.0,
            "class_aps": res['ap'] # This is the array of APs for each of the 20 classes
        })
    return bin_results

def calculate_instance_occlusion(gt_masks):
    all_occ_scores = []
    for masks in gt_masks:
        n = masks.shape[0]
        scores = []
        for i in range(n):
            mask_i = masks[i].astype(bool)
            # Find bounding box of instance i
            pos = np.where(mask_i)
            if pos[0].size == 0: 
                scores.append(0)
                continue
            
            ymin, xmin = np.min(pos, axis=1)
            ymax, xmax = np.max(pos, axis=1)
            
            max_occ = 0
            for j in range(n):
                if i == j: continue
                # How much of instance J is "blocking" the box of instance I?
                mask_j = masks[j].astype(bool)
                overlap = mask_j[ymin:ymax, xmin:xmax].sum()
                area_i = np.sum(mask_i)
                
                occ_ratio = overlap / (overlap + area_i)
                max_occ = max(max_occ, occ_ratio)
            scores.append(max_occ)
        all_occ_scores.append(np.array(scores))
    return all_occ_scores

def run_occlusion_analysis(p_masks, p_labels, p_scores, gt_masks, gt_labels, occ_scores, iou_thresh):
    """
    Bins the ground truth instances by their occlusion levels and runs evaluation.
    """
    # Define bins: (lower_bound, upper_bound)
    bins = [(-0.01, 0.0), (0.0, 0.25), (0.25, 0.50), (0.50, 1.0)]
    bin_labels = ["No Overlap", "Low (0-25%)", "Medium (25-50%)", "High (>50%)"]
    
    bin_results = []

    for (low, high), label in zip(bins, bin_labels):
        filtered_gt_masks = []
        filtered_gt_labels = []
        
        for m, l, o in zip(gt_masks, gt_labels, occ_scores):
            # Select only the instances within the current overlap/occlusion bin
            keep_indices = np.where((o > low) & (o <= high))[0]
            
            if len(keep_indices) > 0:
                filtered_gt_masks.append(m[keep_indices])
                filtered_gt_labels.append(l[keep_indices])
            else:
                # Evaluator expects an entry for every image, even if empty
                filtered_gt_masks.append(np.empty((0, m.shape[1], m.shape[2])))
                filtered_gt_labels.append(np.array([]))

        print(f"Evaluating instances with {label} occlusion...")
        res = eval_instance_segmentation_voc(
            p_masks, p_labels, p_scores,
            filtered_gt_masks, filtered_gt_labels, iou_thresh=iou_thresh
        )
        
        bin_results.append({
            "IoU_Threshold": label,
            "mAP": res['map'] if res['map'] is not None else 0.0
        })
        
    return bin_results

def run_occlusion_analysis_granular(p_masks, p_labels, p_scores, gt_masks, gt_labels, occ_scores, iou_thresh):
    """
    Evaluates instances at every integer occlusion level from 0 to 100.
    """
    bin_results = []

    # Loop through every integer from 0 to 100
    for i in range(101):
        # Convert integer to decimal for comparison (e.g., 25 -> 0.25)
        # We use a small epsilon or specific check to handle float precision
        target_val = i / 100.0
        
        filtered_gt_masks = []
        filtered_gt_labels = []
        
        for m, l, o in zip(gt_masks, gt_labels, occ_scores):
            # If your scores are precisely 0-1, we look for matches at this specific level
            # Use np.isclose if your occlusion scores have floating point noise
            keep_indices = np.where(np.round(o * 100) == i)[0]
            
            if len(keep_indices) > 0:
                filtered_gt_masks.append(m[keep_indices])
                filtered_gt_labels.append(l[keep_indices])
            else:
                filtered_gt_masks.append(np.empty((0, m.shape[1], m.shape[2])))
                filtered_gt_labels.append(np.array([]))

        # Evaluate this specific percentage level
        res = eval_instance_segmentation_voc(
            p_masks, p_labels, p_scores,
            filtered_gt_masks, filtered_gt_labels, iou_thresh=iou_thresh
        )
        
        bin_results.append({
            "Occlusion_Percent": i,
            "mAP": res['map'] if res['map'] is not None else 0.0
        })
        
    return bin_results

def fast_opencv_save(img_tensor, p_masks, gt_masks, occ_label, map_score, save_path):
    """
    Renders the GT and Pred masks side-by-side using OpenCV instead of Matplotlib.
    Approx 10x faster for batch processing.
    """
    # 1. Prepare Base Image
    img = img_tensor[0].cpu().numpy().transpose(1, 2, 0)
    img = (img - img.min()) / (img.max() - img.min() + 1e-8)
    img = (img * 255).astype(np.uint8)
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    def draw_masks(base_img, masks):
        canvas = base_img.copy()
        h, w = canvas.shape[:2]  # Get target dimensions from the image
        
        for i, m in enumerate(masks):
            # Resize mask to match the image dimensions if they differ
            if m.shape[0] != h or m.shape[1] != w:
                m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
            
            color = [int(c) for c in np.random.randint(0, 255, 3)]
            mask_bool = (m > 0).astype(np.uint8)
            
            # Find contours
            contours, _ = cv2.findContours(mask_bool, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(canvas, contours, -1, color, 2)
            
            # Transparent overlay
            overlay = canvas.copy()
            overlay[mask_bool == 1] = color
            cv2.addWeighted(overlay, 0.3, canvas, 0.7, 0, canvas)
        return canvas

    gt_side = draw_masks(img, gt_masks)
    pred_side = draw_masks(img, p_masks)

    # 2. Add text info
    cv2.putText(gt_side, f"Occ: {occ_label}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.putText(pred_side, f"mAP: {map_score:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    # 3. Stack and save
    combined = np.hstack((gt_side, pred_side))
    cv2.imwrite(save_path, combined)

def save_comparison_plots(img_idx, img_tensor, p_masks, p_labels, p_scores, gt_masks, gt_labels, occ_level_label, map_score, base_dir):
    # Convert image tensor to numpy for plotting
    img = img_tensor[0].cpu().numpy().transpose(1, 2, 0)
    
    # Normalization/Clipping
    img = (img - img.min()) / (img.max() - img.min() + 1e-8)

    fig, ax = plt.subplots(1, 2, figsize=(16, 8))
    
    # Use a colormap to get distinct colors
    cmap = plt.get_cmap('tab20') # 'tab20' has 20 distinct colors

    # Plot Ground Truth
    ax[0].imshow(img)
    ax[0].set_title(f"GT (Max Occ: {occ_level_label})")
    for i, (m, l) in enumerate(zip(gt_masks, gt_labels)):
        color = cmap(i % 20) # Cycle through 20 colors
        mask = np.ma.masked_where(m == 0, m)
        # Use a single color for the whole mask by creating a custom colormap on the fly
        ax[0].imshow(mask, alpha=0.5, cmap=plt.cm.colors.ListedColormap([color]))
        
    # Plot Prediction
    ax[1].imshow(img)
    ax[1].set_title(f"Pred (mAP: {map_score:.2f})")
    if len(p_masks) > 0:
        for i, (m, l, s) in enumerate(zip(p_masks, p_labels, p_scores)):
            color = cmap(i % 20)
            mask = np.ma.masked_where(m == 0, m)
            ax[1].imshow(mask, alpha=0.5, cmap=plt.cm.colors.ListedColormap([color]))

    # --- Saving Logic ---
    map_range = "0" if map_score == 0 else f"{int(map_score//10 * 10)}-{int((map_score//10 + 1) * 10)}"
    occ_path = os.path.join(base_dir, "occlusion_based", occ_level_label)
    map_path = os.path.join(base_dir, "mAP_Based", map_range)
    
    for path in [occ_path, map_path]:
        os.makedirs(path, exist_ok=True)
        plt.savefig(os.path.join(path, f"img_{img_idx:04d}.png"), bbox_inches='tight')
    
    plt.close(fig)
    
def main():
    args = parse_eval_args()
    print(args)
    device = torch.device(f"cuda:{args.gpu}")
    base_gen_dir = "generated_validation"

    # 1. Load Model
    model = model_factory(args)
    checkpoint = torch.load(args.resume, map_location=device)
    model.load_state_dict(checkpoint['model'] if 'model' in checkpoint else checkpoint)
    model.to(device).eval()

    # 2. Load Data
    valid_dataset = get_dataset(args, mode='val')
    valid_loader = DataLoader(valid_dataset, batch_size=1, shuffle=False)
    
    ins_dataset = VOCInstanceSegmentationDataset(split='val', data_dir=args.root_dir)
    gt_masks = [ins_dataset.get_example_by_keys(i, (1,))[0] for i in range(len(ins_dataset))]
    gt_labels = [ins_dataset.get_example_by_keys(i, (2,))[0] for i in range(len(ins_dataset))]

    # 3. Inference
    p_masks, p_labels, p_scores = [], [], []
    saved_count = 0
    print("Step 1/3: Running Model Inference and Visualization...")
    with torch.no_grad():
        for i, (img, cls_label, _, _, tsize) in enumerate(tqdm(valid_loader)):
            t_size = (int(tsize[0]), int(tsize[1]))
            out = model(img.to(device), target_shape=t_size)
            _, label, mask, score = get_ins_map(out, cls_label, t_size, device, args)
            
            p_masks.append(mask)
            p_labels.append(label)
            p_scores.append(score)

            # Calculate individual image occlusion for sorting
            # (Re-using logic from your calculate_instance_occlusion for the single image)
            img_gt_masks = gt_masks[i]
            img_occ_scores = calculate_instance_occlusion([img_gt_masks])[0]
            max_occ = np.max(img_occ_scores) if len(img_occ_scores) > 0 else 0
            
            # Determine Occlusion Label
            if max_occ == 0: occ_label = "No Overlap"
            elif max_occ <= 0.25: occ_label = "Low (0-25)"
            elif max_occ <= 0.50: occ_label = "Medium (25-50)"
            else: occ_label = "High (>50)"

            # Calculate per-image mAP (multiplied by 100 for folder naming)
            img_res = eval_instance_segmentation_voc(
                [mask], [label], [score], 
                [gt_masks[i]], [gt_labels[i]], iou_thresh=0.5
            )
            current_map = (img_res['map'] if img_res['map'] is not None else 0.0) * 100
            map_score = current_map
            if map_score <= 10: map_label = "mAP (0-10)"
            elif map_score <= 20: map_label = "mAP (10-20)"
            elif map_score <= 30: map_label = "mAP (20-30)"
            elif map_score <= 40: map_label = "mAP (30-40)"
            elif map_score <= 50: map_label = "mAP (40-50)"
            elif map_score <= 60: map_label = "mAP (50-60)"
            elif map_score <= 70: map_label = "mAP (60-70)"
            elif map_score <= 80: map_label = "mAP (70-80)"
            elif map_score <= 90: map_label = "mAP (80-90)"
            else: map_label = "mAP (>90)"
                
            if saved_count < args.max_save or max_occ > 0.5:
                save_subdir = os.path.join(base_gen_dir, occ_label + "_" + map_label)

                os.makedirs(save_subdir, exist_ok=True)
                save_path = os.path.join(save_subdir, f"img_{i:04d}_map{int(current_map)}.png")
                fast_opencv_save(img, mask, gt_masks[i], occ_label, current_map, save_path)
                if max_occ < 0.5:
                    saved_count += 1

    # 4. Occlusion Analysis
    print("Step 2/3: Calculating GT Occlusion stats...")
    occ_scores = calculate_instance_occlusion(gt_masks)
    flattened_scores = np.concatenate(occ_scores)
    print(f"Max score: {np.max(flattened_scores)}, Mean score: {np.mean(flattened_scores)}")
    print(f"Instances with >0 occlusion: {np.sum(flattened_scores > 0)}")
    print("Step 3/3: Running Binned Evaluation...")
    analysis_results = run_occlusion_analysis(p_masks, p_labels, p_scores, gt_masks, gt_labels, occ_scores, 0.7)
    analysis_results = run_occlusion_analysis(p_masks, p_labels, p_scores, gt_masks, gt_labels, occ_scores, 0.5)
    analysis_results = run_occlusion_analysis(p_masks, p_labels, p_scores, gt_masks, gt_labels, occ_scores, 0.3)

    # 5. Output and Class Plotting
    iou_thresholds = [0.7, 0.5, 0.3]
    all_dfs = []
    
    print("Step 3/3: Running Binned Evaluation and Class Analysis...")
    for iou in iou_thresholds:
        # Use the modified function that captures class_aps
        results = run_occlusion_analysis_with_classes(p_masks, p_labels, p_scores, gt_masks, gt_labels, occ_scores, iou)
        df = pd.DataFrame(results)
        df['IoU_Threshold'] = iou
        all_dfs.append(df)
        
        file_name = f"occlusion_mAP_results_{str(iou).replace('.', '_')}.csv"
        df.to_csv(file_name, index=False)

    # Combine all DataFrames for easier plotting
    master_df = pd.concat(all_dfs)

    # Generate Individual Class Plots
    print("Generating per-class plots in /class_plots...")
    plot_class_specific_results(master_df, iou_thresholds)

    # ... [Keep your existing global mAP bar plot code here] ...
    print("\nDone! All individual class plots saved in the 'class_plots' folder.")
    
    all_results = []
    
    # 2. Run analysis for each threshold
    for iou in iou_thresholds:
        results = run_occlusion_analysis(p_masks, p_labels, p_scores, gt_masks, gt_labels, occ_scores, iou)
        df = pd.DataFrame(results)
        df['IoU_Threshold'] = iou  # Tag the data
        all_results.append(df)
        
        # Save individual CSVs as requested
        file_name = f"occlusion_mAP_results_{str(iou).replace('.', '_')}.csv"
        df.to_csv(file_name, index=False)
        print(f"Results for IoU {iou} saved to {file_name}")
    
    # 3. Prepare data for plotting
    # We assume the Occlusion_Percent bins are the same for all runs
    categories = all_results[0]['mAP'].unique()
    x = np.arange(len(categories))  # Label locations
    width = 1  # Width of the bars
    
    plt.figure(figsize=(18, 7))
    
    # 4. Plotting grouped bars
    # Offset each set of bars by the width
    plt.bar(x - width, all_results[0]['mAP'], width, label='mAP @ IoU 0.7', color='b')
    plt.bar(x,         all_results[1]['mAP'], width, label='mAP @ IoU 0.5', color='g')
    plt.bar(x + width, all_results[2]['mAP'], width, label='mAP @ IoU 0.3', color='r')
    
    # 5. Formatting
    plt.title('mAP vs. Instance Occlusion at Multiple IoU Thresholds', fontsize=14)
    plt.xlabel('Occlusion Percentage (%)', fontsize=12)
    plt.ylabel('mAP', fontsize=12)
    plt.xticks(x, categories) # Set the category names on the x-axis
    plt.legend()
    plt.grid(axis='y', linestyle='--', alpha=0.6)
    
    plt.tight_layout()
    plt.savefig("combined_occlusion_impact_bars.png")
    plt.show()
    
    print("\nDone! Combined bar plot saved as combined_occlusion_impact_bars.png")

if __name__ == '__main__':
    main()