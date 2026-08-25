import cv2
import numpy as np
import torch
import matplotlib.pyplot as plt
import argparse
import os

# Import BESTIE specific modules
from models import model_factory
from utils.utils import get_ins_map

def preprocess_image(image_path, crop_size=416, resize_size=416):
    """Loads and preprocesses an image for the BESTIE model."""
    ori_img = cv2.imread(image_path)
    if ori_img is None:
        raise ValueError(f"Could not load image at {image_path}")

    # Resize and crop identically
    ori_img = cv2.resize(ori_img, (resize_size, resize_size))
    shift = (resize_size - crop_size) // 2
    if shift > 0:
        ori_img_cropped = ori_img[shift:-shift, shift:-shift, :]
    else:
        ori_img_cropped = ori_img

    # Convert to RGB and normalize for PyTorch
    img_rgb = cv2.cvtColor(ori_img_cropped, cv2.COLOR_BGR2RGB)

    # Manual normalization to avoid needing torchvision dependency
    img_tensor = img_rgb.astype(np.float32) / 255.0
    img_tensor = (img_tensor - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])

    # HWC to CHW format
    img_tensor = np.transpose(img_tensor, (2, 0, 1))
    img_tensor = torch.from_numpy(img_tensor).unsqueeze(0).float()  # Add batch dimension

    return img_tensor, ori_img_cropped


def apply_mask_overlay(image, mask):
    """Normalizes a 2D mask, turns it into a heatmap, and blends it with the image."""
    # Convert boolean mask to float to avoid numpy math errors
    mask = mask.astype(np.float32)
    
    mask_min = np.min(mask)
    mask_max = np.max(mask)
    mask_norm = (mask - mask_min) / (mask_max - mask_min + 1e-5)

    mask_resized = cv2.resize(mask_norm, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)

    heatmap = np.uint8(255 * mask_resized)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    
    # Blend only where the mask is active to clearly show instance boundaries
    blended = image.copy()
    mask_idx = mask_resized > 0.1
    blended[mask_idx] = cv2.addWeighted(image, 0.5, heatmap, 0.5, 0)[mask_idx]

    return blended


def visualize(args):
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    
    # 1. Initialize the BESTIE model
    model = model_factory(args)
    
    if os.path.exists(args.checkpoint):
        checkpoint = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(checkpoint['model'] if 'model' in checkpoint else checkpoint)
        print(f"Loaded weights from {args.checkpoint}")
    else:
        print("Warning: No checkpoint found, using random weights for demonstration.")

    model.to(device).eval()

    # 2. Preprocess the image
    img_tensor, ori_img = preprocess_image(args.image_path, args.crop_size, args.crop_size)
    img_tensor = img_tensor.to(device)
    
    t_size = (args.crop_size, args.crop_size)
    
    # Create a dummy label for get_ins_map (assuming 1 image in batch)
    dummy_cls_label = torch.zeros((1, args.num_classes)).to(device)

    # 3. Run Inference
    with torch.no_grad():
        out = model(img_tensor, target_shape=t_size)
        _, label, mask, score = get_ins_map(out, dummy_cls_label, t_size, device, args)

    # 4. Extract outputs and sort by confidence
    num_masks = len(mask)
    if num_masks > 0:
        sorted_indices = np.argsort(score)[::-1]
        mask = mask[sorted_indices]
        score = score[sorted_indices]
        label = label[sorted_indices]

    top_k_actual = min(args.topk, num_masks)

    # 5. Plotting
    fig, axes = plt.subplots(1, args.topk + 2, figsize=(4 * (args.topk + 2), 4))

    # --- Print Ground Truth on Original Image ---
    axes[0].imshow(cv2.cvtColor(ori_img, cv2.COLOR_BGR2RGB))
    axes[0].set_title(f"Original Image\nGT Class: {args.gt_class}")
    axes[0].axis('off')

    # Visualize Combined Mask
    if num_masks > 0:
        combined_mask = np.any(mask, axis=0).astype(float)
    else:
        combined_mask = np.zeros(t_size)

    blended_avg = apply_mask_overlay(ori_img, combined_mask)
    axes[1].imshow(cv2.cvtColor(blended_avg, cv2.COLOR_BGR2RGB))
    axes[1].set_title("Combined Mask\n(All Predictions)")
    axes[1].axis('off')

    # Visualize Individual Predicted Instances
    for i in range(top_k_actual):
        cls_score = score[i]
        class_mask = mask[i]

        # Apply the -1 shift to the predicted class label
        shifted_class_id = int(label[i]) - 1

        blended_class = apply_mask_overlay(ori_img, class_mask)
        axes[i + 2].imshow(cv2.cvtColor(blended_class, cv2.COLOR_BGR2RGB))
        
        # --- Print Predicted Class and Confidence ---
        axes[i + 2].set_title(f"Rank {i + 1}\nPred Class: {shifted_class_id}\nConf: {cls_score:.2f}")
        axes[i + 2].axis('off')

    # Clear empty subplots if predictions < topk
    for i in range(top_k_actual, args.topk):
        axes[i + 2].axis('off')

    plt.tight_layout()
    save_path = "bestie_mask_visualizations.png"
    plt.savefig(save_path, bbox_inches='tight')
    print(f"Visualization saved to {save_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='BESTIE Visualization')
    
    # Image Input & Checkpoint
    parser.add_argument('--image_path', type=str, required=True, help="Path to the test image")
    parser.add_argument('--checkpoint', type=str, default='', help="Path to trained BESTIE weights")
    parser.add_argument('--topk', type=int, default=5, help="Number of top predictions to visualize")
    parser.add_argument('--gt_class', type=str, default='Unknown', help="Ground truth class name or ID to print on the image")
    
    # Standard BESTIE Arguments required for model_factory and get_ins_map
    parser.add_argument('--sup', type=str, default='cls', choices=["cls", "point"])
    parser.add_argument("--backbone", type=str, default='resnet50', choices=["resnet50", "resnet101", "hrnet34", "hrnet48"])
    parser.add_argument("--crop_size", type=int, default=416)
    parser.add_argument("--num_classes", type=int, default=200)
    parser.add_argument("--kernel", type=int, default=41)
    parser.add_argument("--sigma", type=int, default=6)
    parser.add_argument("--beta", type=float, default=3.0)
    parser.add_argument("--val_thresh", type=float, default=0.1)
    parser.add_argument("--val_kernel", type=int, default=41)
    parser.add_argument('--val_flip', type=bool, default=False)
    parser.add_argument('--val_clean', type=bool, default=False)
    parser.add_argument('--val_ignore', type=bool, default=False)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--bn_momentum", type=float, default=0.01)

    args = parser.parse_args()

    visualize(args)