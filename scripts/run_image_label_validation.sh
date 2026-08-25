# Training BESTIE with image-level labels.
# Set your paths

# Validation for BESTIE
ROOT=your_dataset_root_path
SUP=cls
BACKBONE=hrnet48 
CKPT_PATH=pretrained_models/BESTIE_HRNet48_image_label.pt  # Path to your .pt file

# Set TRAIN_ITERS to 1 to avoid ZeroDivisionError
TRAIN_ITERS=1

CUDA_VISIBLE_DEVICES=0 torchrun --standalone --nnodes=1 --nproc_per_node=1 main.py \
--root_dir ${ROOT} \
--resume ${CKPT_PATH} \
--sup ${SUP} \
--batch_size 1 \
--num_workers 4 \
--train_iter ${TRAIN_ITERS} \
--backbone ${BACKBONE} \
--refine False \
--val_freq 1 \
--val_flip True \
--val_ignore False \
--val_clean False \
--random_seed 3407