#!/bin/bash
# GliZNet Training Script
# 
# This script trains a GliZNet model using the improved configuration system.
# Run with: bash train_gliznet.sh

# Generate timestamp for unique output directory
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")

MODEL_PATH="microsoft/deberta-v3-small"

# Use accelerate launch for DistributedDataParallel (DDP) — HuggingFace-native,
# auto-detects GPUs, and ensures torch.autocast propagates correctly per process.

# Boundary-window label reconstruction (ModernELECTRA-style, training-only
# decoder head) is enabled by default with the paper's λ = 0.003.
# To disable it: remove `reconstruction` from --losses and set
# --label_reconstruction_weight 0.0.

nohup accelerate launch train_gliznet.py \
    \
    `# Model Configuration` \
    --model_name "${MODEL_PATH}" \
    --dropout_rate 0.1 \
    --enrich_labels \
    --save_only_model \
    \
    `# Loss Configuration (classification + boundary-window reconstruction)` \
    --focal_loss_weight 1.2 \
    --focal_gamma 1.85 \
    --supcon_loss_weight 0.8 \
    --label_repulsion_weight 0.4 \
    --supcon_margin 0.25 \
    --scoring_method bilinear \
    --losses softmax repulsion focal alignment reconstruction \
    --alignment_loss_weight 0.2 \
    --label_reconstruction_weight 0.003 \
    --reconstruction_corruption_rate 0.3 \
    --reconstruction_max_targets 256 \
    --reconstruction_chunk_size 256 \
    \
    `# Data Configuration` \
    --dataset_path alexneakameni/ZSHOT-HARDSET-v2 \
    --max_labels 10 \
    --shuffle_labels \
    --min_label_length 3 \
    --data_seed 42 \
    --max_extended_ds_size 0 \
    --use_additional_datasets \
    --text_augmentation True \
    --augmentation_config gliznet/config/augmentation_config.yaml \
    `# Tokenizer Configuration` \
    --use_fast_tokenizer \
    --model_max_length 512 \
    --lab_cls_token "[LAB]" \
    --max_tokens_per_span 16 \
    --min_text_tokens 5 \
    --min_label_tokens 1 \
    \
    `# Training Arguments` \
    --run_name "gliznet_training_${TIMESTAMP}" \
    --output_dir "results/deberta_v3_small_${TIMESTAMP}" \
    --num_train_epochs 5 \
    --per_device_train_batch_size 16 \
    --per_device_eval_batch_size 16 \
    --gradient_accumulation_steps 2 \
    --learning_rate 1e-5 \
    --warmup_steps 0.05 \
    --weight_decay 1e-3 \
    --lr_scheduler_type cosine \
    --max_grad_norm 1.0 \
    \
    `# Evaluation & Checkpointing` \
    --eval_strategy steps \
    --save_strategy steps \
    --eval_steps 1000 \
    --save_steps 1000 \
    --save_total_limit 10 \
    --load_best_model_at_end \
    --metric_for_best_model loss \
    --early_stopping_patience 3 \
    --eval_on_start \
    --eval_do_concat_batches False \
    \
    `# Performance Optimization` \
    --dataloader_pin_memory \
    --dataloader_num_workers 4 \
    --dataloader_prefetch_factor 1 \
    --eval_use_gather_object \
    --ddp_find_unused_parameters False \
    `# --torch_compile` \
    --bf16 \
    \
    `# Logging & Monitoring` \
    --logging_steps 500 \
    --report_to wandb \
    --remove_unused_columns False \
    \
    &> nohup.out &

echo "Training started in background (PID: $!)"
echo "Monitor progress with: tail -f nohup.out"