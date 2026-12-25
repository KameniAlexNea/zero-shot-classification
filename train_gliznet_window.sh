#!/bin/bash
# GliZNet + Boundary-Window Reconstruction Training Script
#
# Trains GliZNet jointly with the training-only boundary-window reconstruction
# objective (ModernELECTRA §3.4). The reconstruction head is discarded after
# training, so the inference architecture and cost stay identical to standard
# GliZNet.
#
# Run with: bash train_gliznet_window.sh

# No PYTORCH_CUDA_ALLOC_CONF=expandable_segments: virtual GPUs (e.g. H200-35C)
# reject it with "CUDA driver error: operation not supported".

# Generate timestamp for unique output directory
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")

MODEL_PATH="microsoft/deberta-v3-small"

# Use accelerate launch for DistributedDataParallel (DDP) — HuggingFace-native,
# auto-detects GPUs, and ensures torch.autocast propagates correctly per process.
#
# Boundary-window notes:
# - Every token that is neither padding nor special (text and label words) is
#   reconstructed from only the two boundary states of a window that strictly
#   contains it: width uniform over the feasible widths in [3, 12], boundary
#   states linearly interpolated by the target's relative position, then
#   LayerNorm -> FFN d->4d->d -> tied token embeddings + vocabulary bias.
# - It reuses the hidden states of the classification forward pass (no extra
#   backbone pass) and runs on training steps only: eval loss stays the
#   classification loss.
# - lambda = 0.003 is the paper's weight (tuned against RTD there).
#
# Gradient checkpointing is enabled below and is required on small GPUs.
# DeBERTa-v2's disentangled attention materialises (B, heads, L, L) tensors,
# so batch 16 x 512 exceeds a 6 GiB card without it. With it, peak memory is
# flat in batch/length and dominated by weights + optimizer states.

nohup accelerate launch -m train_gliznet.train \
    \
    `# Model Configuration` \
    --model_name "${MODEL_PATH}" \
    --dropout_rate 0.1 \
    --enrich_labels \
    --save_only_model \
    \
    `# Loss Configuration: focal is the single classification loss; boundary-` \
    `# window reconstruction is the only auxiliary objective` \
    --losses focal \
    --focal_loss_weight 1.0 \
    --focal_gamma 1.85 \
    --scoring_method bilinear \
    \
    `# Boundary-Window Reconstruction (training-only)` \
    --window_enabled \
    --window_loss_weight 0.003 \
    \
    `# Data Configuration` \
    --dataset_path alexneakameni/ZSHOT-HARDSET-v2 \
    --max_labels 20 \
    --shuffle_labels \
    --min_label_length 3 \
    --data_seed 42 \
    --max_extended_ds_size 0 \
    --use_additional_datasets \
    --text_augmentation True \
    --augmentation_config train_gliznet/config/augmentation_config.yaml \
    \
    `# Tokenizer Configuration` \
    --use_fast_tokenizer \
    --model_max_length 512 \
    --lab_cls_token "[LAB]" \
    --max_tokens_per_span 16 \
    --min_text_tokens 5 \
    --min_label_tokens 1 \
    \
    `# Training Arguments` \
    --run_name "gliznet_window_${TIMESTAMP}" \
    --output_dir "results/deberta_v3_small_window_${TIMESTAMP}" \
    --num_train_epochs 2 \
    --per_device_train_batch_size 64 \
    --per_device_eval_batch_size 128 \
    --gradient_accumulation_steps 10 \
    --learning_rate 1e-5 \
    --warmup_steps 500 \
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
    --activation_checkpointing \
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
