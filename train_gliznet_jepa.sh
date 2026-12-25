#!/bin/bash
# GliZNet + Predictive JEPA Training Script
#
# Trains GliZNet jointly with the training-only JEPA latent prediction branch.
# The predictor and EMA target encoder are discarded after training, so the
# inference architecture and cost stay identical to standard GliZNet.
#
# Run with: bash train_gliznet_jepa.sh

# No PYTORCH_CUDA_ALLOC_CONF=expandable_segments: virtual GPUs (e.g. H200-35C)
# reject it with "CUDA driver error: operation not supported".

# Generate timestamp for unique output directory
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")

# Continue from the best checkpoint of the focal + JEPA run. It has the same model
# weights as final_model, plus the JEPA predictor and EMA encoder, which are restored.
# Use microsoft/deberta-v3-small to train from scratch.
MODEL_PATH="results/deberta_v3_small_jepa_20261225_100519/checkpoint-6000"

# Use accelerate launch for DistributedDataParallel (DDP) — HuggingFace-native,
# auto-detects GPUs, and ensures torch.autocast propagates correctly per process.
#
# JEPA notes:
# - The predictive branch is text-only and never sees candidate labels.
# - I-JEPA / V-JEPA 2.1 on tokens: 4 target blocks (15-20% of the text each)
#   are hidden; the context encoder sees only the visible tokens; a narrow
#   predictor regresses the EMA target encoder's per-token outputs (L1).
# - The EMA target encoder (momentum 0.99925) is updated after each optimizer
#   step via a Trainer callback and stays frozen during backpropagation.
# - Defaults follow the papers; only the enable flag and loss weight are set.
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
    `# Loss Configuration: softmax ranks true labels above false ones, focal` \
    `# calibrates each label; JEPA is the only auxiliary objective` \
    --losses softmax focal \
    --supcon_loss_weight 1.0 \
    --focal_loss_weight 1.0 \
    --focal_gamma 1.85 \
    --scoring_method bilinear \
    \
    `# Predictive JEPA Branch (training-only)` \
    --jepa_enabled \
    --jepa_loss_weight 0.2 \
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
    --run_name "gliznet_jepa_${TIMESTAMP}" \
    --output_dir "results/deberta_v3_small_jepa_${TIMESTAMP}" \
    --num_train_epochs 1 \
    --per_device_train_batch_size 64 \
    --per_device_eval_batch_size 128 \
    --gradient_accumulation_steps 10 \
    --learning_rate 5e-6 \
    --warmup_steps 500 \
    --weight_decay 1e-3 \
    --lr_scheduler_type cosine \
    --max_grad_norm 1.0 \
    \
    `# Evaluation & Checkpointing` \
    --eval_strategy steps \
    --save_strategy steps \
    --eval_steps 250 \
    --save_steps 250 \
    --save_total_limit 3 \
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
    --logging_steps 250 \
    --report_to wandb \
    --remove_unused_columns False \
    \
    &> nohup.out &

echo "Training started in background (PID: $!)"
echo "Monitor progress with: tail -f nohup.out"
