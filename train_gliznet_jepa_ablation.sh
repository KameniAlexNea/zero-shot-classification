#!/bin/bash
# Short JEPA ablation: same data subset, seed and classification setup; only the
# predictive branch differs between arms.
#
#   bash train_gliznet_jepa_ablation.sh <baseline|jepa> [train_samples] [epochs]
#
# Every arm evaluates on the ZSHOT-HARDSET-v2 test subset during training and on
# the held-out benchmark (alexneakameni/eval-zero-shot-classification) at the
# end. Compare test_mrr / test_avg_precision / test_roc_auc in the final log.

set -euo pipefail

ARM=${1:?usage: $0 <baseline|jepa> [train_samples] [epochs]}
TRAIN_SAMPLES=${2:-50000}
EPOCHS=${3:-1}
SEED=42

# No expandable_segments: virtual GPUs (e.g. H200-35C) reject it with
# "CUDA driver error: operation not supported".
OUT="results/jepa_ablation/${ARM}_n${TRAIN_SAMPLES}_s${SEED}"
mkdir -p "${OUT}"

case "${ARM}" in
    baseline)
        JEPA_ARGS=()
        ;;
    jepa)
        JEPA_ARGS=(--jepa_enabled --jepa_loss_weight 0.2)
        ;;
    *)
        echo "unknown arm: ${ARM}" >&2
        exit 1
        ;;
esac

python -m train_gliznet.train \
    --model_name microsoft/deberta-v3-small \
    --dropout_rate 0.1 \
    --enrich_labels \
    --save_only_model \
    --focal_loss_weight 1.2 \
    --focal_gamma 1.85 \
    --supcon_loss_weight 0.8 \
    --label_repulsion_weight 0.4 \
    --supcon_margin 0.25 \
    --scoring_method bilinear \
    --losses softmax repulsion focal alignment \
    --alignment_loss_weight 0.2 \
    "${JEPA_ARGS[@]}" \
    --dataset_path alexneakameni/ZSHOT-HARDSET-v2 \
    --max_train_samples "${TRAIN_SAMPLES}" \
    --max_eval_samples 2000 \
    --max_labels 20 \
    --shuffle_labels \
    --min_label_length 3 \
    --data_seed "${SEED}" \
    --seed "${SEED}" \
    --max_extended_ds_size 0 \
    --text_augmentation True \
    --augmentation_config train_gliznet/config/augmentation_config.yaml \
    --use_fast_tokenizer \
    --model_max_length 512 \
    --lab_cls_token "[LAB]" \
    --max_tokens_per_span 16 \
    --min_text_tokens 5 \
    --min_label_tokens 1 \
    --run_name "jepa_ablation_${ARM}_n${TRAIN_SAMPLES}_s${SEED}" \
    --output_dir "${OUT}" \
    --num_train_epochs "${EPOCHS}" \
    --per_device_train_batch_size 16 \
    --per_device_eval_batch_size 32 \
    --gradient_accumulation_steps 2 \
    --learning_rate 1e-5 \
    --warmup_steps 100 \
    --weight_decay 1e-3 \
    --lr_scheduler_type cosine \
    --max_grad_norm 1.0 \
    --eval_strategy steps \
    --eval_steps 500 \
    --save_strategy no \
    --early_stopping_patience 0 \
    --eval_do_concat_batches False \
    --activation_checkpointing \
    --dataloader_pin_memory \
    --dataloader_num_workers 4 \
    --dataloader_prefetch_factor 1 \
    --bf16 \
    --logging_steps 25 \
    --disable_tqdm True \
    --report_to wandb \
    --remove_unused_columns False \
    2>&1 | tee "${OUT}/train.log"
