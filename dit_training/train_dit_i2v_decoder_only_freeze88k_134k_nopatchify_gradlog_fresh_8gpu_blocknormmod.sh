#!/bin/bash
# 8 GPU + block 내 norm/modulation 추가 학습 (LoRA가 못 잡는 부분)
# Diff vs base 8gpu 스크립트: --unfreeze_block_norms_mod 한 줄 추가
# 추가 학습 params: 약 2.6M (전체 14B 대비 0.02%, 메모리 영향 미미)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
KINEMADAE_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$KINEMADAE_ROOT" || exit 1
CKPT_DIR="$KINEMADAE_ROOT/checkpoints/Wan2.1-I2V-14B-480P"
MODEL_PATHS="[
  [\"$CKPT_DIR/diffusion_pytorch_model-00001-of-00007.safetensors\",
   \"$CKPT_DIR/diffusion_pytorch_model-00002-of-00007.safetensors\",
   \"$CKPT_DIR/diffusion_pytorch_model-00003-of-00007.safetensors\",
   \"$CKPT_DIR/diffusion_pytorch_model-00004-of-00007.safetensors\",
   \"$CKPT_DIR/diffusion_pytorch_model-00005-of-00007.safetensors\",
   \"$CKPT_DIR/diffusion_pytorch_model-00006-of-00007.safetensors\",
   \"$CKPT_DIR/diffusion_pytorch_model-00007-of-00007.safetensors\"],
  \"$CKPT_DIR/models_t5_umt5-xxl-enc-bf16.pth\",
  \"$CKPT_DIR/Wan2.1_VAE.pth\",
  \"$CKPT_DIR/models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth\"]"
VAE_CKPT="$KINEMADAE_ROOT/results/decoder_only_freeze88k-lr8.00e-05-bs8-rs256-sr2-fr17/checkpoint-134000.ckpt"
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True accelerate launch \
  --num_processes 8 --num_machines 1 --multi_gpu \
  dit_training/train_dit.py \
  --dataset_base_path "" \
  --dataset_metadata_path data/preprocessing/results/metadata_train_81.jsonl \
  --gpt4o_caption_ratio 0.9 --data_file_keys "video" \
  --height 480 --width 832 --num_frames 81 --dataset_repeat 1 \
  --model_paths "$MODEL_PATHS" \
  --tokenizer_path "$CKPT_DIR/google/umt5-xxl" \
  --learning_rate 1e-4 --num_epochs 1 --max_grad_norm 2.0 \
  --remove_prefix_in_ckpt "pipe.dit." \
  --output_path "results/dit/dit_i2v_decoder_only_freeze88k_134k_nopatchify_gradlog_fresh_8gpu_blocknormmod" \
  --trainable_models "dit" --lora_base_model "dit" \
  --lora_target_modules "q,k,v,o,k_img,v_img,ffn.0,ffn.2" --lora_rank 512 \
  --vae_checkpoint "$VAE_CKPT" \
  --vae_pretrained "$KINEMADAE_ROOT/checkpoints/Wan2.1_VAE.pth" \
  --vae_geoprior --vae_z_dim 32 --vae_prior_z_dim 16 \
  --vae_add_encoder_stages '[{"mode":"downsample3d","num_res_blocks":2,"init":"zero"}]' \
  --vae_add_decoder_before_head_stages '[{"mode":"upsample3d","num_res_blocks":2}]' \
  --vae_no_expand_conv2 --vae_prior_subsample_mode "bilinear" \
  --trainable_scope "patchify_only" --patchify_mask_init "copy4_zero4" \
  --no_load_align_patchify \
  --unfreeze_block_norms_mod \
  --zmain_stats_path scripts/zmain_stats_v2_caption_freeze_88k.json \
  --extra_inputs "input_image" --use_gradient_checkpointing --initialize_model_on_cpu \
  --save_steps 250 --wandb_project "kinemadae-dit" \
  --wandb_run_name "dit_i2v_decoder_only_freeze88k_134k_nopatchify_gradlog_fresh_8gpu_blocknormmod_81f" \
  --eval_steps 250 --no_fvd_eval \
  --eval_metadata data/preprocessing/results/metadata_eval_81.jsonl \
  --eval_n_videos 64 --eval_n_gen 4 --dataset_num_workers 4
