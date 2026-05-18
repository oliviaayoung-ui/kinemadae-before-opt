# KinemaDAE_0516

KinemaDAE 의 VAE (ae_training) + Wan I2V DiT (dit_training) 학습 코드.
Wan2.1-I2V-14B + Geoprior dual-branch VAE 위에 block-level alignment loss 로 학습.

## Quick start

```bash
git clone <repo_url>
cd KinemaDAE_0516

# 1. 환경 설치 (conda env + pip-only)
bash setup_env.sh

# 2. 환경 활성화
conda activate kinemadae

# 3. 데이터 + 체크포인트 배치 (아래 섹션 참조)

# 4. 학습 실행
bash ae_training/train_geoprior_dit_align_20blocks_4gpu.sh   # VAE
bash dit_training/train_dit_i2v_decoder_only_freeze88k_134k_nopatchify_gradlog_fresh_8gpu_blocknormmod.sh  # DiT
```

---

## 1. Environment setup (`setup_env.sh`)

Conda env (Python 3.11) 1개 + 모든 패키지는 pip 으로 설치.

**Prerequisites**:
- Linux x86_64
- CUDA 12.4 호환 NVIDIA GPU + driver (A100 권장)
- Conda (miniconda 또는 anaconda)
- Git

**자동 실행**:
```bash
bash setup_env.sh
```

설치 항목 (`requirements.txt` + `external/`):
- PyTorch 2.5.1 + torchvision 0.20.1 + torchaudio 2.5.1 (CUDA 12.4)
- transformers 4.51.3, accelerate 1.13.0, peft 0.13.2, diffusers 0.29.0
- modelscope, sentencepiece, ftfy, datasets, protobuf (DiffSynth deps)
- lpips, wandb, decord, opencv-python, imageio, pandas, numpy …
- DiffSynth-Studio (vendored in `external/DiffSynth-Studio/`)
- dit_feature_extractor (vendored in `external/dit_probing/`)

---

## 2. 데이터 준비

학습 영상 파일 (`.mp4`) 은 어느 곳에든 두면 되고, **그 절대경로를 아래 list 파일 안에 적어두기**. 학습 스크립트는 이 list 들을 읽어서 영상을 로드함.

영상 파일 위치는 자유, list 안의 `video_path` 만 실제 파일과 맞으면 됨.

### 디렉토리 위치 (repo 안에 두기)
```
KinemaDAE_0516/
├── panda70m_train.txt
├── panda70m_eval.txt
└── data/
    ├── panda70m_metadata_captioned.jsonl
    └── preprocessing/results/
        ├── metadata_train_81.jsonl
        └── metadata_eval_81.jsonl
```

---

### 2-1. VAE 학습용 데이터

VAE 학습에는 **2개 파일** 필요:

#### (A) `panda70m_train.txt` / `panda70m_eval.txt` — video path list
한 줄에 영상 파일 절대경로 1개:
```
/path/to/your/data/clip_00000001.mp4
/path/to/your/data/clip_00000002.mp4
/path/to/your/data/clip_00000003.mp4
...
```

#### (B) `data/panda70m_metadata_captioned.jsonl` — caption metadata
한 줄에 JSON 1개, `video_path` + `caption` 필수:
```json
{"video_path": "/path/to/your/data/clip_00000001.mp4", "caption": "A man giving a presentation."}
{"video_path": "/path/to/your/data/clip_00000002.mp4", "caption": "A dog running on the beach."}
...
```

---

### 2-2. DiT 학습용 데이터

DiT 학습에는 **2개 파일** 필요:

#### `data/preprocessing/results/metadata_train_81.jsonl` / `metadata_eval_81.jsonl`
한 줄에 JSON 1개. clip-level 메타 + GPT-4o caption 포함:
```json
{
  "key": "panda70m720p_xxx_00003",
  "video_path": "/path/to/your/data/clip_00000001.mp4",
  "start_frame_idx": 21,
  "end_frame_idx": 188,
  "total_frames": 167,
  "duration": 5.566,
  "avg_fps": 30.0,
  "caption": "A man giving a presentation.",
  "caption_gpt_4o": "The video features a man giving a presentation on stage...",
  "matching_score": 0.476,
  "desirable_filtering": "desirable",
  "video_frames_aesthetics_score": 5.02,
  "video_motion_score": 2.58,
  "video_nsfw_score": 0.0003
}
```
필수 필드: `video_path`, `start_frame_idx`, `end_frame_idx`, `caption_gpt_4o` (또는 `caption`).

---

## 3. Checkpoint 배치

```
KinemaDAE_0516/
└── checkpoints/
    ├── Wan2.1_VAE.pth                            ← Wan baseline VAE
    └── Wan2.1-I2V-14B-480P/                      ← Wan2.1 I2V-14B full ckpt dir
        ├── diffusion_pytorch_model-0000{1..7}-of-00007.safetensors
        ├── models_t5_umt5-xxl-enc-bf16.pth
        ├── models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth
        ├── Wan2.1_VAE.pth
        └── google/umt5-xxl/                       (tokenizer)
```

다운로드:
```bash
huggingface-cli download Wan-AI/Wan2.1-I2V-14B-480P --local-dir checkpoints/Wan2.1-I2V-14B-480P
```

---

## 4. 학습 실행

### VAE — 20-block alignment
```bash
bash ae_training/train_geoprior_dit_align_20blocks_4gpu.sh
```
- 4-GPU torchrun, effective batch 16
- 256×256 × 17 frame, lr 8e-5
- 20-block alignment loss (sum agg, cosine)

### VAE — 40-block alignment variant
```bash
bash ae_training/train_geoprior_dit_align_40blocks_bs1_4gpu.sh
```
- 4-GPU torchrun, bs=1 + grad_accum=4 (effective batch 16)
- All 40 DiT blocks aligned

### DiT I2V
```bash
bash dit_training/train_dit_i2v_decoder_only_freeze88k_134k_nopatchify_gradlog_fresh_8gpu_blocknormmod.sh
```
- 8-GPU accelerate, Wan I2V-14B + LoRA
- 480×832 × 81 frame
- 학습된 VAE checkpoint 를 `--vae_checkpoint` 로 지정

**DiT 학습용 추가 파일** (스크립트 안에서 repo-relative 로 참조):
- `results/decoder_only_freeze88k-lr8.00e-05-bs8-rs256-sr2-fr17/checkpoint-134000.ckpt`
  — VAE 학습 결과물 (DiT 학습의 출발점). 직접 학습하거나 별도 제공받은 ckpt 를 이 경로에 두기. 다른 ckpt 쓰려면 shell script 의 `VAE_CKPT` 줄 수정.
- `scripts/zmain_stats_v2_caption_freeze_88k.json`
  — VAE latent 의 z_main 채널별 mean/std (normalization 용). VAE 학습 후 별도 스크립트로 생성. DiT 학습 입력 latent 의 scale 정규화에 사용.

---

## 5. 구조

```
KinemaDAE_0516/
├── ae_training/                    VAE 학습 코드 + shell
│   ├── train_causalvae_geoprior_dit_align.py
│   ├── train_geoprior_dit_align_20blocks_4gpu.sh       (20-block alignment)
│   ├── train_geoprior_dit_align_40blocks_bs1_4gpu.sh   (40-block alignment)
│   ├── kinemadae.py / kinemadae_geoprior.py            (VAE model)
│   ├── perceptual_loss.py / lpips_local.py / discriminator.py
│   ├── video_dataset.py / video_utils.py / transform.py
│   └── ema_model.py / ddp_sampler.py / distrib_utils.py / taming_download.py
├── dit_training/                   DiT 학습 코드 + shell
│   ├── train_dit.py                                    (entry point)
│   ├── train_dit_i2v_..._blocknormmod.sh
│   ├── kinemadae_video_vae.py                          (VAE wrapper for DiT)
│   └── unified_dataset.py
├── external/
│   ├── DiffSynth-Studio/           ★ vendored (Wan pipeline + custom modifications)
│   └── dit_probing/dit_feature_extractor.py            ★ vendored
├── requirements.txt
├── setup_env.sh
└── README.md
```
