# [Source: DiffSynth-Studio] examples/wanvideo/model_training/train.py
# [Modified - oliviaa] KinemaDAE VAE 통합 및 trainable_scope 지원 추가.
# 모든 수정 사항은 [Modified - oliviaa] 또는 [NEW - oliviaa]로 표시.
import torch, os, argparse, accelerate, warnings, sys, logging, numpy as np
import types
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

# ---------------------------------------------------------------------------
# [NEW - oliviaa] DiffSynth-Studio를 sys.path에 추가하여 import 가능하게 함
# ---------------------------------------------------------------------------
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_KINEMADAE_ROOT = os.path.dirname(_THIS_DIR)
_DIFFSYNTH_ROOT = os.path.join(os.path.dirname(_KINEMADAE_ROOT), "DiffSynth-Studio")

for _p in [_KINEMADAE_ROOT, _THIS_DIR, _DIFFSYNTH_ROOT, os.path.join(_KINEMADAE_ROOT, "eval")]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

# --- DiffSynth imports (원본 train.py와 동일) ---
from unified_dataset import UnifiedDataset  # [Modified - oliviaa] metadata_operator 지원 버전
from diffsynth.core.data.operators import LoadVideo, LoadAudio, ImageCropAndResize, ToAbsolutePath
from diffsynth.pipelines.wan_video import WanVideoPipeline, ModelConfig, WanVideoUnit_NoiseInitializer, WanVideoUnit_ImageEmbedderVAE
from diffsynth.diffusion import *
from diffsynth.diffusion.base_pipeline import PipelineUnit

# [NEW - oliviaa] KinemaDAE VAE loader
from kinemadae_video_vae import load_kinemadae_vae, load_kinemadae_geoprior_vae

# [NEW - oliviaa] FVD eval
# [FIX - oliviaa] Lazy import: cdfvd 미설치 환경에서도 --no_fvd_eval로 학습 가능하도록
# 실제 사용 시점(_run_eval)에서 import. compute_reconstruction_fvd 는 거기서 동적으로 가져옴.

os.environ["TOKENIZERS_PARALLELISM"] = "false"
logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# [Source: DiffSynth-Studio] examples/wanvideo/model_training/train.py (lines 9-111)
# 원본 WanTrainingModule — 변경 없이 그대로 복사.
# KinemaDAEWanTrainingModule이 이 클래스를 상속함.
# ---------------------------------------------------------------------------
class WanTrainingModule(DiffusionTrainingModule):
    def __init__(
        self,
        model_paths=None, model_id_with_origin_paths=None,
        tokenizer_path=None, audio_processor_path=None,
        trainable_models=None,
        lora_base_model=None, lora_target_modules="", lora_rank=32, lora_checkpoint=None,
        preset_lora_path=None, preset_lora_model=None,
        use_gradient_checkpointing=True,
        use_gradient_checkpointing_offload=False,
        extra_inputs=None,
        fp8_models=None,
        offload_models=None,
        device="cpu",
        task="sft",
        max_timestep_boundary=1.0,
        min_timestep_boundary=0.0,
    ):
        super().__init__()
        # Warning
        if not use_gradient_checkpointing:
            warnings.warn("Gradient checkpointing is detected as disabled. To prevent out-of-memory errors, the training framework will forcibly enable gradient checkpointing.")
            use_gradient_checkpointing = True

        # Load models
        model_configs = self.parse_model_configs(model_paths, model_id_with_origin_paths, fp8_models=fp8_models, offload_models=offload_models, device=device)
        tokenizer_config = ModelConfig(model_id="Wan-AI/Wan2.1-T2V-1.3B", origin_file_pattern="google/umt5-xxl/") if tokenizer_path is None else ModelConfig(tokenizer_path)
        audio_processor_config = self.parse_path_or_model_id(audio_processor_path)
        self.pipe = WanVideoPipeline.from_pretrained(torch_dtype=torch.bfloat16, device=device, model_configs=model_configs, tokenizer_config=tokenizer_config, audio_processor_config=audio_processor_config)
        self.pipe = self.split_pipeline_units(task, self.pipe, trainable_models, lora_base_model)

        # Training mode
        self.switch_pipe_to_training_mode(
            self.pipe, trainable_models,
            lora_base_model, lora_target_modules, lora_rank, lora_checkpoint,
            preset_lora_path, preset_lora_model,
            task=task,
        )

        # Store other configs
        self.use_gradient_checkpointing = use_gradient_checkpointing
        self.use_gradient_checkpointing_offload = use_gradient_checkpointing_offload
        self.extra_inputs = extra_inputs.split(",") if extra_inputs is not None else []
        self.fp8_models = fp8_models
        self.task = task
        self.task_to_loss = {
            "sft:data_process": lambda pipe, *args: args,
            "direct_distill:data_process": lambda pipe, *args: args,
            "sft": lambda pipe, inputs_shared, inputs_posi, inputs_nega: FlowMatchSFTLoss(pipe, **inputs_shared, **inputs_posi),
            "sft:train": lambda pipe, inputs_shared, inputs_posi, inputs_nega: FlowMatchSFTLoss(pipe, **inputs_shared, **inputs_posi),
            "direct_distill": lambda pipe, inputs_shared, inputs_posi, inputs_nega: DirectDistillLoss(pipe, **inputs_shared, **inputs_posi),
            "direct_distill:train": lambda pipe, inputs_shared, inputs_posi, inputs_nega: DirectDistillLoss(pipe, **inputs_shared, **inputs_posi),
        }
        self.max_timestep_boundary = max_timestep_boundary
        self.min_timestep_boundary = min_timestep_boundary

    def parse_extra_inputs(self, data, extra_inputs, inputs_shared):
        for extra_input in extra_inputs:
            if extra_input == "input_image":
                inputs_shared["input_image"] = data["video"][0]
            elif extra_input == "end_image":
                inputs_shared["end_image"] = data["video"][-1]
            elif extra_input == "reference_image" or extra_input == "vace_reference_image":
                inputs_shared[extra_input] = data[extra_input][0]
            else:
                inputs_shared[extra_input] = data[extra_input]
        if inputs_shared.get("framewise_decoding", False):
            # WanToDance global model
            inputs_shared["num_frames"] = 4 * (len(data["video"]) - 1) + 1
        return inputs_shared

    def get_pipeline_inputs(self, data):
        inputs_posi = {"prompt": data["prompt"]}
        inputs_nega = {}
        inputs_shared = {
            "input_video": data["video"],
            "height": data["video"][0].size[1],
            "width": data["video"][0].size[0],
            "num_frames": len(data["video"]),
            "cfg_scale": 1,
            "tiled": False,
            "rand_device": self.pipe.device,
            "use_gradient_checkpointing": self.use_gradient_checkpointing,
            "use_gradient_checkpointing_offload": self.use_gradient_checkpointing_offload,
            "cfg_merge": False,
            "vace_scale": 1,
            "max_timestep_boundary": self.max_timestep_boundary,
            "min_timestep_boundary": self.min_timestep_boundary,
        }
        inputs_shared = self.parse_extra_inputs(data, self.extra_inputs, inputs_shared)
        return inputs_shared, inputs_posi, inputs_nega

    def forward(self, data, inputs=None):
        if inputs is None: inputs = self.get_pipeline_inputs(data)
        inputs = self.transfer_data_to_device(inputs, self.pipe.device, self.pipe.torch_dtype)
        for unit in self.pipe.units:
            inputs = self.pipe.unit_runner(unit, self.pipe, *inputs)
        loss = self.task_to_loss[self.task](self.pipe, *inputs)
        return loss


# ---------------------------------------------------------------------------
# [NEW - oliviaa] DA-VAE 채널 분리 SFT Loss
# noise_pred / training_target의 앞 vae_z_dim 채널 = z_main, 나머지 = z_prior
# 총 loss는 표준 FlowMatchSFTLoss와 동일, 채널별 loss를 model에 side-store해서 WandB 로깅에 사용
# ---------------------------------------------------------------------------
def KinemaDAEFlowMatchSFTLoss(pipe, model_ref, vae_z_dim, **inputs):
    """FlowMatchSFTLoss + z_main/z_prior 채널별 loss side-store."""
    max_timestep_boundary = int(inputs.get("max_timestep_boundary", 1) * len(pipe.scheduler.timesteps))
    min_timestep_boundary = int(inputs.get("min_timestep_boundary", 0) * len(pipe.scheduler.timesteps))
    timestep_id = torch.randint(min_timestep_boundary, max_timestep_boundary, (1,))
    timestep = pipe.scheduler.timesteps[timestep_id].to(dtype=pipe.torch_dtype, device=pipe.device)
    noise = torch.randn_like(inputs["input_latents"])
    inputs["latents"] = pipe.scheduler.add_noise(inputs["input_latents"], noise, timestep)
    training_target = pipe.scheduler.training_target(inputs["input_latents"], noise, timestep)
    models = {name: getattr(pipe, name) for name in pipe.in_iteration_models}
    noise_pred = pipe.model_fn(**models, **inputs, timestep=timestep)
    weight = pipe.scheduler.training_weight(timestep)
    loss = torch.nn.functional.mse_loss(noise_pred.float(), training_target.float()) * weight
    # z_main / z_prior 분리 로깅용 (detach — gradient에 영향 없음)
    # model_ref attribute 방식은 accelerator.unwrap_model 참조 불일치로 동작하지 않는 경우가 있어
    # wandb에 직접 commit=False로 기록 (on_step_end의 wandb.log가 commit=True로 확정)
    with torch.no_grad():
        try:
            lz_main  = (torch.nn.functional.mse_loss(
                noise_pred[:, :vae_z_dim].float(), training_target[:, :vae_z_dim].float()) * weight).item()
            lz_prior = (torch.nn.functional.mse_loss(
                noise_pred[:, vae_z_dim:].float(), training_target[:, vae_z_dim:].float()) * weight).item()
            model_ref._last_loss_z_main  = lz_main
            model_ref._last_loss_z_prior = lz_prior
            import wandb as _w
            if _w.run is not None:
                _w.log({"train/loss_z_main": lz_main, "train/loss_z_prior": lz_prior}, commit=False)
        except Exception:
            pass
    return loss


# ---------------------------------------------------------------------------
# [NEW - oliviaa] DA-VAE 듀얼 헤드: z_main(32ch)용과 z_prior(16ch)용을 각각 예측 후 concat
# 논문: Detail-Aligned VAE (arXiv 2603.22125)
# nn.Module로 정의하는 이유: DDP가 파라미터를 제대로 추적하려면 submodule 등록이 필요
# ---------------------------------------------------------------------------
class DaVaeHead(nn.Module):
    def __init__(self, head_main, head_prior):
        super().__init__()
        self.head_main = head_main    # Head(dim→32ch) — final linear zero-init
        self.head_prior = head_prior  # Head(dim→16ch) — pretrained weight copy-init

    def forward(self, x, t_mod):
        out_main  = self.head_main(x, t_mod)   # (B, seq, 32 * patch_prod) = (B, seq, 128)
        out_prior = self.head_prior(x, t_mod)  # (B, seq, 16 * patch_prod) = (B, seq, 64)
        # 단순 cat: [main(128) | prior(64)] → (B, seq, 192)
        # 채널 순서 복원은 _da_vae_unpatchify에서 split 후 각각 rearrange하여 처리
        return torch.cat([out_main, out_prior], dim=-1)


# ---------------------------------------------------------------------------
# [NEW - oliviaa] KinemaDAE용 NoiseInitializer
# 원본: WanVideoUnit_NoiseInitializer (wan_video.py:376-392)를 그대로 복사하되,
# temporal factor 하드코딩(4)을 pipe.vae.temporal_factor로 동적 변경.
# 이유: KinemaDAE VAE는 temporal 8x 압축 (원본 Wan VAE는 4x)
# ---------------------------------------------------------------------------
class KinemaDAENoiseInitializer(PipelineUnit):
    def __init__(self):
        super().__init__(
            input_params=("height", "width", "num_frames", "seed", "rand_device", "vace_reference_image"),
            output_params=("noise",)
        )

    def process(self, pipe: WanVideoPipeline, height, width, num_frames, seed, rand_device, vace_reference_image):
        # [Modified - oliviaa] 원본: length = (num_frames - 1) // 4 + 1
        # 변경: pipe.vae.temporal_factor 사용 (KinemaDAE=8, 원본 Wan=4)
        temporal_factor = getattr(pipe.vae, 'temporal_factor', 4)
        length = (num_frames - 1) // temporal_factor + 1
        if vace_reference_image is not None:
            f = len(vace_reference_image) if isinstance(vace_reference_image, list) else 1
            length += f
        # [Modified - oliviaa] latent_channels: geoprior는 z_dim+prior_z_dim, 일반은 z_dim
        latent_ch = getattr(pipe.vae, 'latent_channels', getattr(pipe.vae, 'z_dim', pipe.vae.model.z_dim))
        shape = (1, latent_ch, length, height // pipe.vae.upsampling_factor, width // pipe.vae.upsampling_factor)
        noise = pipe.generate_noise(shape, seed=seed, rand_device=rand_device)
        if vace_reference_image is not None:
            noise = torch.concat((noise[:, :, -f:], noise[:, :, :-f]), dim=2)
        return {"noise": noise}


# ---------------------------------------------------------------------------
# [NEW - oliviaa] KinemaDAE용 ImageEmbedderVAE
# 원본: WanVideoUnit_ImageEmbedderVAE (wan_video.py:477-508)를 그대로 복사하되,
# 하드코딩된 temporal_factor(4)와 spatial_factor(8)를
# pipe.vae.temporal_factor / pipe.vae.upsampling_factor로 동적 변경.
# ---------------------------------------------------------------------------
class KinemaDAEImageEmbedderVAE(PipelineUnit):
    def __init__(self):
        super().__init__(
            input_params=("input_image", "end_image", "num_frames", "height", "width", "tiled", "tile_size", "tile_stride"),
            output_params=("y",),
            onload_model_names=("vae",)
        )

    def process(self, pipe: WanVideoPipeline, input_image, end_image, num_frames, height, width, tiled, tile_size, tile_stride):
        if input_image is None or not pipe.dit.require_vae_embedding:
            return {}
        pipe.load_models_to_device(self.onload_model_names)
        sf = pipe.vae.upsampling_factor   # GeopriorVAE=16
        tf = getattr(pipe.vae, 'temporal_factor', 4)  # GeopriorVAE=8
        lat_h, lat_w = height // sf, width // sf

        image = pipe.preprocess_image(input_image.resize((width, height))).to(pipe.device)
        if end_image is not None:
            end_image = pipe.preprocess_image(end_image.resize((width, height))).to(pipe.device)
            vae_input = torch.concat([image.transpose(0, 1), torch.zeros(3, num_frames - 2, height, width).to(image.device), end_image.transpose(0, 1)], dim=1)
        else:
            vae_input = torch.concat([image.transpose(0, 1), torch.zeros(3, num_frames - 1, height, width).to(image.device)], dim=1)

        # mask: single 8ch (tf=8), z_cat 해상도에서 직접 생성
        msk = torch.ones(1, num_frames, lat_h, lat_w, device=pipe.device)
        msk[:, 1:] = 0
        if end_image is not None:
            msk[:, -1:] = 1
        msk = torch.concat([torch.repeat_interleave(msk[:, 0:1], repeats=tf, dim=1), msk[:, 1:]], dim=1)
        msk = msk.view(1, msk.shape[1] // tf, tf, lat_h, lat_w)
        msk = msk.transpose(1, 2)[0]  # (8, T_lat, H', W')

        # image: geoprior VAE encode → 48ch (z_main 32 + z_prior 16)
        y_full = pipe.vae.encode([vae_input.to(dtype=pipe.torch_dtype, device=pipe.device)], device=pipe.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)[0]
        y_full = y_full.to(dtype=pipe.torch_dtype, device=pipe.device)

        # y = [mask(8) | image_z_cat(48)] = 56ch
        y = torch.concat([msk, y_full])
        y = y.unsqueeze(0)
        y = y.to(dtype=pipe.torch_dtype, device=pipe.device)
        return {"y": y}


# ---------------------------------------------------------------------------
# [NEW - oliviaa] KinemaDAE 전용 Training Module
# 원본 WanTrainingModule을 상속하여:
# 1) VAE를 KinemaDAEVideoVAE로 교체
# 2) pipeline의 temporal/spatial factor 업데이트
# 3) NoiseInitializer 교체
# 4) trainable_scope에 따른 세밀한 freeze/unfreeze 지원
# ---------------------------------------------------------------------------
class KinemaDAEWanTrainingModule(WanTrainingModule):
    def __init__(
        self,
        vae_checkpoint=None,
        vae_pretrained=None,
        vae_geoprior=False,
        vae_z_dim=32,
        vae_prior_z_dim=16,
        vae_add_encoder_stages=None,
        vae_add_decoder_before_head_stages=None,
        vae_no_expand_conv2=True,
        vae_expand_encoder_head=False,
        vae_prior_subsample_mode="avg_pool",  # 'avg_pool' | 'spatial_avg_temporal_stride'
        trainable_scope="full",
        patchify_mask_init="zero",
        no_load_align_patchify=False,
        zmain_stats_path=None,
        zprior_norm=True,
        unfreeze_block_norms_mod=False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        # [NEW - oliviaa] LoRA가 못 잡는 block 내부 norm/modulation 추가 학습 옵션
        self._unfreeze_block_norms_mod = unfreeze_block_norms_mod

        self._no_load_align_patchify = no_load_align_patchify

        # [NEW - oliviaa] DA-VAE geoprior: z_main/z_prior 채널 분리 loss 로깅
        self._last_loss_z_main  = None
        self._last_loss_z_prior = None
        if vae_geoprior:
            _z_dim = vae_z_dim
            _self  = self
            self.task_to_loss["sft"] = \
                lambda pipe, inputs_shared, inputs_posi, inputs_nega: \
                    KinemaDAEFlowMatchSFTLoss(pipe, _self, _z_dim, **inputs_shared, **inputs_posi)
            self.task_to_loss["sft:train"] = self.task_to_loss["sft"]
            log.info(f"[KinemaDAE] DA-VAE split loss 활성화 (z_main={vae_z_dim}ch / z_prior={vae_prior_z_dim}ch)")

        # (A) VAE 교체 — DiffSynth가 로드한 원본 WanVideoVAE를 KinemaDAE VAE로 교체
        if vae_checkpoint is not None:
            if vae_geoprior:
                log.info(f"[KinemaDAE] Replacing VAE with KinemaDAE Geoprior checkpoint: {vae_checkpoint}")
                self.pipe.vae = load_kinemadae_geoprior_vae(
                    checkpoint_path=vae_checkpoint,
                    pretrained_path=vae_pretrained,
                    z_dim=vae_z_dim,
                    prior_z_dim=vae_prior_z_dim,
                    add_encoder_stages=vae_add_encoder_stages,
                    add_decoder_before_head_stages=vae_add_decoder_before_head_stages,
                    no_expand_conv2=vae_no_expand_conv2,
                    expand_encoder_head=vae_expand_encoder_head,
                    device="cpu",
                    dtype=torch.float32,
                    zmain_stats_path=zmain_stats_path,
                    zprior_norm=zprior_norm,
                )
            else:
                log.info(f"[KinemaDAE] Replacing VAE with KinemaDAE checkpoint: {vae_checkpoint}")
                self.pipe.vae = load_kinemadae_vae(
                    checkpoint_path=vae_checkpoint,
                    pretrained_path=vae_pretrained,
                    device="cpu",
                    dtype=torch.float32,
                )
            # VAE 완전 freeze (DiT 학습 중 VAE는 고정)
            self.pipe.vae.requires_grad_(False)
            self.pipe.vae.eval()
            # [NEW - oliviaa] prior subsample mode override (DiT 학습 시 GT/image 일관성 실험용)
            if vae_geoprior and hasattr(self.pipe.vae.model, 'subsample_mode'):
                self.pipe.vae.model.subsample_mode = vae_prior_subsample_mode
            self.pipe.height_division_factor = self.pipe.vae.upsampling_factor * 2
            self.pipe.width_division_factor = self.pipe.vae.upsampling_factor * 2
            self.pipe.time_division_factor = self.pipe.vae.temporal_factor
            self.pipe.time_division_remainder = 1
            log.info(f"[KinemaDAE] VAE replaced+frozen. spatial={self.pipe.vae.upsampling_factor}x, "
                     f"temporal={self.pipe.vae.temporal_factor}x, "
                     f"latent_channels={self.pipe.vae.latent_channels}, "
                     f"prior_subsample_mode={getattr(self.pipe.vae.model, 'subsample_mode', 'N/A')}")

        # (B) NoiseInitializer / ImageEmbedderVAE를 KinemaDAE 버전으로 교체
        for i, unit in enumerate(self.pipe.units):
            if isinstance(unit, WanVideoUnit_NoiseInitializer):
                self.pipe.units[i] = KinemaDAENoiseInitializer()
                log.info(f"[KinemaDAE] Replaced NoiseInitializer at units[{i}]")
            elif isinstance(unit, WanVideoUnit_ImageEmbedderVAE):
                self.pipe.units[i] = KinemaDAEImageEmbedderVAE()
                log.info(f"[KinemaDAE] Replaced ImageEmbedderVAE at units[{i}]")

        # (C) DA-VAE 듀얼 patch embedding 설정 (geoprior 전용)
        # 논문: Detail-Aligned VAE (arXiv 2603.22125)
        # z_prior(16ch) → copy-init: 초기에 pretrained Wan 동작 보존
        # z_main(32ch)  → zero-init: 초기 기여 0, 학습하며 활성화
        # I2V (has_image_input=True) 지원:
        #   원본 patch_embedding in_dim = 36 = 16(noisy) + 4(mask) + 16(image)
        #   DA-VAE 후: [noisy_main32|noisy_prior16|mask_main8|mask_prior4|image_main32|image_prior16] = 108ch
        #   pe_prior       copy from orig pe[:, 0:16, ...]  (noisy 경로)
        #   pe_mask_prior  copy from orig pe[:, 16:20, ...] (mask 경로)
        #   pe_image_prior copy from orig pe[:, 20:36, ...] (image 경로)
        if vae_geoprior and vae_checkpoint is not None:
            from diffsynth.models.wan_video_dit import Head as WanHead
            dit = self.pipe.dit
            dim = dit.dim
            patch_size = dit.patch_size
            eps = dit.head.norm.eps
            _dev   = next(dit.parameters()).device
            _dtype = next(dit.parameters()).dtype
            _has_image = getattr(dit, 'has_image_input', False)
            _main_ch  = vae_z_dim       # 32
            _prior_ch = vae_prior_z_dim  # 16
            _mask_ch  = 8  # tf=8 for geoprior VAE

            # 원본 patch_embedding weights 저장 (아래에서 교체되기 전)
            _orig_pe_w = dit.patch_embedding.weight.data.clone()
            _orig_pe_b = dit.patch_embedding.bias.data.clone()
            # orig layout: [:, 0:16]=noisy, [:, 16:20]=mask(4ch), [:, 20:36]=image

            # --- Single Conv3d patchify ---
            # 104ch = noisy_z_prior(16) + noisy_z_main(32) + mask(8) + image_z_prior(16) + image_z_main(32)
            _patchify_in_ch = (_main_ch + _prior_ch) * 2 + _mask_ch  # 104
            if not _has_image:
                _patchify_in_ch = _main_ch + _prior_ch  # T2V: 48ch (noisy only)
            pe = nn.Conv3d(_patchify_in_ch, dim, kernel_size=patch_size, stride=patch_size)
            with torch.no_grad():
                pe.weight.zero_()
                pe.bias.copy_(_orig_pe_b)
                if _has_image:
                    # 입력 순서: [z_main(32) | z_prior(16) | mask(8) | image_z_main(32) | image_z_prior(16)]
                    # noisy_z_main (0:32) ← zero
                    # noisy_z_prior (32:48) ← pretrained noisy (0:16)
                    pe.weight[:, 32:48] = _orig_pe_w[:, 0:16]
                    # mask (48:56) ← config
                    if patchify_mask_init == 'copy4_zero4':
                        pe.weight[:, 48:52] = _orig_pe_w[:, 16:20]
                    elif patchify_mask_init == 'copy4_half4':
                        pe.weight[:, 48:52] = _orig_pe_w[:, 16:20] * 0.5
                        pe.weight[:, 52:56] = _orig_pe_w[:, 16:20] * 0.5
                    # image_z_main (56:88) ← zero
                    # image_z_prior (88:104) ← pretrained image (20:36)
                    pe.weight[:, 88:104] = _orig_pe_w[:, 20:36]
                else:
                    # T2V: [z_main(32) | z_prior(16)]
                    # noisy_z_main (0:32) ← zero
                    # noisy_z_prior (32:48) ← pretrained
                    pe.weight[:, 32:48] = _orig_pe_w[:, 0:16]
            dit.patch_embedding = pe.to(device=_dev, dtype=_dtype)

            # alignment checkpoint에서 student_patchify weights 로드 (있으면 init 덮어씀)
            if vae_checkpoint is not None and not getattr(self, '_no_load_align_patchify', False):
                _align_ckpt = torch.load(vae_checkpoint, map_location='cpu', weights_only=False)
                if 'state_dict' in _align_ckpt and 'student_patchify' in _align_ckpt['state_dict']:
                    _stu_sd = _align_ckpt['state_dict']['student_patchify']
                    if _stu_sd['weight'].shape == dit.patch_embedding.weight.shape:
                        dit.patch_embedding.load_state_dict(_stu_sd)
                        log.info(f"[KinemaDAE] Loaded student_patchify from alignment checkpoint → dit.patch_embedding")
                    else:
                        log.warning(f"[KinemaDAE] student_patchify shape mismatch: "
                                    f"{_stu_sd['weight'].shape} vs {dit.patch_embedding.weight.shape}, skipping")
                del _align_ckpt
            elif getattr(self, '_no_load_align_patchify', False):
                log.info(f"[KinemaDAE] Skipping student_patchify load (--no_load_align_patchify), using zero/copy init")

            # [FIX - oliviaa] LoRA checkpoint에 patch_embedding이 포함되어 있으면
            # 위에서 zero/copy init한 것을 다시 덮어씀 (resume 시 학습된 patchify 복원)
            if kwargs.get('lora_checkpoint') is not None:
                from safetensors.torch import load_file as _load_sf
                _lora_sd = _load_sf(kwargs['lora_checkpoint'])
                _pe_keys = {k: v for k, v in _lora_sd.items() if 'patch_embedding' in k}
                if _pe_keys:
                    dit.patch_embedding.load_state_dict(
                        {k.replace('patch_embedding.', ''): v for k, v in _pe_keys.items()})
                    log.info(f"[KinemaDAE] patch_embedding restored from lora_checkpoint ({len(_pe_keys)} keys)")

            # --- Head (unpatchify): DaVaeHead ---
            head_prior = WanHead(dim, 16, patch_size, eps)
            head_prior.norm.load_state_dict(dit.head.norm.state_dict())
            head_prior.head.weight.data.copy_(dit.head.head.weight.data)
            head_prior.head.bias.data.copy_(dit.head.head.bias.data)
            head_prior.modulation.data.copy_(dit.head.modulation.data)

            head_main = WanHead(dim, 32, patch_size, eps)
            head_main.norm.load_state_dict(dit.head.norm.state_dict())
            head_main.modulation.data.copy_(dit.head.modulation.data)
            nn.init.zeros_(head_main.head.weight)
            nn.init.zeros_(head_main.head.bias)

            dit.head = DaVaeHead(head_main, head_prior).to(device=_dev, dtype=_dtype)

            # --- Patchify monkey-patch: single Conv3d 통과 ---
            def _da_vae_patchify(self, x, control_camera_latents_input=None, enable_wantodance_global=False):
                x = self.patch_embedding(x)
                if self.control_adapter is not None and control_camera_latents_input is not None:
                    y_camera = self.control_adapter(control_camera_latents_input)
                    x = [u + v for u, v in zip(x, y_camera)]
                    x = x[0].unsqueeze(0)
                return x
            dit.patchify = types.MethodType(_da_vae_patchify, dit)

            # --- Unpatchify monkey-patch: head 출력 [main(128)|prior(64)] 분리 → (B, 48, f, H, W) ---
            _main_flat  = _main_ch  * int(patch_size[0]) * int(patch_size[1]) * int(patch_size[2])  # 32*4=128
            _prior_flat = _prior_ch * int(patch_size[0]) * int(patch_size[1]) * int(patch_size[2])  # 16*4=64
            _px, _py, _pz = int(patch_size[0]), int(patch_size[1]), int(patch_size[2])
            def _da_vae_unpatchify(self, x, grid_size):
                x_main  = x[..., :_main_flat]
                x_prior = x[..., _main_flat:]
                f, h, w = grid_size
                out_main  = rearrange(x_main,  'b (f h w) (x y z c) -> b c (f x) (h y) (w z)',
                                      f=f, h=h, w=w, x=_px, y=_py, z=_pz)
                out_prior = rearrange(x_prior, 'b (f h w) (x y z c) -> b c (f x) (h y) (w z)',
                                      f=f, h=h, w=w, x=_px, y=_py, z=_pz)
                return torch.cat([out_main, out_prior], dim=1)
            dit.unpatchify = types.MethodType(_da_vae_unpatchify, dit)

            log.info(f"[KinemaDAE] DA-VAE single patchify: Conv3d({_patchify_in_ch}→{dim}), "
                     f"mask_init={patchify_mask_init}, "
                     f"head: main→{_main_ch}ch(zero-init), prior→{_prior_ch}ch(copy-init)")

        # (D) trainable_scope에 따른 freeze/unfreeze
        self._apply_trainable_scope(trainable_scope)

    def _apply_trainable_scope(self, trainable_scope):
        """trainable_scope에 따라 DiT 모듈을 세밀하게 freeze/unfreeze."""
        if self.pipe.dit is None:
            return
        if trainable_scope in ("full", "lora"):
            log.info(f"[KinemaDAE] trainable_scope={trainable_scope}")
            return

        # dit 전체 freeze 후 지정 모듈만 unfreeze
        self.pipe.dit.requires_grad_(False)

        if trainable_scope == "patchify_only":
            # DA-VAE: patch_embedding_prior도 포함 (geoprior 적용 시 자동 추가)
            # I2V: patch_embedding_image_main, patch_embedding_image_prior 추가
            modules_to_unfreeze = ["patch_embedding", "patch_embedding_prior", "head"]
            for _i2v_pe in ["patch_embedding_image_main", "patch_embedding_image_prior",
                            "patch_embedding_mask_main", "patch_embedding_mask_prior"]:
                if hasattr(self.pipe.dit, _i2v_pe):
                    modules_to_unfreeze.append(_i2v_pe)
        else:
            modules_to_unfreeze = [m.strip() for m in trainable_scope.split(",")]

        unfrozen_params = 0
        for module_name in modules_to_unfreeze:
            parts = module_name.split(".")
            mod = self.pipe.dit
            try:
                for part in parts:
                    mod = mod[int(part)] if part.isdigit() else getattr(mod, part)
                mod.requires_grad_(True)
                mod.train()
                n = sum(p.numel() for p in mod.parameters() if p.requires_grad)
                unfrozen_params += n
                log.info(f"[KinemaDAE] Unfrozen: dit.{module_name} ({n:,} params)")
            except (AttributeError, IndexError, TypeError):
                log.warning(f"[KinemaDAE] WARNING: dit.{module_name} not found, skipping")

        # [Modified - oliviaa] LoRA + patchify_only 함께 쓸 때:
        # dit.requires_grad_(False)가 LoRA A/B 파라미터도 덮어써버리므로 복원
        lora_restored = 0
        for n, p in self.pipe.dit.named_parameters():
            if "lora_" in n:
                p.requires_grad = True
                lora_restored += p.numel()
        if lora_restored:
            log.info(f"[KinemaDAE] Restored LoRA params: {lora_restored:,}")

        # [NEW - oliviaa] LoRA가 못 잡는 block 내부 norm + modulation 추가 unfreeze
        # - block.modulation: timestep modulation baseline (block당 30K)
        # - block.norm3: cross-attn 입력 LayerNorm (affine, block당 10K)
        # - self_attn.norm_q/norm_k: Q/K RMSNorm (block당 10K)
        # - cross_attn.norm_q/norm_k/norm_k_img: Q/K/K_img RMSNorm (block당 15K)
        # 총 ~65K × num_blocks ≈ 2-3M params (전체 14B 대비 0.02%)
        block_norms_mod_params = 0
        if getattr(self, '_unfreeze_block_norms_mod', False):
            if hasattr(self.pipe.dit, 'blocks'):
                for blk in self.pipe.dit.blocks:
                    # block-level
                    if hasattr(blk, 'modulation'):
                        blk.modulation.requires_grad = True
                        block_norms_mod_params += blk.modulation.numel()
                    if hasattr(blk, 'norm3'):
                        for p in blk.norm3.parameters():
                            p.requires_grad = True
                            block_norms_mod_params += p.numel()
                    # self_attn norms
                    if hasattr(blk, 'self_attn'):
                        for nm in ['norm_q', 'norm_k']:
                            if hasattr(blk.self_attn, nm):
                                for p in getattr(blk.self_attn, nm).parameters():
                                    p.requires_grad = True
                                    block_norms_mod_params += p.numel()
                    # cross_attn norms
                    if hasattr(blk, 'cross_attn'):
                        for nm in ['norm_q', 'norm_k', 'norm_k_img']:
                            if hasattr(blk.cross_attn, nm):
                                for p in getattr(blk.cross_attn, nm).parameters():
                                    p.requires_grad = True
                                    block_norms_mod_params += p.numel()
                log.info(f"[KinemaDAE] Unfrozen block norms + modulation: {block_norms_mod_params:,} params")

        total_params = sum(p.numel() for p in self.pipe.dit.parameters())
        log.info(f"[KinemaDAE] trainable_scope={trainable_scope}: "
                 f"{unfrozen_params + lora_restored + block_norms_mod_params:,}/{total_params:,} params trainable")

    # [NEW - oliviaa] forward: T5/CLIP CPU offload
    # 각 unit 실행 후, 이후 남은 units 중 아무도 해당 모델을 안 쓰면 CPU로 이동
    # → VAE encoding 시 ~6GB 확보
    def forward(self, data, inputs=None):
        _t5   = getattr(self.pipe, 'text_encoder', None)
        _clip = getattr(self.pipe, 'image_encoder', None)
        _dev  = self.pipe.device
        # 이전 스텝에서 CPU로 옮겨진 경우 GPU로 복원
        if _t5   is not None: _t5.to(_dev)
        if _clip is not None: _clip.to(_dev)

        if inputs is None:
            inputs = self.get_pipeline_inputs(data)
        inputs = self.transfer_data_to_device(inputs, _dev, self.pipe.torch_dtype)

        units = list(self.pipe.units)
        _t5_freed   = (_t5   is None)
        _clip_freed = (_clip is None)
        for i, unit in enumerate(units):
            inputs = self.pipe.unit_runner(unit, self.pipe, *inputs)
            # 이 unit 실행 후, 나머지 units에서 더 이상 필요 없으면 offload
            remaining_needs = set()
            for u in units[i+1:]:
                for n in (getattr(u, 'onload_model_names', None) or ()):
                    remaining_needs.add(n)
            if not _t5_freed and 'text_encoder' not in remaining_needs:
                _t5.to('cpu')
                torch.cuda.empty_cache()
                _t5_freed = True
            if not _clip_freed and 'image_encoder' not in remaining_needs:
                _clip.to('cpu')
                torch.cuda.empty_cache()
                _clip_freed = True

        loss = self.task_to_loss[self.task](self.pipe, *inputs)
        return loss

    # [Modified - oliviaa] parse_extra_inputs — WanToDance framewise 처리 시
    # 원본 하드코딩 4를 temporal_factor로 변경
    def parse_extra_inputs(self, data, extra_inputs, inputs_shared):
        for extra_input in extra_inputs:
            if extra_input == "input_image":
                inputs_shared["input_image"] = data["video"][0]
            elif extra_input == "end_image":
                inputs_shared["end_image"] = data["video"][-1]
            elif extra_input == "reference_image" or extra_input == "vace_reference_image":
                inputs_shared[extra_input] = data[extra_input][0]
            else:
                inputs_shared[extra_input] = data[extra_input]
        if inputs_shared.get("framewise_decoding", False):
            # [Modified - oliviaa] 원본: 4 * (len(data["video"]) - 1) + 1
            tf = getattr(self.pipe.vae, 'temporal_factor', 4)
            inputs_shared["num_frames"] = tf * (len(data["video"]) - 1) + 1
        return inputs_shared


# ---------------------------------------------------------------------------
# [Modified - oliviaa] argparse — 원본 wan_parser()에 KinemaDAE 인자 추가
# ---------------------------------------------------------------------------
def kinemadae_wan_parser():
    parser = argparse.ArgumentParser(description="KinemaDAE DiT training (based on DiffSynth-Studio).")
    parser = add_general_config(parser)
    parser = add_video_size_config(parser)
    # --- 원본 DiffSynth 인자 (train.py에서 그대로) ---
    parser.add_argument("--tokenizer_path", type=str, default=None, help="Path to tokenizer.")
    parser.add_argument("--audio_processor_path", type=str, default=None, help="Path to the audio processor.")
    parser.add_argument("--max_timestep_boundary", type=float, default=1.0, help="Max timestep boundary.")
    parser.add_argument("--min_timestep_boundary", type=float, default=0.0, help="Min timestep boundary.")
    parser.add_argument("--initialize_model_on_cpu", default=False, action="store_true", help="Whether to initialize models on CPU.")
    parser.add_argument("--framewise_decoding", default=False, action="store_true", help="Enable for WanToDance global model.")
    # --- [NEW - oliviaa] KinemaDAE 전용 인자 ---
    parser.add_argument("--vae_checkpoint", type=str, default=None,
                        help="Path to KinemaDAE VAE .ckpt file (e.g. checkpoint-17000.ckpt).")
    parser.add_argument("--vae_pretrained", type=str, default=None,
                        help="Path to original Wan2.1_VAE.pth (base weights before KinemaDAE ckpt).")
    # --- [NEW - oliviaa] Geoprior VAE 전용 인자 ---
    parser.add_argument("--vae_geoprior", action="store_true",
                        help="Use KinemaDAEGeopriorVideoVAE instead of KinemaDAEVideoVAE.")
    parser.add_argument("--vae_z_dim", type=int, default=32,
                        help="[geoprior] main branch z_dim.")
    parser.add_argument("--vae_prior_z_dim", type=int, default=16,
                        help="[geoprior] prior branch z_dim.")
    parser.add_argument("--vae_add_encoder_stages", type=str, default=None,
                        help="[geoprior] JSON list of encoder stage configs.")
    parser.add_argument("--vae_add_decoder_before_head_stages", type=str, default=None,
                        help="[geoprior] JSON list of decoder-before-head stage configs.")
    parser.add_argument("--vae_no_expand_conv2", action="store_true",
                        help="[geoprior] disable conv2 expansion (recommended).")
    parser.add_argument("--vae_expand_encoder_head", action="store_true",
                        help="[geoprior] expand encoder.head to z_dim*2 channels.")
    parser.add_argument("--vae_prior_subsample_mode", type=str, default="avg_pool",
                        choices=["avg_pool", "spatial_avg_temporal_stride", "bilinear"],
                        help="[geoprior] prior path subsample mode. "
                             "'avg_pool': temporal+spatial avg (default, matches VAE training, dilutes I2V first frame). "
                             "'spatial_avg_temporal_stride': spatial avg + temporal stride (preserves I2V first frame, GT loses half frames).")
    parser.add_argument("--zmain_stats_path", type=str, default=None,
                        help="z_main per-channel 통계 json 경로. None이면 z_main normalize 안 함")
    parser.add_argument("--no_zprior_norm", action="store_true",
                        help="z_prior normalization 비활성화. alignment patchify 로드 시 사용 (raw로 학습됨)")
    parser.add_argument("--trainable_scope", type=str, default="full",
                        help="'full', 'patchify_only', 'lora', or comma-separated module names.")
    parser.add_argument("--unfreeze_block_norms_mod", action="store_true",
                        help="block 내 RMSNorm/LayerNorm/modulation도 학습 대상에 추가 (LoRA 보완, 약 2.6M params)")
    parser.add_argument("--patchify_mask_init", type=str, default="zero",
                        choices=["zero", "copy4_zero4", "copy4_half4"],
                        help="mask 채널 초기화. zero: 8ch 전부 zero, copy4_zero4: 앞 4ch pretrained copy + 뒤 4ch zero, copy4_half4: 8ch에 복제 × 0.5")
    parser.add_argument("--no_load_align_patchify", action="store_true",
                        help="alignment checkpoint의 student_patchify 로드 안 함. zero/copy init 사용")
    parser.add_argument("--max_grad_norm", type=float, default=0.0,
                        help="gradient clipping max norm. 0=비활성화, >0=clipping 적용. 7.0 권장")
    # --- [NEW - oliviaa] 캡션 비율 인자 ---
    parser.add_argument("--gpt4o_caption_ratio", type=float, default=0.9,
                        help="Ratio of gpt-4o detailed captions vs simple captions. "
                             "1.0=always gpt-4o, 0.0=always simple caption.")
    # --- [NEW - oliviaa] wandb 인자 ---
    parser.add_argument("--wandb_project", type=str, default="kinemadae-dit",
                        help="W&B project name.")
    parser.add_argument("--wandb_run_name", type=str, default=None,
                        help="W&B run name. If None, auto-generated.")
    parser.add_argument("--wandb_run_id", type=str, default=None,
                        help="W&B run ID for resuming.")
    # --- [NEW - oliviaa] inline FVD eval 인자 ---
    parser.add_argument("--eval_steps", type=int, default=None,
                        help="N스텝마다 reconstruction FVD eval. None이면 비활성화.")
    parser.add_argument("--eval_txt", type=str, default=None,
                        help="(deprecated) eval 영상 경로 목록 txt 파일. --eval_metadata 권장.")
    parser.add_argument("--eval_metadata", type=str, default=None,
                        help="eval용 메타데이터 jsonl 파일 (start/end frame + caption 포함).")
    parser.add_argument("--eval_n_videos", type=int, default=256,
                        help="FVD eval에 사용할 영상 수.")
    parser.add_argument("--eval_n_gen", type=int, default=2,
                        help="WandB에 업로드할 DiT 생성 영상 수.")
    parser.add_argument("--no_fvd_eval", action="store_true",
                        help="FVD 계산 (VAE encode/decode) 비활성화. 비디오 generation eval만 수행.")
    return parser


# ---------------------------------------------------------------------------
# [Modified - oliviaa] main — 원본 train.py main 블록 기반, KinemaDAE 통합
# ---------------------------------------------------------------------------
class WandbModelLogger(ModelLogger):
    """[NEW - oliviaa] ModelLogger + wandb loss logging + inline FVD eval."""
    def __init__(self, *args, accelerator=None,
                 eval_steps=None, eval_video_paths=None, eval_captions=None,
                 eval_frame_ranges=None,
                 eval_device="cuda", eval_n_vis=2, eval_n_gen=2, eval_gen_steps=50,
                 no_fvd_eval=False, **kwargs):
        super().__init__(*args, **kwargs)
        self._accelerator = accelerator
        # [NEW - oliviaa] inline eval 설정
        self.eval_steps = eval_steps
        self.eval_video_paths = eval_video_paths or []
        self.eval_captions = eval_captions or {}   # {path: caption}
        self.eval_frame_ranges = eval_frame_ranges or {}  # {path: (start, end)}
        self.eval_device = eval_device
        self.eval_n_vis = eval_n_vis
        self.eval_n_gen = eval_n_gen
        self.eval_gen_steps = eval_gen_steps
        self.no_fvd_eval = no_fvd_eval

    def _run_eval(self, accelerator, model, log_dict):
        """[FIX - oliviaa] eval 공통 로직. try/finally로 상태 복원 보장 + model.train() 복원."""
        import wandb as _wandb

        _unwrapped = accelerator.unwrap_model(model)
        pipe = _unwrapped.pipe
        vae = pipe.vae
        _vae_orig_device = next(vae.parameters()).device
        _was_training = _unwrapped.training
        _t5_orig_dev = next(pipe.text_encoder.parameters()).device if pipe.text_encoder is not None else None
        _clip_orig_dev = next(pipe.image_encoder.parameters()).device if pipe.image_encoder is not None else None

        try:
            if self.no_fvd_eval:
                # [NEW - oliviaa] FVD 비활성화: VAE encode/decode 없이 generation 용 raw 영상만 로드
                from eval_fvd import load_video_frames
                _n = max(self.eval_n_vis, self.eval_n_gen)
                vis_samples = []
                for _path in self.eval_video_paths[:_n]:
                    try:
                        _fr = self.eval_frame_ranges.get(_path, (0, None))
                        _start = _fr[0] or 0
                        _end = _fr[1]
                        _num_frames = (_end - _start) if (_end is not None) else 81
                        # height/width는 first-frame inspection으로 얻음 (load_video_frames은 resize 필요)
                        import imageio as _iio
                        _r = _iio.get_reader(_path); _h, _w = _r.get_data(_start).shape[:2]; _r.close()
                        _real_np = load_video_frames(_path, num_frames=_num_frames,
                                                     height=_h, width=_w,
                                                     start_frame_idx=_start, end_frame_idx=_end)
                        vis_samples.append((_real_np, _real_np, _path))  # recon=real (사용 안 함)
                    except Exception as _e:
                        log.warning(f"[eval] raw video load 실패 {_path}: {_e}")
                log.info(f"[eval] step {self.num_steps}: FVD skipped (--no_fvd_eval), generation만 수행")
            else:
                from eval_fvd import compute_reconstruction_fvd
                vae = vae.to(self.eval_device)
                fvd, vis_samples = compute_reconstruction_fvd(
                    video_paths=self.eval_video_paths,
                    vae=vae,
                    device=self.eval_device,
                    batch_size=1,
                    # [FIX] recon vis + gen tasks 모두 커버하도록 max(n_vis, n_gen)
                    n_vis=max(self.eval_n_vis, self.eval_n_gen),
                    log_fn=log.info,
                    frame_ranges=self.eval_frame_ranges,
                )
                vae.to(_vae_orig_device)
                log_dict["eval/fvd"] = fvd
                log.info(f"[eval] step {self.num_steps}: FVD = {fvd:.2f}")
            # [FIX - oliviaa] no_fvd_eval일 때는 recon이 fake이므로 recon_video 로깅 스킵
            if not self.no_fvd_eval:
                video_logs = []
                # recon_video 로깅은 eval_n_vis 만큼만
                for real_np, recon_np, path in vis_samples[:self.eval_n_vis]:
                    caption = self.eval_captions.get(path, os.path.basename(path))
                    gt_t  = real_np.transpose(0, 3, 1, 2)
                    rec_t = recon_np.transpose(0, 3, 1, 2)
                    side_by_side = np.concatenate([gt_t, rec_t], axis=3)
                    video_logs.append(_wandb.Video(side_by_side, fps=8, caption=caption))
                if video_logs:
                    log_dict["eval/recon_video"] = video_logs
            if self.eval_n_gen > 0 and vis_samples:
                log.info(f"[eval] step {self.num_steps}: DiT generation eval ({self.eval_n_gen}개)")
                _dtype = pipe.torch_dtype
                _dev = pipe.device
                if pipe.text_encoder is not None:
                    pipe.text_encoder.to(device=_dev, dtype=_dtype)
                if pipe.image_encoder is not None:
                    pipe.image_encoder.to(device=_dev, dtype=_dtype)
                gen_video_logs = []
                for real_np, _, path in vis_samples[:self.eval_n_gen]:
                    prompt = self.eval_captions.get(path, "")
                    if not prompt:
                        continue
                    try:
                        _gen_kwargs = dict(
                            prompt=prompt,
                            negative_prompt="色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走",
                            height=real_np.shape[1],
                            width=real_np.shape[2],
                            num_frames=real_np.shape[0],
                            num_inference_steps=self.eval_gen_steps,
                            seed=42,
                            tiled=True,
                        )
                        if "input_image" in _unwrapped.extra_inputs:
                            import imageio as _iio
                            from PIL import Image as _PIL
                            _reader = _iio.get_reader(path)
                            _first_idx = self.eval_frame_ranges.get(path, (0, None))[0] or 0
                            _raw = _reader.get_data(_first_idx)
                            _reader.close()
                            _gen_kwargs["input_image"] = _PIL.fromarray(_raw)
                        with torch.no_grad():
                            frames = pipe(**_gen_kwargs)
                        gen_np = np.stack([np.array(f) for f in frames])
                        gt_t  = real_np.transpose(0, 3, 1, 2)
                        gen_t = gen_np.transpose(0, 3, 1, 2)
                        side = np.concatenate([gt_t, gen_t], axis=3)
                        gen_video_logs.append(_wandb.Video(side, fps=8, format="mp4", caption=prompt))
                        log.info(f"[eval] step {self.num_steps} generation 완료: {os.path.basename(path)}")
                    except Exception as _gen_e:
                        import traceback as _tb
                        log.warning(f"[eval] generation 스킵 {os.path.basename(path)}: {_gen_e}\n{_tb.format_exc()}")
                if gen_video_logs:
                    log_dict["eval/gen_video"] = gen_video_logs
        finally:
            # [FIX - oliviaa] 상태 복원 보장 — 원래 device로 복원
            vae.to(_vae_orig_device)
            if pipe.text_encoder is not None and _t5_orig_dev is not None:
                pipe.text_encoder.to(_t5_orig_dev)
            if pipe.image_encoder is not None and _clip_orig_dev is not None:
                pipe.image_encoder.to(_clip_orig_dev)
            torch.cuda.empty_cache()
            pipe.scheduler.set_timesteps(1000, training=True)
            if _was_training:
                _unwrapped.train()
            log.info("[eval] 상태 복원 완료")

    def run_initial_eval(self, accelerator, model):
        """[NEW - oliviaa] step 0 baseline eval."""
        if not accelerator.is_main_process or not self.eval_video_paths:
            return
        log.info("[eval] step 0: initial eval 시작")
        try:
            import wandb as _wandb
            if _wandb.run is None:
                return
            log_dict = {"train/step": 0}
            self._run_eval(accelerator, model, log_dict)
            _wandb.log(log_dict)
            log.info("[eval] step 0: initial eval 완료")
        except Exception as e:
            log.warning(f"[eval] step 0 오류: {e}")

    def on_step_end(self, accelerator, model, save_steps=None, **kwargs):
        super().on_step_end(accelerator, model, save_steps, **kwargs)
        # [FIX - oliviaa] initial eval: step 1에서 실행 + barrier로 동기화
        _do_initial = (self.num_steps == 1 and not getattr(self, '_initial_eval_done', False)
                       and self.eval_video_paths)
        _do_eval = ((self.eval_steps
                     and self.num_steps % self.eval_steps == 0
                     and self.eval_video_paths)
                    or _do_initial)
        if _do_eval:
            accelerator.wait_for_everyone()
        if not accelerator.is_main_process:
            if _do_eval:
                accelerator.wait_for_everyone()
            return
        try:
            import wandb as _wandb
            if _wandb.run is None:
                return
            log_dict = {"train/step": self.num_steps}
            # loss 로깅
            if "loss" in kwargs:
                loss_val = kwargs["loss"]
                if hasattr(loss_val, "item"):
                    loss_val = loss_val.item()
                log_dict["train/loss"] = loss_val
            # [NEW - oliviaa] DA-VAE z_main / z_prior 채널별 loss
            _m = accelerator.unwrap_model(model)
            _z_main = getattr(_m, "_last_loss_z_main", None)
            if _z_main is not None:
                log_dict["train/loss_z_main"]  = _z_main
                log_dict["train/loss_z_prior"] = getattr(_m, "_last_loss_z_prior", 0.0)
                _m._last_loss_z_main = None
                _m._last_loss_z_prior = None
            # [NEW - oliviaa] grad_norm 로깅
            if "grad_norm" in kwargs and kwargs["grad_norm"] is not None:
                log_dict["train/grad_norm"] = kwargs["grad_norm"]
            if _do_eval:
                log.info(f"[eval] step {self.num_steps}: eval 시작 ({len(self.eval_video_paths)}개)")
                self._run_eval(accelerator, model, log_dict)
                if _do_initial:
                    self._initial_eval_done = True
            _wandb.log(log_dict, step=self.num_steps)
        except Exception as e:
            log.warning(f"[wandb/eval] 오류: {e}")
        finally:
            if _do_eval:
                accelerator.wait_for_everyone()


if __name__ == "__main__":
    parser = kinemadae_wan_parser()
    args = parser.parse_args()
    import datetime as _dt
    accelerator = accelerate.Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        kwargs_handlers=[
            accelerate.DistributedDataParallelKwargs(
                find_unused_parameters=args.find_unused_parameters,
                static_graph=True,
            ),
            accelerate.InitProcessGroupKwargs(
                timeout=_dt.timedelta(seconds=1800)  # [FIX - oliviaa] eval timeout 방지 (30분)
            ),
        ],
    )

    # [NEW - oliviaa] wandb 초기화 (main process only)
    if accelerator.is_main_process and getattr(args, "wandb_project", None):
        try:
            import wandb as _wandb
            _run_name = args.wandb_run_name or os.path.basename(args.output_path)
            _wandb.init(
                project=args.wandb_project,
                name=_run_name,
                id=args.wandb_run_id,
                resume="allow" if args.wandb_run_id else None,
                config=vars(args),
                dir=os.path.dirname(args.output_path) or ".",
            )
            log.info(f"[wandb] Run: {_wandb.run.url}")
        except Exception as e:
            log.warning(f"[wandb] Failed to init: {e}")

    # [Modified - oliviaa] time_division_factor: 원본 4 → 8 (KinemaDAE VAE temporal 8x)
    # vae_checkpoint가 없으면 원본 Wan VAE(4x) 그대로 사용
    time_div = 8 if args.vae_checkpoint else 4

    # [NEW - oliviaa] metadata_operator: start/end frame + gpt4o_caption_ratio 지원
    # 메타데이터 포맷에 따라 자동 분기:
    #   - 기존 포맷 {"video": path, "prompt": text} → 그대로 통과
    #   - 새 포맷 {"video_path": path, "start_frame_idx": N, "end_frame_idx": M, "caption": ..., "caption_gpt_4o": ...}
    import random as _random
    from dataclasses import dataclass as _dataclass

    @_dataclass
    class _VideoMetadata:
        path: str
        start_frame_index: int
        end_frame_index: int

    _gpt4o_ratio = args.gpt4o_caption_ratio
    _caption_counter = [0]  # mutable counter for deterministic selection

    def _metadata_operator(data):
        if "video_path" in data:
            video_meta = _VideoMetadata(
                path=data["video_path"],
                start_frame_index=int(data["start_frame_idx"]),
                end_frame_index=int(data["end_frame_idx"]),
            )
            # [NEW - oliviaa] deterministic caption selection
            # gpt4o_ratio=0.9 → 10개 중 9개 gpt4o, 1개 simple (인덱스 기반)
            idx = _caption_counter[0]
            _caption_counter[0] += 1
            if _gpt4o_ratio >= 1.0:
                prompt = data.get("caption_gpt_4o", "") or data.get("caption", "")
            elif _gpt4o_ratio <= 0.0:
                prompt = data.get("caption", "") or data.get("caption_gpt_4o", "")
            else:
                period = round(1.0 / (1.0 - _gpt4o_ratio))  # 0.9 → period=10
                use_simple = (idx % period == 0)
                if use_simple:
                    prompt = data.get("caption", "") or data.get("caption_gpt_4o", "")
                else:
                    prompt = data.get("caption_gpt_4o", "") or data.get("caption", "")
            return {"video": video_meta, "prompt": prompt}
        else:
            return data

    # [NEW - oliviaa] LoadVideoFromMetadata: _VideoMetadata에서 start/end frame 구간만 로딩
    # DiffSynth-Studio LoadVideo 방식: fps/duration 체크 없이, 프레임 부족하면 줄여서 반환
    _frame_processor = ImageCropAndResize(args.height, args.width, args.max_pixels, 16, 16)
    _num_frames = args.num_frames
    _time_div = time_div if not args.framewise_decoding else 1
    _time_rem = 1 if not args.framewise_decoding else 0

    class _LoadVideoFromMetadata:
        def __call__(self, video_metadata):
            try:
                import decord
                from PIL import Image as _Image
                vr = decord.VideoReader(video_metadata.path, num_threads=2)
                start_idx = video_metadata.start_frame_index
                end_idx = min(video_metadata.end_frame_index, len(vr))
                total_frames = end_idx - start_idx
                if total_frames < 1:
                    return None
                num_frames = _num_frames
                if total_frames < num_frames:
                    return None
                # [NEW - oliviaa] 랜덤 시작점: 클립 구간 내에서 연속 num_frames를 랜덤 위치에서 추출
                # [NEW - oliviaa] deterministic 랜덤 시작점: path + start_idx 기반 hash로 결정
                max_start = total_frames - num_frames
                if max_start > 0:
                    _seed = hash((video_metadata.path, video_metadata.start_frame_index)) % (2**31)
                    rand_offset = _seed % (max_start + 1)
                else:
                    rand_offset = 0
                frame_indices = np.arange(start_idx + rand_offset, start_idx + rand_offset + num_frames)
                frames = vr.get_batch(frame_indices).asnumpy()
                return [_frame_processor(_Image.fromarray(f)) for f in frames]
            except Exception as e:
                print(f'Error loading video "{video_metadata.path}": {e}')
                return None

    # [NEW - oliviaa] RouteByType 확장: str(기존) + _VideoMetadata(새 포맷) 모두 처리
    from diffsynth.core.data.operators import RouteByType, RouteByExtensionName, LoadImage, ToList
    _video_operator = RouteByType(operator_map=[
        (str, ToAbsolutePath(args.dataset_base_path) >> RouteByExtensionName(operator_map=[
            (("jpg", "jpeg", "png", "webp"), LoadImage() >> ImageCropAndResize(args.height, args.width, args.max_pixels, 16, 16) >> ToList()),
            (("mp4", "avi", "mov", "wmv", "mkv", "flv", "webm"), LoadVideo(
                args.num_frames,
                time_div if not args.framewise_decoding else 1,
                1 if not args.framewise_decoding else 0,
                frame_processor=_frame_processor,
            )),
        ])),
        (_VideoMetadata, _LoadVideoFromMetadata()),
    ])

    dataset = UnifiedDataset(
        base_path=args.dataset_base_path,
        metadata_path=args.dataset_metadata_path,
        repeat=args.dataset_repeat,
        data_file_keys=args.data_file_keys.split(","),
        main_data_operator=_video_operator,
        metadata_operator=_metadata_operator,
        special_operator_map={
            "animate_face_video": ToAbsolutePath(args.dataset_base_path) >> LoadVideo(args.num_frames, 4, 1, frame_processor=ImageCropAndResize(512, 512, None, 16, 16)),
            "input_audio": ToAbsolutePath(args.dataset_base_path) >> LoadAudio(sr=16000),
            "wantodance_music_path": ToAbsolutePath(args.dataset_base_path),
        }
    )

    # [Modified - oliviaa] 원본: WanTrainingModule(...)
    import json as _json_args
    model = KinemaDAEWanTrainingModule(
        vae_checkpoint=args.vae_checkpoint,
        vae_pretrained=args.vae_pretrained,
        vae_geoprior=args.vae_geoprior,
        vae_z_dim=args.vae_z_dim,
        vae_prior_z_dim=args.vae_prior_z_dim,
        vae_add_encoder_stages=_json_args.loads(args.vae_add_encoder_stages) if args.vae_add_encoder_stages else None,
        vae_add_decoder_before_head_stages=_json_args.loads(args.vae_add_decoder_before_head_stages) if args.vae_add_decoder_before_head_stages else None,
        vae_no_expand_conv2=args.vae_no_expand_conv2,
        vae_expand_encoder_head=args.vae_expand_encoder_head,
        vae_prior_subsample_mode=args.vae_prior_subsample_mode,
        trainable_scope=args.trainable_scope,
        patchify_mask_init=args.patchify_mask_init,
        no_load_align_patchify=args.no_load_align_patchify,
        zmain_stats_path=args.zmain_stats_path,
        zprior_norm=not args.no_zprior_norm,
        unfreeze_block_norms_mod=getattr(args, 'unfreeze_block_norms_mod', False),
        model_paths=args.model_paths,
        model_id_with_origin_paths=args.model_id_with_origin_paths,
        tokenizer_path=args.tokenizer_path,
        audio_processor_path=args.audio_processor_path,
        trainable_models=args.trainable_models,
        lora_base_model=args.lora_base_model,
        lora_target_modules=args.lora_target_modules,
        lora_rank=args.lora_rank,
        lora_checkpoint=args.lora_checkpoint,
        preset_lora_path=args.preset_lora_path,
        preset_lora_model=args.preset_lora_model,
        use_gradient_checkpointing=args.use_gradient_checkpointing,
        use_gradient_checkpointing_offload=args.use_gradient_checkpointing_offload,
        extra_inputs=args.extra_inputs,
        fp8_models=args.fp8_models,
        offload_models=args.offload_models,
        task=args.task,
        device="cpu" if args.initialize_model_on_cpu else accelerator.device,
        max_timestep_boundary=args.max_timestep_boundary,
        min_timestep_boundary=args.min_timestep_boundary,
    )
    # [Modified - oliviaa] inline eval용 영상 메타데이터 준비 (main process에서만)
    # eval_video_metas: list of {"path": str, "start_frame_idx": int, "end_frame_idx": int}
    # eval_captions: {path: caption}
    _eval_video_metas = []
    _eval_captions = {}
    if getattr(args, "eval_steps", None):  # [FIX - oliviaa] 모든 rank에서 eval 데이터 로딩 (분산 eval)
        import random as _random, json as _json
        _random.seed(42)  # [FIX - oliviaa] eval 비디오 선택 deterministic

        if args.eval_metadata:
            # 새 방식: jsonl에서 start/end frame + caption 읽기
            _eval_jsonl = args.eval_metadata if os.path.isabs(args.eval_metadata) \
                else os.path.join(_KINEMADAE_ROOT, args.eval_metadata)
            if os.path.exists(_eval_jsonl):
                _all_metas = []
                with open(_eval_jsonl) as _f:
                    for _line in _f:
                        try:
                            _item = _json.loads(_line)
                            _all_metas.append(_item)
                        except Exception:
                            pass
                _sampled = _random.sample(_all_metas, min(args.eval_n_videos, len(_all_metas)))
                for _item in _sampled:
                    _path = _item["video_path"]
                    _eval_video_metas.append({
                        "path": _path,
                        "start_frame_idx": int(_item["start_frame_idx"]),
                        "end_frame_idx": int(_item["end_frame_idx"]),
                    })
                    # [FIX - oliviaa] eval은 항상 gpt4o 캡션 사용
                    _eval_captions[_path] = _item.get("caption_gpt_4o", "") or _item.get("caption", "")
                log.info(f"[eval] {len(_eval_video_metas)}개 클립 샘플링 완료 (from {_eval_jsonl})")
            else:
                log.warning(f"[eval] eval_metadata 없음: {_eval_jsonl} — inline eval 비활성화")
        elif args.eval_txt:
            # 기존 방식: txt에서 경로만 읽기 (하위호환)
            _eval_txt = args.eval_txt if os.path.isabs(args.eval_txt) \
                else os.path.join(_KINEMADAE_ROOT, args.eval_txt)
            if os.path.exists(_eval_txt):
                with open(_eval_txt) as _f:
                    _all_paths = [l.strip() for l in _f if l.strip()]
                _sampled_paths = _random.sample(_all_paths, min(args.eval_n_videos, len(_all_paths)))
                _eval_video_metas = [{"path": p, "start_frame_idx": None, "end_frame_idx": None} for p in _sampled_paths]
                log.info(f"[eval] {len(_eval_video_metas)}개 영상 샘플링 완료 (from {_eval_txt})")
            else:
                log.warning(f"[eval] eval_txt 없음: {_eval_txt} — inline eval 비활성화")
            # 기존 caption jsonl 로드
            _eval_caption_jsonl = os.path.join(_KINEMADAE_ROOT, "data", "panda70m_eval_captions.jsonl")
            if os.path.exists(_eval_caption_jsonl):
                _eval_path_set = set(m["path"] for m in _eval_video_metas)
                with open(_eval_caption_jsonl) as _f:
                    for _line in _f:
                        try:
                            _item = _json.loads(_line)
                            if _item.get("video") in _eval_path_set:
                                _eval_captions[_item["video"]] = _item.get("prompt", "")
                        except Exception:
                            pass
                log.info(f"[eval] caption 로드 완료: {len(_eval_captions)}개")
    _eval_video_paths = [m["path"] for m in _eval_video_metas]
    _eval_frame_ranges = {m["path"]: (m["start_frame_idx"], m["end_frame_idx"]) for m in _eval_video_metas}

    model_logger = WandbModelLogger(
        args.output_path,
        remove_prefix_in_ckpt=args.remove_prefix_in_ckpt,
        accelerator=accelerator,
        eval_steps=getattr(args, "eval_steps", None),
        eval_video_paths=_eval_video_paths,
        eval_captions=_eval_captions,
        eval_frame_ranges=_eval_frame_ranges,
        eval_device=str(accelerator.device),
        eval_n_gen=getattr(args, "eval_n_gen", 2),
        no_fvd_eval=getattr(args, "no_fvd_eval", False),
    )
    # [NEW - oliviaa] step 0 baseline eval (학습 시작 전)
    # [FIX - oliviaa] initial eval은 on_step_end(step=1)에서 실행 (accelerator.prepare 후)

    # [NEW - oliviaa] Resume from lora_checkpoint: step counter 복원
    if args.lora_checkpoint:
        import re as _re
        _m = _re.search(r'step-(\d+)', os.path.basename(args.lora_checkpoint))
        if _m:
            _resume_step = int(_m.group(1))
            model_logger.num_steps = _resume_step
            if accelerator.is_main_process:
                log.info(f"[resume] num_steps={_resume_step} (from {args.lora_checkpoint})")

    launcher_map = {
        "sft:data_process": launch_data_process_task,
        "direct_distill:data_process": launch_data_process_task,
        "sft": launch_training_task,
        "sft:train": launch_training_task,
        "direct_distill": launch_training_task,
        "direct_distill:train": launch_training_task,
    }
    launcher_map[args.task](accelerator, dataset, model, model_logger, args=args)
