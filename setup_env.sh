#!/bin/bash
# KinemaDAE_0516 — conda env + pip-only package install
# Tested on Python 3.11 + CUDA 12.4
#
# Usage:
#   cd KinemaDAE_0516
#   bash setup_env.sh

set -e

ENV_NAME="${KINEMADAE_ENV_NAME:-kinemadae}"
PYTHON_VERSION="3.11"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ── 0. Conda availability check ────────────────────────────────────────────────
if ! command -v conda &> /dev/null; then
    echo "❌ conda not found. Install miniconda first:"
    echo "   https://docs.conda.io/en/latest/miniconda.html"
    exit 1
fi
# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"

# ── 1. Create conda env (python only) ──────────────────────────────────────────
echo "[1/5] Creating conda env '$ENV_NAME' (python=$PYTHON_VERSION) ..."
if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
    echo "   ⚠ env '$ENV_NAME' exists. Re-using (set KINEMADAE_ENV_NAME=other to use different name)."
else
    conda create -y -n "$ENV_NAME" python=$PYTHON_VERSION
fi
conda activate "$ENV_NAME"
python --version
which python

# ── 2. Install PyTorch via pip (CUDA 12.4 wheels + PyPI fallback) ──────────────
echo "[2/5] Installing PyTorch 2.5.1 + torchvision 0.20.1 (pip) ..."
python -m pip install --upgrade pip wheel setuptools
# Disable set -e for the conditional; we want to fall back on failure
set +e
pip install \
    torch==2.5.1+cu124 torchvision==0.20.1+cu124 torchaudio==2.5.1+cu124 \
    --index-url https://download.pytorch.org/whl/cu124
TORCH_RC=$?
set -e
if [ "$TORCH_RC" -ne 0 ]; then
    echo "   ⚠ cu124 index unreachable, falling back to PyPI default ..."
    pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1
fi
python -c "import torch; assert torch.cuda.is_available(), 'CUDA not available — check GPU/driver'; print('   ✓ torch', torch.__version__, 'cuda', torch.version.cuda)"

# ── 3. Install pinned requirements via pip ─────────────────────────────────────
echo "[3/5] Installing pinned python deps from requirements.txt ..."
pip install -r "$SCRIPT_DIR/requirements.txt"

# ── 4. (Optional) ffmpeg CLI via pip — only if system ffprobe missing ──────────
echo "[4/5] Ensuring ffmpeg / ffprobe available ..."
if ! command -v ffprobe &> /dev/null; then
    pip install static-ffmpeg
    python -c "import static_ffmpeg; static_ffmpeg.add_paths()" || true
    echo "   ℹ Use ffprobe via: python -c 'import static_ffmpeg; static_ffmpeg.add_paths()' && ffprobe ..."
else
    echo "   ✓ system ffprobe present: $(which ffprobe)"
fi

# ── 4.5 wandb login (optional — skip with WANDB_MODE=offline) ─────────────────
echo "[4.5] wandb login ..."
if [ -n "$WANDB_API_KEY" ]; then
    wandb login --relogin "$WANDB_API_KEY"
elif python -c "import netrc, os; n=netrc.netrc(); assert n.authenticators('api.wandb.ai')" 2>/dev/null; then
    echo "   ✓ wandb already authenticated (~/.netrc)"
else
    echo "   ⚠ wandb not authenticated. Choose one:"
    echo "      (a) wandb login                   # paste API key interactively"
    echo "      (b) export WANDB_API_KEY=xxx      # then re-run this script"
    echo "      (c) export WANDB_MODE=offline     # disable wandb syncing"
    echo "   → Continuing without wandb auth (training will fail at wandb init)."
fi

# ── 5. External deps — already vendored inside external/ ──────────────────────
echo "[5/5] Verifying vendored external dependencies ..."
for d in "external/DiffSynth-Studio/diffsynth" "external/dit_probing"; do
    if [ ! -d "$SCRIPT_DIR/$d" ]; then
        echo "   ✗ MISSING: $SCRIPT_DIR/$d (should be vendored in this repo)"
        exit 1
    fi
    echo "   ✓ $d"
done
# Quick import sanity check
python -c "
import sys
sys.path.insert(0, '$SCRIPT_DIR/external/DiffSynth-Studio')
sys.path.insert(0, '$SCRIPT_DIR/external/dit_probing')
from diffsynth.pipelines.wan_video import WanVideoPipeline
from diffsynth.diffusion.flow_match import FlowMatchScheduler
print('   ✓ external imports verified')
"

# ── Done ───────────────────────────────────────────────────────────────────────
echo
echo "✓ Setup complete."
echo
echo "Activate env:    conda activate $ENV_NAME"
echo
echo "Then place:"
echo "  • Data lists:   panda70m_train.txt  panda70m_eval.txt"
echo "                  data/preprocessing/results/metadata_train_81.jsonl"
echo "                  data/preprocessing/results/metadata_eval_81.jsonl"
echo "  • Checkpoints:  checkpoints/Wan2.1_VAE.pth"
echo "                  checkpoints/Wan2.1-I2V-14B-480P/  (full Wan I2V dir)"
echo "  • DiT pre-VAE:  results/decoder_only_freeze88k.../checkpoint-134000.ckpt"
echo
echo "Train:"
echo "  bash ae_training/train_geoprior_dit_align_20blocks_4gpu.sh"
echo "  bash dit_training/train_dit_i2v_..._blocknormmod.sh"
