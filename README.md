# I2SB + PixelDiT — Multi-Domain CT Restoration

> **Universal LDCT-to-NDCT restoration** using Image-to-Image Schrödinger Bridge (I2SB) with a dual-level PixelDiT backbone, noise-adaptive multi-domain conditioning, timestep-truncated Target-Conditioned FD-Loss, and Charbonnier pixel reconstruction loss.

---

## Overview

This repository implements a universal framework for low-dose CT (LDCT) restoration that performs **kernel conversion** and **denoising** simultaneously within a single unified network. Instead of training separate models per conversion pair, a single model is conditioned on source and target domain attributes (dose level + reconstruction kernel) and input noise statistics, enabling flexible many-to-many domain conversion.

### Key Components

| Component | Description |
|---|---|
| **I2SB** | Image-to-Image Schrödinger Bridge — probabilistic generative model for paired, non-Gaussian boundary image translation |
| **PixelDiT** | Dual-level DiT backbone: patch-level context stream (`AugmentedDiTBlock`) + pixel-level detail stream (`PiTBlock`) |
| **NoiseAdaptiveMultiDomainEmbedder** | Learns conditioning embeddings for dose & kernel attributes with cross-domain interactions and Haar-wavelet input noise statistics |
| **Target-Conditioned FD-Loss** | Differentiable Representation Fréchet Loss in DINOv2 feature space partitioned across 5 distinct target domains, with timestep hard truncation (`--fd-max-t`) to align domain distributions without sacrificing coarse anatomy |
| **Charbonnier Loss** | Smooth L1 pixel reconstruction anchor ($\sqrt{(\hat{x}_0 - x_0)^2 + \epsilon^2}$) applied on predicted $\hat{x}_0$ to restore and boost PSNR/SSIM alongside FD-Loss |

---

## Architecture

```
Input: x_t (noisy state) + x1 (source CT image, channel-concatenated)
         │
         ├─ PixelTokenEmbedder  → pixel-level feature stream
         │      │
         │      └─ pixel_depth × PiTBlock  (high-frequency & edge detail)
         │
         ├─ PatchTokenEmbedder  → patch-level token stream
         │      │
         │      └─ patch_depth × AugmentedDiTBlock  (long-range context reasoning)
         │              │
         │              └─ Conditioning via AdaLN-Zero:
         │                   TimestepConditioner(t) + NoiseAdaptiveMultiDomainEmbedder(domain, noise)
         │
         └─ FinalLayer → output prediction (denoised direction)
```

### Multi-Domain Conditioning Modes (`--embedding-mode`)

| Mode | Description |
|---|---|
| `base` | Base embeddings: `src_dose` + `src_kernel` + `trg_dose` + `trg_kernel` (4 lookup tables, element-wise sum) |
| `base_cross` | `base` + joint cross-domain interaction embeddings for `(src_dose, src_kernel)` and `(trg_dose, trg_kernel)` pairs, fused via MLP |
| `base_cross_noise` | `base_cross` + 2D Haar wavelet noise statistics vector (20-dim) capturing subband spatial variances, fused via MLP |

### PixelDiT Model Sizes

| Size | `patch_depth` | `pixel_depth` | `hidden_size` | `num_groups` | `pixel_hidden_size` | Active in Experiments |
|---|---|---|---|---|---|---|
| Base | 12 | 2 | 768 | 12 | 16 | **Default (Step 1–6)** |
| Large | 22 | 4 | 1024 | 16 | 16 | Scaled configuration |
| XLarge | 26 | 4 | 1152 | 16 | 16 | Scaled configuration |

---

## Domain Attributes & Tasks

```
Dose   : Quarter (0),  Full (1)
Kernel : B30f (0),  B45f (1),  B60f (2)

Kernel aliases (clinically equivalent):
  B30f ≡ Br36d (Soft/Standard)  |  B45f ≡ Br49d (Medium)  |  B60f ≡ Br59d (Sharp/High-frequency)
```

### 10 Default Conversion Tasks & 5 Target Domains

The 10 paired tasks map directly into **5 distinct target domains**:

| Source → Target | Task Type | Target Domain ($T_k$) | Characteristics |
|---|---|---|---|
| Quarter,B45f → Quarter,B30f | Kernel conversion | `Quarter_B30f` | Smooth kernel, Quarter noise texture |
| Quarter,B60f → Quarter,B30f | Kernel conversion | `Quarter_B30f` | Smooth kernel, Quarter noise texture |
| Quarter,B60f → Quarter,B45f | Kernel conversion | `Quarter_B45f` | Medium kernel, Quarter noise texture |
| Full,B45f → Full,B30f | Kernel conversion | `Full_B30f` | Standard soft kernel, low noise (NDCT) |
| Full,B60f → Full,B30f | Kernel conversion | `Full_B30f` | Standard soft kernel, low noise (NDCT) |
| Quarter,B30f → Full,B30f | Denoising | `Full_B30f` | Standard soft kernel, low noise (NDCT) |
| Full,B60f → Full,B45f | Kernel conversion | `Full_B45f` | Medium kernel, low noise (NDCT) |
| Quarter,B45f → Full,B45f | Denoising | `Full_B45f` | Medium kernel, low noise (NDCT) |
| Quarter,B60f → Full,B60f | Denoising | `Full_B60f` | Sharp kernel, low noise (NDCT) |
| Quarter,B60f → Full,B30f | Joint denoising + kernel conversion | `Full_B30f` | Standard soft kernel, low noise (NDCT) |

---

## Post-Training Loss Formulation (Steps 4–6)

### Why FD-Loss over REPA?
In medical CT restoration (especially image-to-image translation), **PSNR and SSIM are paramount** for clinical diagnostic accuracy:
* **REPA (Representation Alignment)** forces denoiser intermediate patch features to align with frozen DINOv2 patch features via point-wise cosine similarity. While it improves perceptual and semantic metrics (LPIPS/FID), it causes slight pixel-level HU distortion, **leading to degraded PSNR and SSIM**.
* **FD-Loss (Representation Fréchet Loss)** aligns the global feature distribution ($\mu, \Sigma$) of generated CT slices with target reference statistics without imposing point-wise penalties on individual pixels. This preserves pixel-level I2SB reconstruction accuracy while effectively matching domain-specific textures and MTF characteristics.

### Target-Conditioned Routing (Step 4)
A single global statistic would cause conflicting gradients between Quarter-dose tasks (noise should remain) and Full-dose tasks (noise should be removed), or between smooth B30f and sharp B60f kernels.
Our **Target-Conditioned FD-Loss** maintains 5 separate `FeatureQueue` instances:
$$\mathcal{L}_{FD} = \frac{1}{|K_{batch}|} \sum_{k \in K_{batch}} \frac{\text{FD}\left((\mu_{gen}^{(k)}, \Sigma_{gen}^{(k)}), (\mu_{ref}^{(k)}, \Sigma_{ref}^{(k)})\right)}{\text{FD} + \epsilon}$$
* **EMA Stats Tracking**: Tracks running first and second moments (`--fd-ema-beta 0.999`) without storing large image buffers, maintaining high stability even with small microbatches.
* **Fast Trace Computation**: Computes $\Sigma_{ref}^{1/2}$ once at initialization (`--fd-eigvalsh`), providing $\sim 8\times$ faster eigenvalue calculations during backpropagation.

### Timestep Hard Truncation (Step 5)
Under 2-step I2SB DDPM sampling (`--nfe 2`, `steps = [0, 500, 999]`), the network is only queried at $t = 999$ and $t = 500$, and the final restored image is identically the predicted $\hat{x}_0(t = 500)$. Applying FD-Loss uniformly across all timesteps (`t <= 1000`) forces high-noise coarse predictions ($t > 500$) to hallucinate fine textures prematurely, which degrades PSNR and SSIM.
By introducing hard truncation at $t \le t_{\max}^{\text{FD}}$ (`--fd-max-t 500`), perceptual distribution alignment is restricted to the fine-detail regime ($t \le 500$), while high-noise timesteps ($t > 500$) rely solely on the I2SB diffusion MSE objective to preserve global anatomy and HU values.

### Charbonnier Pixel Reconstruction Loss (Step 6)
To counteract residual pixel-level drift from perceptual distribution matching, we add a differentiable Charbonnier (smooth L1) pixel reconstruction anchor directly on the predicted clean image $\hat{x}_0$ for timesteps $t \le t_{\max}^{\text{charb}}$ (`--charb-max-t`):
$$\mathcal{L}_{\text{charb}} = \mathbb{E}\left[\sqrt{(\hat{x}_0 - x_0)^2 + \epsilon^2}\right], \quad \epsilon = 10^{-3}$$
Combined with timestep-truncated FD-Loss, the full post-training objective balances pixel fidelity (PSNR/SSIM) and perceptual/radiomic realism (FID/FRD):
$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{I2SB}} + \lambda_{\text{FD}} \cdot \mathbb{1}[t \le t_{\max}^{\text{FD}}]\,\mathcal{L}_{\text{FD}} + \lambda_{\text{charb}} \cdot \mathbb{1}[t \le t_{\max}^{\text{charb}}]\,\mathcal{L}_{\text{charb}}$$

---

## Dataset Directory Structure

```
{dataset_dir}/
├── train/
│   └── {group}/
│       └── {dose}/
│           └── {patient}/
│               └── {kernel}/
│                   └── *.dcm
├── valid/
│   └── ... (same structure)
└── test/
    └── ... (same structure)
```

**Example:**
```
dataset/
├── train/
│   └── WBCT_Chest/
│       ├── Quarter/
│       │   └── Patient001/
│       │       ├── B30f/  *.dcm
│       │       ├── B45f/  *.dcm
│       │       └── B60f/  *.dcm
│       └── Full/
│           └── Patient001/
│               └── B30f/  *.dcm
```

---

## Installation

```bash
# Install base requirements
pip install --upgrade typing_extensions
pip install -r requirements.txt

# Install DICOM & image I/O dependencies
pip install opencv-python==4.5.5.64 opencv-python-headless==4.5.5.64
pip install pylibjpeg==1.3.0 pylibjpeg-libjpeg==1.3.0
pip install pylibjpeg-openjpeg==1.2.0 pylibjpeg-rle==1.2.0
pip install pydicom==2.1.0 numpy==1.22.3
```

> **Environment**: Python 3.10, PyTorch 2.1.2, CUDA 11.x / 12.x

---

## Progressive Ablation Study (6-Step Ladder)

The ablation study isolates the contribution of each architectural innovation systematically:

| Step | Model Config | `--embedding-mode` | Loss Formulation | Description |
|---|---|---|---|---|
| **Step 1** | PixelDiT-Base | `base` | $\mathcal{L}_{I2SB}$ | Baseline multi-domain model with independent dose & kernel table embeddings |
| **Step 2** | PixelDiT-Base | `base_cross` | $\mathcal{L}_{I2SB}$ | Adds pairwise `(dose × kernel)` cross-domain interaction embeddings |
| **Step 3** | PixelDiT-Base | `base_cross_noise` | $\mathcal{L}_{I2SB}$ | Adds Haar-wavelet noise statistics vector (20-dim) to condition on degradation level |
| **Step 4** | PixelDiT-Base | `base_cross_noise` | $\mathcal{L}_{I2SB} + \lambda_{FD} \mathcal{L}_{FD}$ | Adds Target-Conditioned FD-Loss across all timesteps (`--fd-max-t 1000`) |
| **Step 5** | PixelDiT-Base | `base_cross_noise` | $\mathcal{L}_{I2SB} + \lambda_{FD} \mathcal{L}_{FD}$ | Adds Timestep Truncation (`--fd-max-t 500`) to preserve anatomy and HU values |
| **Step 6** | PixelDiT-Base | `base_cross_noise` | $\mathcal{L}_{I2SB} + \lambda_{FD} \mathcal{L}_{FD} + \lambda_{\text{charb}} \mathcal{L}_{\text{charb}}$ | Adds Charbonnier Loss (`--charb-loss-weight`, `--charb-max-t`) on predicted $\hat{x}_0$ to balance pixel fidelity (PSNR/SSIM) and perceptual distribution (FID/FRD) |

---

## Step-by-Step Training Guide

### Step 0: [Prerequisite] Compute Reference Statistics (Run ONCE)

Before training Steps 4–6, extract and save reference feature distributions $(\mu_{ref}, \Sigma_{ref})$ across the 5 target domains:

```bash
# Single GPU
python compute_fd_stats.py \
    --dataset-dir /workspace/changyong/07.LDCT2NDCT/data/changyong_dataset \
    --split       train \
    --dino-model  dinov2_vitb14 \
    --output      data/fd_stats/target_5domains_dinov2b14.npz

# Multi-GPU (torchrun)
torchrun --nproc_per_node=2 compute_fd_stats.py \
    --dataset-dir /workspace/changyong/07.LDCT2NDCT/data/changyong_dataset \
    --split       train \
    --dino-model  dinov2_vitb14 \
    --output      data/fd_stats/target_5domains_dinov2b14.npz
```

---

### Step 1 to 6: Training Commands

All training steps can be managed via `scripts/run_train.sh`:

```bash
bash scripts/run_train.sh
```

#### Step 4 Execution (Target-Conditioned FD-Loss, All Timesteps)

```bash
# Fine-tune from Step 3 checkpoint
python train.py \
    --dataset-dir        /workspace/changyong/07.LDCT2NDCT/data/changyong_dataset \
    --corrupt            multi_domain \
    --num-dose-attrs     2 \
    --num-kernel-attrs   3 \
    --n-gpu-per-node     2 \
    --master-port        4574 \
    --clip-denoise \
    --cond-x1 \
    --batch-size         64 \
    --microbatch         4 \
    --lr                 1e-4 \
    --lr-gamma           0.99 \
    --lr-step            1000 \
    --ema                0.99 \
    --hidden-size        768 \
    --pixel-hidden-size  16 \
    --patch-depth        12 \
    --pixel-depth        2 \
    --num-groups         12 \
    --patch-size         16 \
    --embedding-mode     base_cross_noise \
    --noise-feat-dim     20 \
    --feat-loss-weight   0.0 \
    --dino-model         dinov2_vitb14 \
    --fd-loss-weight     1.0 \
    --fd-loss-interval   1 \
    --fd-max-t           1000 \
    --fd-stats-path      data/fd_stats/target_5domains_dinov2b14.npz \
    --fd-ema-beta        0.999 \
    --fd-eigvalsh \
    --fd-norm-eps        0.01 \
    --ckpt               step3_i2sb_base_cross_noise_RTX3090 \
    --start-itr          200000 \
    --num-itr            250000 \
    --name               step4_i2sb_base_cross_noise_fd1.0_RTX3090
```

#### Step 5 Execution (+ Timestep Hard Truncation)

```bash
# Restrict FD-Loss to t <= 500 (aligned with NFE=2 final evaluation)
python train.py \
    --dataset-dir        /workspace/changyong/07.LDCT2NDCT/data/changyong_dataset \
    --corrupt            multi_domain \
    --num-dose-attrs     2 \
    --num-kernel-attrs   3 \
    --n-gpu-per-node     2 \
    --master-port        4575 \
    --clip-denoise \
    --cond-x1 \
    --batch-size         64 \
    --microbatch         4 \
    --lr                 1e-4 \
    --lr-gamma           0.99 \
    --lr-step            1000 \
    --ema                0.99 \
    --hidden-size        768 \
    --pixel-hidden-size  16 \
    --patch-depth        12 \
    --pixel-depth        2 \
    --num-groups         12 \
    --patch-size         16 \
    --embedding-mode     base_cross_noise \
    --noise-feat-dim     20 \
    --feat-loss-weight   0.0 \
    --dino-model         dinov2_vitb14 \
    --fd-loss-weight     0.1 \
    --fd-loss-interval   1 \
    --fd-max-t           500 \
    --fd-stats-path      data/fd_stats/target_5domains_dinov2b14.npz \
    --fd-ema-beta        0.999 \
    --fd-eigvalsh \
    --fd-norm-eps        0.01 \
    --ckpt               step3_i2sb_base_cross_noise_RTX3090 \
    --start-itr          200000 \
    --num-itr            250000 \
    --name               step5_i2sb_base_cross_noise_fd0.1_maxt500_RTX3090
```

#### Step 6 Execution (+ Charbonnier Pixel Reconstruction Loss)

```bash
# Balance perceptual distribution (FD-Loss) and pixel fidelity (Charbonnier Loss)
python train.py \
    --dataset-dir        /workspace/changyong/07.LDCT2NDCT/data/changyong_dataset \
    --corrupt            multi_domain \
    --num-dose-attrs     2 \
    --num-kernel-attrs   3 \
    --n-gpu-per-node     2 \
    --master-port        4577 \
    --clip-denoise \
    --cond-x1 \
    --batch-size         64 \
    --microbatch         4 \
    --lr                 1e-4 \
    --lr-gamma           0.99 \
    --lr-step            1000 \
    --ema                0.99 \
    --hidden-size        768 \
    --pixel-hidden-size  16 \
    --patch-depth        12 \
    --pixel-depth        2 \
    --num-groups         12 \
    --patch-size         16 \
    --embedding-mode     base_cross_noise \
    --noise-feat-dim     20 \
    --feat-loss-weight   0.0 \
    --dino-model         dinov2_vitb14 \
    --fd-loss-weight     0.1 \
    --fd-loss-interval   1 \
    --fd-max-t           500 \
    --charb-loss-weight  0.2 \
    --charb-max-t        1000 \
    --fd-stats-path      data/fd_stats/target_5domains_dinov2b14.npz \
    --fd-ema-beta        0.999 \
    --fd-eigvalsh \
    --fd-norm-eps        0.01 \
    --ckpt               step3_i2sb_base_cross_noise_RTX3090 \
    --start-itr          200000 \
    --num-itr            250000 \
    --name               step6_i2sb_base_cross_noise_fd0.1_maxt500_charb0.2_maxt1000_RTX3090
```

### Key Training Arguments

| Argument | Default | Description |
|---|---|---|
| `--embedding-mode` | `base_cross_noise` | Domain conditioning mode (`base`, `base_cross`, `base_cross_noise`) |
| `--noise-feat-dim` | `20` | Dimension of input Haar wavelet noise feature |
| `--feat-loss-weight` | `0.5` | REPA loss weight (set to `0.0` in Steps 1–6 to disable REPA and preserve PSNR/SSIM) |
| `--fd-loss-weight` | `0.0` | Weight for Target-Conditioned FD-Loss (e.g., `1.0` in Step 4, `0.1` in Step 5, `0.1` in Step 6) |
| `--fd-stats-path` | `None` | Path to reference statistics `.npz` file |
| `--fd-ema-beta` | `0.999` | Exponential moving average decay for FD statistics tracking |
| `--fd-eigvalsh` | `False` | Enable precomputed $\Sigma_{ref}^{1/2}$ for $\sim 8\times$ faster eigenvalue trace computation |
| `--fd-norm-eps` | `0.01` | Normalization epsilon: $\mathcal{L}_{FD} = \text{FD} / (\text{FD} + \epsilon) \in [0, 1)$ |
| `--fd-max-t` | `500` | Timestep hard truncation upper bound (`1000` in Step 4, `500` in Steps 5–6); timesteps $> t_{max}$ use only diffusion MSE loss |
| `--charb-loss-weight` | `0.0` | Weight for Charbonnier pixel reconstruction loss on predicted $x_0$ (e.g., `0.2`–`1.0` in Step 6) |
| `--charb-max-t` | `500` | Maximum timestep index to apply Charbonnier loss (e.g., `1000` for full-timestep pixel anchoring in Step 6) |
| `--charb-eps` | `1e-3` | Epsilon constant for Charbonnier loss: $\sqrt{(x - y)^2 + \epsilon^2}$ |
| `--hidden-size` | `1152` | PixDiT patch stream context dimension (Base: `768`, Large: `1024`, XLarge: `1152`) |
| `--patch-depth` | `12` | Number of patch-level `AugmentedDiTBlock` layers (Base: `12`, Large: `22`) |
| `--pixel-depth` | `2` | Number of pixel-level `PiTBlock` layers (Base: `2`, Large: `4`) |
| `--num-groups` | `16` | Attention heads; must divide `--hidden-size` (Base: `12`, Large: `16`) |
| `--batch-size` | `16` | Global batch size across GPUs (`64` in ablation scripts) |
| `--microbatch` | `1` | Microbatch size per GPU step (`4` in Base ablation scripts) |

---

## Sampling / Inference

Execute DDPM sampling on the evaluation/test split:

```bash
bash scripts/run_sample.sh
```

**Manual execution example:**
```bash
python sample.py \
    --dataset-dir    /workspace/changyong/07.LDCT2NDCT/data/changyong_dataset \
    --ckpt           step6_i2sb_base_cross_noise_fd0.01_maxt500_charb1.0_maxt1000_RTX3090 \
    --load-itr       250000 \
    --pair-defs      "Quarter,B45f:Quarter,B30f" "Quarter,B60f:Quarter,B30f" "Quarter,B60f:Quarter,B45f" \
                     "Full,B45f:Full,B30f" "Full,B60f:Full,B30f" "Full,B60f:Full,B45f" \
                     "Quarter,B30f:Full,B30f" "Quarter,B45f:Full,B45f" "Quarter,B60f:Full,B60f" "Quarter,B60f:Full,B30f" \
    --n-gpu-per-node 1 \
    --batch-size     1 \
    --nfe            2 \
    --clip-denoise
```

### Output Structure

```
results/{ckpt_name}/
└── samples_corrected_nfe{N}_clip_iter{M}/
    └── {task_name}/           # e.g., Quarter_B30f_to_Full_B30f
        └── {group_name}/      # e.g., WBCT_Chest
            └── {patient_id}/
                ├── {slice}_source.png        # Source image (LDCT / Sharp)
                ├── {slice}_target.png        # Ground-truth target (NDCT / Soft)
                └── {slice}_target_recon.png  # Restored reconstruction
```

---

## Quantitative Evaluation

Evaluate image quality metrics across all 10 restoration tasks:

```bash
python evaluate_metrics.py \
    --results_dir     results \
    --experiment_name step6_i2sb_base_cross_noise_fd0.01_maxt500_charb1.0_maxt1000_RTX3090 \
    --samples_dir     samples_corrected_nfe2_clip_iter250000
```

### Metrics Computed

| Metric | Level | Description |
|---|---|---|
| **PSNR** | Per-slice & per-task | Peak Signal-to-Noise Ratio (dB) in normalized HU space |
| **SSIM** | Per-slice & per-task | Structural Similarity Index |
| **FID** | Per-task (pooled) | Fréchet Inception Distance evaluating perceptual feature distribution |
| **FRD** | Per-task (pooled) | Fréchet Radiomics Distance evaluating clinically relevant CT texture & shape features |

The console summary prints per-task mean ± std (PSNR to 2 decimal places, SSIM to 4 decimal places, FID/FRD to 3 decimal places) along with an overall `Average (All Tasks)` row. Outputs are automatically saved to `results/{experiment_name}/{samples_dir}/evaluation_results/`:
* `metrics_slice_level.csv`: Detailed slice-by-slice metric records.
* `metrics_task_level.csv`: Summary aggregated mean and standard deviation per task.

---

## File Structure

```
i2sb_pixeldit_multidomain/
│
├── .gitignore                   # Ignore checkpoints, logs, cache, and local artifacts
├── train.py                     # Main training entry point
├── sample.py                    # Multi-domain sampling & inference entry point
├── evaluate_metrics.py          # Metric evaluation script (PSNR, SSIM, FID, FRD)
├── compute_fd_stats.py          # 5-domain reference statistics precomputation
├── distributed_util.py          # Multi-GPU / DDP utility module
├── logger.py                    # Logging utility (TensorBoard / WandB)
├── requirements.txt
│
├── i2sb/                        # Core I2SB framework
│   ├── runner.py                # Training loop, evaluation, checkpointing, FD routing & Charbonnier loss
│   ├── fd_loss.py               # FeatureQueue, MultiDomainFeatureQueue, differentiable FD loss
│   ├── network.py               # PixDiTNet: I2SB model wrapper
│   ├── diffusion.py             # Schrödinger bridge forward process & sampling steps
│   ├── ckpt_util.py             # Checkpoint I/O utilities
│   └── util.py                  # Dataloader and optimizer setup helpers
│
├── pixdit_core/                 # PixelDiT architecture
│   ├── pixeldit_c2i.py          # Dual-stream PixelDiT backbone
│   └── modules.py               # AugmentedDiTBlock, PiTBlock, NoiseAdaptiveMultiDomainEmbedder
│
├── dataset/
│   └── dataset.py               # Multi-domain CT dataset loader & pair resolution
│
└── scripts/
    ├── run_train.sh             # Training execution script (Step 1 to Step 6)
    └── run_sample.sh            # Sampling execution script
```

---
