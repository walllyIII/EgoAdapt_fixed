# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

EgoAdapt implements a 3-stage training pipeline for adaptive multisensory distillation and policy learning for egocentric perception (ICCV 2025). A student network φ learns from teacher models via knowledge distillation, then policy networks π learn which modalities to use at inference time.

## Commands

### Smoke test (no real data required)
```bash
python run_smoke_test.py                  # CPU, tiny model
python run_smoke_test.py --device cuda    # GPU
python run_smoke_test.py --d 256 --B 4   # Full-size model
```

### Debug training (fast, CPU, ~1-2 min)
```bash
python train_all.py --cfg configs/debug.yaml
```

### Full training
```bash
python train_all.py --cfg configs/default.yaml
# With config overrides:
python train_all.py --cfg configs/default.yaml train.stage1.epochs=50 model.d=256
# Resume from checkpoint:
python train_all.py --cfg configs/default.yaml ckpt.resume=checkpoints/stage1_e10.pt
# Skip to stage 2 with existing φ checkpoint:
python train_all.py --cfg configs/default.yaml --start_stage 2 --ckpt_phi checkpoints/stage1_final.pt
```

### Evaluation
```bash
python evaluate.py --cfg configs/debug.yaml
python evaluate.py --cfg configs/default.yaml --ckpt checkpoints/stage3_final.pt --task ar
python evaluate.py --cfg configs/default.yaml --tau 0.05   # adjust inference temperature
```

### Linting (dev extras)
```bash
black .
isort .
```

## Architecture

### Three-Stage Training Pipeline

**Stage 1 — Cross-Modal Feature Distillation (`train/stage1_cfd.py`):**
Trains student φ (`CrossModalStudentPhi`) using `cfd_loss = α·L_KD + (1-α)·CE + β·L1` against frozen teacher models.

**Stage 2 — Policy Learning (`train/stage2_policy_ar.py`, `train/stage2_policy_avloc_ba.py`):**
Freezes φ and trains policy networks π using Gumbel-Softmax to learn binary keep/drop decisions per modality. Temperature `tau` is annealed from 1.0→0.1 (cosine) during training.

**Stage 3 — Joint Finetuning (`train/stage3_joint.py`):**
Unfreezes both φ and π for end-to-end joint optimization.

### Key Models

- **`CrossModalStudentPhi`** (`models/fusion.py`): The main student network combining `VisionEncoder`, `AudioEncoder`, `BehaviorEncoder` → `LateFusionHead`. Returns `{z_phi, logits, z_v, z_a, z_b}`.
- **`PolicyNetAR`** (`models/policy_pi_ar.py`): TeMPLe-style **audio-driven** temporal keyframe selector (paper: "audio previewing"). Fed the per-frame audio feature `z_a`, it runs MHA+RCNN handshaking + LSTM and a single Gumbel-Softmax head emits one keep/drop decision **per frame** (`frame_mask` of shape `(B, T)`), not per modality. Modality on/off gating is `PolicyNetASL_BA`'s job (ASL/BA). Efficiency uses `lambda_frame` (= visual cost λ_visual) penalising the squared fraction of frames kept.
- **`TemporalKeyframeHead`** (`models/fusion.py`): The AR **recognizer**. Takes the per-frame joint tokens `z_phi` as a `(B, T, d)` sequence + `PolicyNetAR`'s `frame_mask`, runs masked temporal self-attention over the KEPT keyframes (dropped frames excluded via key-padding mask), mask-pools, and classifies verb + noun. This is what makes keyframe selection change the prediction — the old AR path averaged **independent** per-frame logits, so the mask only reweighted near-identical vectors and could not move the argmax (policy gave no accuracy gain; paper's "w/o TeMPLe→+TeMPLe" jump was unreachable). It is a **separate top-level module** (not inside φ) so its gradients all-reduce under DDP; trained in Stage 1 (all-frames distillation), frozen in Stage 2 (policy backprops through its mask-pool), jointly finetuned in Stage 3. Persisted as `stageN_recog_*.pt`; `evaluate.py --ckpt_recog` / `train_all.py --ckpt_recog` load it. **Adding it makes pre-existing φ checkpoints incompatible for AR — retrain from Stage 1.**
- **`TIMTeacher`** (`models/teachers/tim_teacher.py`): Wraps external TIM submodule; falls back to random logits if TIM not installed.
- **`SWLTeacherLite`** (`models/teachers/swl_teacher_lite.py`): Multi-head cross-modal attention teacher for BA/ASL tasks.

### Configuration System

YAML configs loaded via `utils/config.py` into `DotDict` (attribute access: `cfg.train.stage1.lr`). CLI overrides use `key=value` syntax and are applied on top of YAML. `configs/debug.yaml` overrides `configs/default.yaml` for fast CPU testing.

### Data

Real datasets (EPIC-KITCHENS, EasyCom, AEA) are not included. `data/datasets.py` provides stub classes (`EPICKitchensStub`, `EasyComStub`) that generate random tensors with the correct shapes — all training and testing works without real data.

### Critical Bug Notes

This repo contains fixes for 10+ PyTorch compatibility issues from the original. Key patterns to maintain:
- Always call `optimizer.zero_grad()` **before** the forward pass, never after
- Use `KLDivLoss(reduction='batchmean')` not the deprecated default
- Pass `map_location` to all `torch.load()` calls
- Use `tau=` keyword argument in `F.gumbel_softmax()`
