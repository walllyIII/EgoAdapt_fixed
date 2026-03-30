# EgoAdapt — Fixed Reproduction

> **Original paper:** [EgoAdapt: Adaptive Multisensory Distillation and Policy Learning for Efficient Egocentric Perception](https://arxiv.org/pdf/2506.21080) — ICCV 2025  
> **Original repo:** https://github.com/schowdhury671/EgoAdapt  
> **This fork:** Fully fixed for reproducible local deployment.

---

## What Was Broken → What Was Fixed

| File | Bug | Fix |
|---|---|---|
| `losses/distillation.py` | `KLDivLoss` used deprecated `size_average=False` | `reduction='batchmean'` (required for correct KD scaling) |
| `losses/distillation.py` | Policy loss function named `sum` — shadows Python builtin | Renamed to `policy_efficiency_loss` |
| `models/policy_pi_ar.py` | `torch.autograd.Variable()` wrapper (removed in PyTorch ≥ 1.9) | Removed entirely — tensors are differentiable by default |
| `models/policy_pi_ar.py` | `F.gumbel_softmax` called without `tau=` kwarg | Fixed: `F.gumbel_softmax(logits, tau=tau, hard=hard, dim=-1)` |
| `models/teachers/tim_teacher.py` | `torch.load()` missing `map_location` — crashes on CPU-only machine | Added `map_location=device` |
| `models/teachers/swl_teacher_lite.py` | `torch.einsum` shape mismatch in multi-head attention | Replaced with explicit `torch.matmul` with correct head splitting |
| `train/stage1_cfd.py` | `optimizer.zero_grad()` called **after** forward pass | Moved **before** forward — critical gradient correctness bug |
| `utils/schedulers.py` | `anneal_tau` could produce `tau ≤ 0` → `NaN` in Gumbel-Softmax | Added `max(tau_end, ...)` clamp |
| All packages | Missing `__init__.py` files | Added proper imports for all sub-packages |

---

## Directory Structure

```
egoadapt/
├── models/
│   ├── encoders.py               # VisionEncoder, AudioEncoder, BehaviorEncoder
│   ├── fusion.py                 # CrossModalStudentPhi (student φ)
│   ├── policy_pi_ar.py           # Policy π for Action Recognition
│   ├── policy_pi_avloc_ba.py     # Policy π for ASL + BA
│   └── teachers/
│       ├── tim_teacher.py        # TIM teacher wrapper (AR)
│       └── swl_teacher_lite.py   # SWL-inspired teacher (BA/ASL)
├── losses/
│   └── distillation.py           # KD + CE + L1 alignment + policy efficiency
├── train/
│   ├── stage1_cfd.py             # φ training (teacher→student distillation)
│   ├── stage2_policy_ar.py       # π training (AR)
│   ├── stage2_policy_avloc_ba.py # π training (ASL + BA)
│   └── stage3_joint.py           # Joint finetuning
├── data/
│   └── datasets.py               # Stub loaders (EPIC / EasyCom / AEA)
├── utils/
│   ├── config.py                 # YAML config + CLI overrides
│   ├── logger.py                 # CSV + stdout logger
│   ├── schedulers.py             # Temperature annealing, LR schedules
│   ├── optim.py                  # AdamW builders
│   └── ckpt.py                   # Checkpoint save / load / resume
├── configs/
│   ├── default.yaml              # Full training config
│   └── debug.yaml                # Fast CPU debug config
├── train_all.py                  # 🚀 Single launcher for all 3 stages
├── evaluate.py                   # Evaluation + modality utilisation
├── run_smoke_test.py             # End-to-end test (no real data needed)
└── setup.py
```

---

## 1 — Install

```bash
# Clone the repo
git clone https://github.com/schowdhury671/EgoAdapt egoadapt
cd egoadapt

# Drop in the fixed files (overwrite originals)
# (copy all files from this zip into the repo)

# Create virtual environment
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# Install PyTorch — pick your platform:
# CPU only:
pip install torch torchvision torchaudio

# CUDA 12.1:
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Install EgoAdapt
pip install pyyaml          # for config loading
pip install -e .

# Optional: real TIM teacher
git submodule add https://github.com/JacobChalk/TIM external/TIM
pip install -e external/TIM
```

---

## 2 — Smoke Test (no data required)

Verifies all forward/backward passes work end-to-end with random tensors:

```bash
python run_smoke_test.py                   # CPU, tiny model
python run_smoke_test.py --device cuda     # GPU
python run_smoke_test.py --d 256 --B 4    # full-size model
```

Expected output:
```
EgoAdapt smoke test — device=cpu  d=64  B=2  T=4
────────────────────────────────────────────────────────────
  STAGE 1 — Cross-Modal Feature Distillation  (AR / TIM teacher)
────────────────────────────────────────────────────────────
  ✓  s1 step 0: loss=2.3104  kd=0.0023  ce=2.3026  align=0.0075
  ...
  ALL SMOKE TESTS PASSED ✅
```

---

## 3 — Debug Training (fast, CPU)

```bash
python train_all.py --cfg configs/debug.yaml
```

Runs all 3 stages in ~1–2 minutes on CPU with toy data.

---

## 4 — Full Training

```bash
# Stage 1 → 2 → 3 sequentially
python train_all.py --cfg configs/default.yaml

# Override config values inline
python train_all.py --cfg configs/default.yaml train.stage1.epochs=50 model.d=256

# Resume from checkpoint
python train_all.py --cfg configs/default.yaml ckpt.resume=checkpoints/stage1_e10.pt

# Skip straight to Stage 2 (phi already trained)
python train_all.py --cfg configs/default.yaml --start_stage 2 --ckpt_phi checkpoints/stage1_final.pt

# GPU training
python train_all.py --cfg configs/default.yaml train.device=cuda
```

---

## 5 — Evaluation

```bash
# Evaluate all tasks (stub data)
python evaluate.py --cfg configs/debug.yaml

# Evaluate specific task with a checkpoint
python evaluate.py --cfg configs/default.yaml --ckpt checkpoints/stage3_final.pt --task ar

# Adjust inference temperature (lower = harder modality masks)
python evaluate.py --cfg configs/debug.yaml --tau 0.05
```

---

## 6 — Real Data

Replace the stub datasets in `data/datasets.py`:

### EPIC-KITCHENS (AR)
Follow TIM's `feature_extractors/` instructions to extract video/audio features.
Set `data.epic_root` in your config to the feature directory.

### EasyCom (ASL)
Build `(I_seq, A_seq, B_seq)` windows where `B_seq` contains head/gaze unit vectors.
Set `data.easycom_root` in your config.

### AEA (BA)
Similar multi-modal windows with behaviour labels at the final step.
Set `data.aea_root` in your config.

Once data is ready, update `data/datasets.py` to load real files instead of returning `torch.randn(...)`.

---

## 7 — Real TIM Teacher

```python
# In train_all.py, replace:
teacher = TIMTeacher(cfg={"num_classes": 97}, ckpt_path=None, device=device)

# With:
teacher = TIMTeacher(
    cfg={"num_classes": 97},
    ckpt_path="/path/to/tim_checkpoint.pth",
    device=device,
)
```

---

## Citation

```bibtex
@article{chowdhury2025egoadapt,
  title={EgoAdapt: Adaptive Multisensory Distillation and Policy Learning
         for Efficient Egocentric Perception},
  author={Chowdhury, Sanjoy and Biswas, Subrata and Nag, Sayan and
          Nagarajan, Tushar and Murdock, Calvin and Ananthabhotla, Ishwarya and
          Qian, Yijun and Ithapu, Vamsi Krishna and Manocha, Dinesh and Gao, Ruohan},
  journal={arXiv preprint arXiv:2506.21080},
  year={2025}
}
```
