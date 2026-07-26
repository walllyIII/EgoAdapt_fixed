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
- **`TemporalKeyframeHead`** (`models/fusion.py`): The AR **recognizer**, used only in **"fixed" mode** (see below). Takes the per-frame joint tokens `z_ar` as a `(B, T, 2d)` sequence + `PolicyNetAR`'s `frame_mask`, runs masked temporal self-attention over the KEPT keyframes (dropped frames excluded via key-padding mask), mask-pools, and classifies verb + noun. This is what makes keyframe selection change the prediction — the paper-literal AR path averages **independent** per-frame logits, so the mask only reweights near-identical vectors and cannot move the argmax (policy gives no accuracy gain; paper's "w/o TeMPLe→+TeMPLe" jump is unreachable — this is a known, intentional property of "paper" mode, not a bug). It is a **separate top-level module** (not inside φ) so its gradients all-reduce under DDP; trained in Stage 1 (all-frames distillation), frozen in Stage 2 (policy backprops through its mask-pool), jointly finetuned in Stage 3. Persisted as `stageN_recog_*.pt`; `evaluate.py --ckpt_recog` / `train_all.py --ckpt_recog` load it. **Checkpoints trained in one mode are not meaningfully comparable to the other for AR — retrain from Stage 1 when switching modes.**
- **`TIMTeacher`** (`models/teachers/tim_teacher.py`): Wraps external TIM submodule; falls back to random logits if TIM not installed.
- **`SWLTeacherLite`** (`models/teachers/swl_teacher_lite.py`): Multi-head cross-modal attention teacher for BA/ASL tasks.

### Paper mode vs. fixed mode (AR recognition path)

This repo can run in two switchable AR-recognition modes, controlled by `model.use_recognizer_head` and `loss.paper_efficiency_gate` (both read by `train_all.py` / `evaluate.py`):

| | **fixed** (`configs/default.yaml`, default) | **paper** (`configs/paper.yaml`) |
|---|---|---|
| `model.use_recognizer_head` | `true` | `false` |
| `model.visual_feat_dim` | `2048` (AR reads pre-extracted OmniVore features) | `0` (AR reads raw pixels via `VisionEncoder`/FasterNet, matching paper Supp.) |
| `loss.paper_efficiency_gate` | `false` (smooth: `L_pi = gamma*CE + Σλ_k·frac_kept_k²`) | `true` (literal Eq. 9: `L_pi = CE + Σλ_k·C_k`, `C_k` gated by per-sample correctness) |
| `model.tsm` | unset (AR reads OmniVore features — the pixel encoder is unused for AR) | `true` (TSM inside the FasterNet blocks) |
| AR recognizer | `TemporalKeyframeHead` — separate Transformer over kept keyframes | none — mask-pool of per-frame φ logits (paper §3.2 literal) |
| Known behavior | keyframe selection changes the prediction (non-paper fix) | keyframe selection changes the prediction **only because of TSM** (see below); with `model.tsm: false` it cannot |

### Why paper mode needs TSM (`model.tsm`)

The paper-literal AR head is `argmax_c Σ_t m_t·f(I_t,A_t)_c / Σ_t m_t` over **per-frame**
φ logits. That function is *permutation-invariant in t* — shuffling the frames leaves the
output bit-identical — so it cannot separate EPIC's reversal verbs (open/close, put/take,
insert/remove, turn-on/turn-off), whose frame **sets** are near-identical and differ only
in **order**, and no frame subset the policy picks can move the argmax. This is a property
of the published design, not an implementation bug.

`models/temporal_shift.py` inserts TSM (Lin, Gan & Han, ICCV 2019) into each
`FasterNetBlock`'s residual branch: 1/8 of channels shift forward in time, 1/8 backward,
3/4 stay put. It adds **zero parameters and zero MACs** (verified — a `tsm=False`
state_dict loads into a `tsm=True` model with `strict=True`), so the paper's
GMACs/Params/Energy columns are unaffected, and it preserves the paper's "per-frame 2D CNN
+ temporal average consensus" structure — that is literally TSM's own architecture.

**TSM requires the batched call.** φ must be given a `(B*T, …)` batch with `n_segment=T`;
a per-frame Python loop would shift each frame against zero padding. `train/stage{1,2,3}*.py`
and `evaluate.py` all pass `n_segment=T`. With `n_segment=None` the shift is a no-op, which
is what keeps the genuinely single-frame ASL/BA paths unchanged.

### Other AR-path corrections (all active in `configs/paper.yaml`)

- **`model.audio_feat_dim: 2304`** — routes EPIC's *pooled* AuditorySlowFast embedding to
  `AudioFeatEncoder` (MLP) instead of `AudioEncoder`'s Conv1d stack. A pooled embedding's
  axis indexes feature channels, not time, so convolution imposes a locality prior that
  does not exist. Dispatch is by last-dim size, so EasyCom/AEA's length-128 waveform strips
  still reach the Conv1d encoder. **This adds parameters → changes the state_dict → retrain.**
- **TSN sparse sampling** (`SequenceDatasetWrapper`) — T chunks, random position per chunk
  at train / chunk centre at eval, replacing a fixed grid that was identical every epoch.
- **Clip-consistent spatial augmentation** (`EPICKitchensDataset.sample_aug` / `_transform`) —
  one random-resized-crop + flip draw shared by all T frames of a clip (per-frame draws
  would inject fake camera motion for TSM to model). Eval uses resize-short-side + centre
  crop; the previous code squashed the native 456×256 frame into a square.
- **`model.ar_use_behavior: false`** — AR fuses `[z_v, z_a]` only. The AR dataloader feeds
  `B = zeros`, so `z_b = BehaviorEncoder(0)` is a **learned constant** (zero variance
  across samples); averaging it into `z_phi` as 1 of 3 tokens scales the informative part
  by 2/3. Measured effect: z_phi's between-sample std rises 0.357 → 0.533. No parameter
  shape depends on the token count, so this is checkpoint-compatible.
- **`loss.T: 4.0`** — KD temperature. The paper's literal value is 1.0, at which the
  teacher's softmax over 97/300 classes is near-one-hot and `L_KD` degenerates into a
  second CE term, wasting the 90% of the gradient that `alpha=0.90` assigns to it. A
  hyperparameter, not an architecture change.
- **`loss.label_smoothing: 0.1`** — on the student's hard-label CE only; the KD term keeps
  the teacher's un-smoothed soft targets.
- **`train.ema_decay: 0.9998`** — Polyak-averaged weights (`utils/ema.py`). Stage 1/3
  evaluate and checkpoint-select on the EMA weights; saved as `stage{1,3}_ema.pt`.

### Keyframe gating: `train.frame_gating` / `--frame_gating`

Training (Stage 2/3) and evaluation share **one** implementation,
`utils/frame_gating.gated_phi_forward` — verified to produce bit-identical gated
predictions on both sides (max abs diff 0.0). Divergence here would be a silent accuracy
bug, not a crash, which is why it is not duplicated.

Under `compact`, Stage 2/3 sample the policy with `hard=True` (straight-through Gumbel):
the selection is discrete, so the one-hot forward / soft backward is what keeps ∂L/∂mask
reaching the policy through `pool_w`. Dropped frames contribute no loss term and so get
no gradient — the policy re-weights and drops directly, and finds frames worth adding
back through Gumbel sampling noise as `tau` anneals from 1.0. That is the standard trade
for gating that genuinely skips computation.

Stage 3 additionally pools **L_phi** (CFD/KD + feature alignment) over the kept frames
rather than all T, so φ is distilled toward the prediction that actually ships.



`utils/efficiency.py` always billed AR as if only the kept frames were encoded
(`frames_v = frames_fuse = T · frame_util`, `frames_a = T` because audio previews every
frame). `evaluate_ar` now actually behaves that way:

1. `phi.encode_audio` runs on all T frames → the policy picks keyframes.
2. `_compact_kept_frames` left-packs each sample's kept indices (temporal order
   preserved, right-padded, `valid` mask).
3. `phi.encode_vision` / `phi.fuse` run on the compacted subsequence with
   `n_segment=K`, so TSM shifts across the frames that were actually kept.

`--frame_gating mask` restores the old path (encode all T, down-weight dropped frames in
the pool). The two are **bit-identical when `model.tsm: false`** — verified — and differ
by ~7% in feature magnitude when TSM is on, because `mask` lets a dropped frame leak into
a kept frame's features through the shift. Only `compact` matches the reported GMACs.

A row where the policy keeps zero frames falls back to keeping all T; the *effective*
mask is what `util_frames` reports, so the fallback is billed rather than hidden.

`compact` is the default for both AR modes, in training and evaluation.
**Checkpoints trained before this change saw full-T masked input**, so evaluating them
with `compact` is a train/test mismatch — use `--frame_gating mask` for those, or
retrain from Stage 1 (which is what `configs/paper.yaml` now does).

Params are also now task-accurate: φ is a shared trunk holding *both* vision encoders,
*both* audio encoders and `align_proj` (a Stage-1/3 distillation-loss module, dead at
inference). `measure_efficiency` subtracts whatever the task does not execute, and skips
`behavior_enc` entirely when `ar_use_behavior` is false.
- **`train.lr_schedule: cosine`** — linear warmup + cosine decay in Stage 1 and 3 (was a
  constant LR). Stage 2 is policy-only and stays constant, governed by the tau anneal.
- **`model.vision_backbone` + `model.pretrained_vision`** — ImageNet init for the AR
  pixel trunk. `VisionEncoder` is FasterNet-*inspired*, not FasterNet: widths
  32/64/128/256 and depths 1/2/2/1 match no official variant (T0 is 40 / 1,2,8,2), and
  key names differ entirely (`embed.0.weight` vs `patch_embed.proj.weight`), so **no
  released checkpoint can load into it**. Set `vision_backbone: fasternet_t0` to build
  the real FasterNet via `models/fasternet_backbone.py` (needs
  `git clone https://github.com/JierunChen/FasterNet external/FasterNet`); TSM is
  injected into its blocks the same way. Validate with `python verify_fasternet.py
  --ckpt <path>` before training — it checks key match, feature quality, the MACs delta
  under this repo's own counter, and that TSM survived the swap. Pair with
  `train.backbone_lr_mult: 0.1`. This is the largest remaining single gain in paper mode.

Both modes are implemented side by side in `models/fusion.py`, `train/stage{1,2,3}*.py`, `losses/distillation.py`, and `evaluate.py` — `recognizer=None` / `paper_gate=True` select the paper path, with no other code changes required. When starting a *new* research contribution that targets this gap (e.g. a different way to make policy selection actually affect AR accuracy), start from `configs/paper.yaml` as the honest baseline, not `configs/default.yaml`.

### ASL/BA visual temporal modelling: `model.ab_temporal` (branch `upgrade/ab`)

A three-rung ladder for the **ASL/BA** visual path. **AR is unaffected at every
setting** — this branch is deliberately independent of `upgrade/ar`.

| `model.ab_temporal` | what φ's vision encoder does | needs training? |
|---|---|---|
| `none` (default) | plain per-frame FasterNet — the pre-AdaFuse baseline | no |
| `tsm` | zero-parameter TemporalShift (Lin et al., ICCV 2019) activated by passing `n_segment=T` | **no** — φ is already trained with `tsm: true` on EPIC and TSM is param-free, so this rung runs on an existing `stage1_final.pt`. It is still a *zero-shot transfer* of a shift learned on EPIC to EasyCom/AEA; a drop here is not evidence TSM does not help. Compare after Stage 3. |
| `adafuse` | TSM **+** channel-wise keep/reuse (AdaFuse, Meng et al., ICLR 2021, arXiv:2102.05775) | yes — Stage 2 learns the policy on a frozen φ, Stage 3 co-adapts φ with it |

`model.tsm: true` is required for `tsm`/`adafuse`; the mismatch **raises** rather than
degrading quietly, because silently running rung 2 as rung 1 produces a plausible number
for the wrong configuration.

**Two deliberate deviations from AdaFuse** (`models/adafuse.py` documents both):
- **c-only** — the paper's third `skip` branch (zero the channel) is dropped: it exists
  only to save more FLOPs and is destructive. Consequence: `keep` weakly dominates
  `reuse` under a pure task loss, so `loss.lambda_channel` (→
  `losses.channel_efficiency_loss`, ramped from 0 over the first 30% of the stage) is
  **required**, not optional — without it the policy collapses to recomputing everything.
- **fusion at the residual output (width C), not the paper's 4C mid-block tensor.**
  `FasterNetBlock` is `PConv → pw_exp(C→4C) → BN → ReLU → pw_prj(4C→C) → +x`; the
  structurally matching point is `pw_prj`'s output. 4× smaller cache, and the theoretical
  MAC saving is identical either way. `model.adafuse_point: expanded` restores the
  paper's position for ablation.

**Efficiency accounting.** The forward is dense and the saving is analytic — the same
convention AdaFuse itself uses (it reports theoretical FLOPs; sparse channel kernels are
slower on current hardware) and the same one this repo already applies to modality
gating. `utils/efficiency.adafuse_gated_mac_share` **measures** the scalable share
instead of hardcoding it, because it depends on `adafuse_blocks`, `adafuse_point` and
the input resolution. At 224² it is **0.431**, so encoder saving = `0.431 × (1 − keep)`:
17% at keep=0.6, 26% at keep=0.4, 43% at keep=0. Controller cost: **+0.056M params**.
Note a saving is invisible when `util_vision → 0` — the modality policy already turned
the encoder off, so there is nothing left to save.

**DDP.** The per-block policies live in a separate top-level `AdaFuseController`, not
inside φ (same reasoning as `TemporalKeyframeHead`), and blocks reach it through a
one-element **list** (`blk._adafuse_ctrl = [ctrl]`) so `nn.Module.__setattr__` does not
register it as a submodule of φ — its parameters must stay out of φ's `state_dict`.
It is **not** DDP-wrapped: `fuse()` is called from inside `FasterNetBlock.forward`, so
DDP's forward hook never fires. `utils/distributed.allreduce_grads` syncs it by hand
after `backward()`. Checkpoints: `stage{2,3}_adafuse_final.pt`, loaded via
`--ckpt_adafuse` (`train_all.py` / `evaluate.py` / `train_asl_ba.py`).

**Stage 2 no longer wraps the ASL/BA φ forward in `no_grad`** when `adafuse` is on — the
channel policy's Gumbel weights multiply φ's activations, so cutting the graph would
leave the policy driven by the reuse incentive alone. φ's parameters are now frozen
**explicitly** (`requires_grad_(False)`) in `run_stage2` and restored for Stage 3;
freezing by `no_grad` alone would have let φ accumulate grads no optimizer clears.

**Stage 3 now trains ASL/BA** (`run_stage3(..., train_tasks=...)`), which is the only
point in the pipeline where φ is trainable *and* EasyCom/AEA data is in play.
`train_step_joint` accepts `teacher_logits_seq=None` and drops the CFD term entirely for
those tasks rather than distilling against a placeholder.

Validate with `python verify_adafuse.py` before any run that touches this path. Every
check there guards a **silent** failure (wrong fold layout, contaminated baseline rung,
cut gradient, soft decisions at eval, leaked state_dict) — none of them crash training.

### Configuration System

YAML configs loaded via `utils/config.py` into `DotDict` (attribute access: `cfg.train.stage1.lr`). CLI overrides use `key=value` syntax and are applied on top of YAML — `evaluate.py` accepts them too, so one config can be swept across `model.ab_temporal=none|tsm|adafuse` without editing YAML. Each config file is standalone (no inheritance) — `configs/debug.yaml` is a fast CPU config, `configs/default.yaml` is the full "fixed" run, `configs/paper.yaml` is the strict paper-reproduction run (see above).

### Data

Real datasets (EPIC-KITCHENS, EasyCom, AEA) are not included. `data/datasets.py` provides stub classes (`EPICKitchensStub`, `EasyComStub`) that generate random tensors with the correct shapes — all training and testing works without real data.

### Critical Bug Notes

This repo contains fixes for 10+ PyTorch compatibility issues from the original. Key patterns to maintain:
- Always call `optimizer.zero_grad()` **before** the forward pass, never after
- Use `KLDivLoss(reduction='batchmean')` not the deprecated default
- Pass `map_location` to all `torch.load()` calls
- Use `tau=` keyword argument in `F.gumbel_softmax()`
