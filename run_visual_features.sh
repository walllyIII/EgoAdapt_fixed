#!/bin/bash
# Extract EPIC-KITCHENS visual features: OmniVore + VideoMAE → merged per-video .npy
# Final output: /mnt/t7/EPIC-KITCHENS_Dataset/epic_visual_features/{train,val}/P01_01.npy  D=2048
#
# RESUMABLE — run this script repeatedly; it will skip only genuinely finished steps.
#
# How completion is decided:
#   omnivore_{train,val}  — Python validates clip_count_mmap.npy (all rows nonzero)
#                           OR features.npy exists (val legacy layout)
#   npy_omni_{train,val}  — per-video file count matches unique video IDs in annotation pkl
#   videomae_{train,val}  — per-video file count matches unique video IDs in annotation pkl
#   merge                 — per-file skip inside data/merge_features_resume.py (no stamp)
#
# Stamp files live in $OUT/.stamps/ and are written only after the check passes.
# To force a step to re-run: rm $OUT/.stamps/<step_name>
set -e

VENV=/run/media/Wallyxc/Elements/egoadapt/.venv/bin/python
EK_FRAMES=/mnt/t7/EPIC-KITCHENS_Dataset/EPIC-KITCHENS
ANNOT=/mnt/t7/EPIC-KITCHENS_Dataset/annotations/EPIC
OUT=/mnt/t7/EPIC-KITCHENS_Dataset/epic_visual_features
OMN_DIR=/run/media/Wallyxc/Elements/egoadapt/external/TIM/feature_extractors/omnivore
VMAE_DIR=/run/media/Wallyxc/Elements/egoadapt/external/TIM/feature_extractors/VideoMAE
VMAE_CKPT=/mnt/t7/EPIC-KITCHENS_Dataset/checkpoints/videomae_epic.pth.tar
EGOADAPT=/run/media/Wallyxc/Elements/egoadapt
STAMPS=$OUT/.stamps

mkdir -p "$OUT/omnivore_raw/train"  "$OUT/omnivore_raw/val"
mkdir -p "$OUT/omnivore/train"      "$OUT/omnivore/val"
mkdir -p "$OUT/videomae/train"      "$OUT/videomae/val"
mkdir -p "$OUT/train"               "$OUT/val"
mkdir -p "$STAMPS"

stamp() { touch "$STAMPS/$1"; }
done_() { [ -f "$STAMPS/$1" ]; }

# ── Helpers ──────────────────────────────────────────────────────────────────
# All check functions only echo a status string and always return 0.
# Callers test the string value — never the exit code — so set -e is never
# triggered by a "not complete" result.

# Validate OmniVore raw extraction: all rows in clip_count_mmap must be nonzero.
# Echoes "complete:<path>", "partial:N/TOTAL", or "missing".
check_omni_raw() {
    local split=$1   # train | val
    $VENV -c "
import numpy as np, os, sys
raw_dir = '$OUT/omnivore_raw/$split'
for candidate in [
    os.path.join(raw_dir, 'features_mmap.npy'),
    os.path.join(raw_dir, 'features', 'features.npy'),
    os.path.join(raw_dir, 'features.npy'),
]:
    if os.path.isfile(candidate):
        cc_path = os.path.join(raw_dir, 'clip_count_mmap.npy')
        if os.path.isfile(cc_path):
            cc = np.load(cc_path, mmap_mode='r')
            nz, total = int((cc > 0).sum()), len(cc)
            print('complete:' + candidate if nz == total else f'partial:{nz}/{total}')
        else:
            print('complete:' + candidate)
        sys.exit(0)
print('missing')
" 2>/dev/null || echo "error"
}

# Extract the feature file path from a "complete:<path>" string.
omni_feat_path() { echo "${1#complete:}"; }

# Validate per-video npy output: file count must match unique video IDs in pkl.
# Echoes "complete:N/N", "partial:N/TOTAL", or "error".
check_npy_dir() {
    local out_dir=$1 pkl=$2
    $VENV -c "
import pandas as pd, os
df = pd.read_pickle('$pkl')
expected = df['video_id'].nunique()
actual   = len([f for f in os.listdir('$out_dir') if f.endswith('.npy')])
print(('complete' if actual >= expected else 'partial') + f':{actual}/{expected}')
" 2>/dev/null || echo "error"
}

# ── Auto-stamp already-complete steps ────────────────────────────────────────
echo "=== Checking existing progress ==="

if ! done_ omnivore_val; then
    status=$(check_omni_raw val)
    if [[ "$status" == complete:* ]]; then
        echo "  [auto-stamp] omnivore_val — $status"
        stamp omnivore_val
    else
        echo "  omnivore_val: $status"
    fi
fi

if ! done_ npy_omni_val; then
    status=$(check_npy_dir "$OUT/omnivore/val" \
        "$ANNOT/EPIC_1_second_validation_feature_times.pkl")
    if [[ "$status" == complete:* ]]; then
        echo "  [auto-stamp] npy_omni_val — $status"
        stamp npy_omni_val
    else
        echo "  npy_omni_val: $status"
    fi
fi

if ! done_ omnivore_train; then
    status=$(check_omni_raw train)
    if [[ "$status" == complete:* ]]; then
        echo "  [auto-stamp] omnivore_train — $status"
        stamp omnivore_train
    else
        echo "  omnivore_train: $status — will re-run extraction"
    fi
fi

if ! done_ npy_omni_train; then
    status=$(check_npy_dir "$OUT/omnivore/train" \
        "$ANNOT/EPIC_1_second_train_feature_times.pkl")
    if [[ "$status" == complete:* ]]; then
        echo "  [auto-stamp] npy_omni_train — $status"
        stamp npy_omni_train
    else
        echo "  npy_omni_train: $status"
    fi
fi

if ! done_ videomae_val; then
    status=$(check_npy_dir "$OUT/videomae/val" \
        "$ANNOT/EPIC_1_second_validation_feature_times.pkl" 2>/dev/null || echo "partial:0/?")
    if [[ "$status" == complete:* ]]; then
        echo "  [auto-stamp] videomae_val — $status"
        stamp videomae_val
    else
        echo "  videomae_val: $status"
    fi
fi

if ! done_ videomae_train; then
    status=$(check_npy_dir "$OUT/videomae/train" \
        "$ANNOT/EPIC_1_second_train_feature_times.pkl" 2>/dev/null || echo "partial:0/?")
    if [[ "$status" == complete:* ]]; then
        echo "  [auto-stamp] videomae_train — $status"
        stamp videomae_train
    else
        echo "  videomae_train: $status"
    fi
fi

echo ""

# ── Step 1a: OmniVore TRAIN ───────────────────────────────────────────────────
if done_ omnivore_train; then
    echo "=== [SKIP] OmniVore TRAIN ==="
else
    export PYTHONPATH=$OMN_DIR
    cd $OMN_DIR
    echo "=== OmniVore TRAIN ==="
    $VENV tools/run_net.py \
      --cfg configs/EPIC-KITCHENS/OMNIVORE_feature.yaml \
      NUM_GPUS 1 \
      OUTPUT_DIR "$OUT/omnivore_raw/train" \
      EPICKITCHENS.VISUAL_DATA_DIR "$EK_FRAMES" \
      EPICKITCHENS.TEST_LIST "$ANNOT/EPIC_1_second_train_feature_times.pkl" \
      TEST.BATCH_SIZE 1 \
      TEST.NUM_FEATURES 1 \
      DATA_LOADER.NUM_WORKERS 0

    # Validate before stamping — refuse to proceed if output is still partial
    omni_status=$(check_omni_raw train)
    if [[ "$omni_status" != complete:* ]]; then
        echo "ERROR: OmniVore TRAIN finished but output is $omni_status — aborting"
        exit 1
    fi
    stamp omnivore_train
fi

# ── Step 1b: OmniVore VAL ─────────────────────────────────────────────────────
if done_ omnivore_val; then
    echo "=== [SKIP] OmniVore VAL ==="
else
    export PYTHONPATH=$OMN_DIR
    cd $OMN_DIR
    echo "=== OmniVore VAL ==="
    $VENV tools/run_net.py \
      --cfg configs/EPIC-KITCHENS/OMNIVORE_feature.yaml \
      NUM_GPUS 1 \
      OUTPUT_DIR "$OUT/omnivore_raw/val" \
      EPICKITCHENS.VISUAL_DATA_DIR "$EK_FRAMES" \
      EPICKITCHENS.TEST_LIST "$ANNOT/EPIC_1_second_validation_feature_times.pkl" \
      TEST.BATCH_SIZE 1 \
      TEST.NUM_FEATURES 1 \
      DATA_LOADER.NUM_WORKERS 0

    omni_status=$(check_omni_raw val)
    if [[ "$omni_status" != complete:* ]]; then
        echo "ERROR: OmniVore VAL finished but output is $omni_status — aborting"
        exit 1
    fi
    stamp omnivore_val
fi

# ── Step 2a: OmniVore → per-video .npy TRAIN ─────────────────────────────────
if done_ npy_omni_train; then
    echo "=== [SKIP] OmniVore make_npy TRAIN ==="
else
    cd $EGOADAPT
    omni_status=$(check_omni_raw train)
    OMNI_TRAIN_RAW=$(omni_feat_path "$omni_status")
    echo "=== OmniVore make_npyfiles TRAIN (source: $OMNI_TRAIN_RAW) ==="
    $VENV data/make_npyfiles_mmap.py \
      --feature_file "$OMNI_TRAIN_RAW" \
      --pickle_file  "$ANNOT/EPIC_1_second_train_feature_times.pkl" \
      --out_dir      "$OUT/omnivore/train" \
      --skip_existing
    stamp npy_omni_train
fi

# ── Step 2b: OmniVore → per-video .npy VAL ───────────────────────────────────
if done_ npy_omni_val; then
    echo "=== [SKIP] OmniVore make_npy VAL ==="
else
    cd $EGOADAPT
    omni_status=$(check_omni_raw val)
    OMNI_VAL_RAW=$(omni_feat_path "$omni_status")
    echo "=== OmniVore make_npyfiles VAL (source: $OMNI_VAL_RAW) ==="
    $VENV data/make_npyfiles_mmap.py \
      --feature_file "$OMNI_VAL_RAW" \
      --pickle_file  "$ANNOT/EPIC_1_second_validation_feature_times.pkl" \
      --out_dir      "$OUT/omnivore/val" \
      --skip_existing
    stamp npy_omni_val
fi

# ── Step 3a: VideoMAE TRAIN ───────────────────────────────────────────────────
if done_ videomae_train; then
    echo "=== [SKIP] VideoMAE TRAIN ==="
else
    cd $VMAE_DIR
    export PYTHONPATH=$VMAE_DIR
    echo "=== VideoMAE TRAIN ==="
    $VENV feature_extraction.py \
      --data_path "$EK_FRAMES" \
      --save_path "$OUT/videomae/train" \
      --video_csv "$ANNOT/EPIC_1_second_train_feature_times.pkl" \
      --ckpt_path "$VMAE_CKPT"
    stamp videomae_train
fi

# ── Step 3b: VideoMAE VAL ─────────────────────────────────────────────────────
if done_ videomae_val; then
    echo "=== [SKIP] VideoMAE VAL ==="
else
    cd $VMAE_DIR
    export PYTHONPATH=$VMAE_DIR
    echo "=== VideoMAE VAL ==="
    $VENV feature_extraction.py \
      --data_path "$EK_FRAMES" \
      --save_path "$OUT/videomae/val" \
      --video_csv "$ANNOT/EPIC_1_second_validation_feature_times.pkl" \
      --ckpt_path "$VMAE_CKPT"
    stamp videomae_val
fi

# ── Step 4: Merge OmniVore + VideoMAE ────────────────────────────────────────
# No stamp — merge_features_resume.py skips per-video files already merged.
cd $EGOADAPT
echo "=== Merging features ==="
$VENV data/merge_features_resume.py \
  "$OUT/omnivore" \
  "$OUT/videomae" \
  --output_path "$OUT" \
  --skip_existing

echo ""
echo "=== ALL DONE ==="
echo "Visual features : $OUT/{train,val}/"
echo "Stamps          : $STAMPS/"
