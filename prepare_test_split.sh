#!/usr/bin/env bash
# prepare_test_split.sh
# Extract audio + visual features for the EPIC-KITCHENS TEST split and
# post-process them into the per-video .npy layout expected by EgoAdapt.
#
# Prerequisites:
#   • Test RGB frames extracted under $EK_FRAMES  (run data/extract_epic_frames.py)
#   • Test videos (MP4) present under $EK_FRAMES  (audio extracted automatically in Step 0)
#   • ASF venv already set up                     (run setup_asf_env.sh)
#   • EPIC_1_second_test_feature_times.pkl in $ANNOT
#
# Resume-safe: stamp files in $VSTAMPS track completed steps; delete a stamp
# to force that step to re-run.
set -e

# ── Paths ─────────────────────────────────────────────────────────────────────
ASF_VENV=/root/autodl-tmp/egoadapt/.venv
VENV=/root/autodl-tmp/egoadapt/.venv/bin/python
EGOADAPT=/root/autodl-tmp/egoadapt

ASF=$EGOADAPT/external/TIM/feature_extractors/auditory_slowfast
OMN_DIR=$EGOADAPT/external/TIM/feature_extractors/omnivore
VMAE_DIR=$EGOADAPT/external/TIM/feature_extractors/VideoMAE
VMAE_CKPT=/root/autodl-tmp/Data/EPIC/checkpoints/videomae_epic.pth.tar

ANNOT=/root/autodl-tmp/Data/EPIC/annotations/EPIC
PKL=$ANNOT/EPIC_1_second_test_feature_times.pkl
HDF5=/root/autodl-tmp/Data/EPIC/epic_audio.hdf5
ASF_CKPT=/root/autodl-tmp/Data/EPIC/asf_epicsounds.pyth
EK_FRAMES=/root/autodl-tmp/Data/EPIC/EPIC-KITCHENS

AUDIO_OUT=/root/autodl-tmp/Data/EPIC/epic_audio_features/test
VIS_OUT=/root/autodl-tmp/Data/EPIC/epic_visual_features
VSTAMPS=$VIS_OUT/.stamps

# ── Sanity checks ─────────────────────────────────────────────────────────────
for f in "$PKL" "$ASF_CKPT" "$VMAE_CKPT"; do
    [ -f "$f" ] || { echo "ERROR: missing file $f"; exit 1; }
done
[ -d "$EK_FRAMES" ] || { echo "ERROR: missing frame dir $EK_FRAMES"; exit 1; }

mkdir -p "$AUDIO_OUT"
mkdir -p "$VIS_OUT/omnivore_raw/test" "$VIS_OUT/omnivore/test"
mkdir -p "$VIS_OUT/videomae/test" "$VIS_OUT/test"
mkdir -p "$VSTAMPS"

stamp()  { touch "$VSTAMPS/$1"; }
done_()  { [ -f "$VSTAMPS/$1" ]; }

# ── Step 0: Audio — add test videos to HDF5 ───────────────────────────────────
if done_ hdf5_test_audio; then
    echo "=== [SKIP] HDF5 test audio ==="
else
    echo "=== HDF5 test audio — extracting test video audio into $HDF5 ==="
    # Creates HDF5 if it doesn't exist; appends test videos that are missing.
    $VENV "$EGOADAPT/data/add_test_audio_to_hdf5.py" \
      --pkl         "$PKL" \
      --hdf5        "$HDF5" \
      --video_root  "$EK_FRAMES" \
      --sample_rate 24000
    stamp hdf5_test_audio
fi

# ── Step 1: Audio — AuditorySlowFast extraction ───────────────────────────────
if done_ audio_asf_test; then
    echo "=== [SKIP] Audio ASF test ==="
else
    echo "=== Audio ASF test ==="
    source "$ASF_VENV/bin/activate"
    export PYTHONPATH="$ASF:$ASF/slowfast:$PYTHONPATH"
    python "$ASF/tools/run_net.py" \
      --cfg "$ASF/configs/EPIC-SOUNDS/SLOWFAST_R50.yaml" \
      NUM_GPUS 1 \
      DATA_LOADER.NUM_WORKERS 0 \
      TEST.BATCH_SIZE 32 \
      OUTPUT_DIR "$AUDIO_OUT" \
      EPICSOUNDS.AUDIO_DATA_FILE "$HDF5" \
      EPICSOUNDS.TEST_LIST "$PKL" \
      TEST.CHECKPOINT_FILE_PATH "$ASF_CKPT" \
      TEST.NUM_FEATURES 1
    deactivate
    stamp audio_asf_test
fi

# ── Step 2: Audio — split features.npy → per-video .npy ──────────────────────
if done_ audio_npy_test; then
    echo "=== [SKIP] Audio make_npy test ==="
else
    echo "=== Audio make_npy test ==="
    # The ASF tool writes a flat features.npy; split it into one file per video.
    FEAT_FILE="$AUDIO_OUT/features.npy"
    [ -f "$FEAT_FILE" ] || { echo "ERROR: $FEAT_FILE not found after ASF step"; exit 1; }
    $VENV "$EGOADAPT/data/make_npyfiles_mmap.py" \
      --feature_file "$FEAT_FILE" \
      --pickle_file  "$PKL" \
      --out_dir      "$AUDIO_OUT" \
      --skip_existing
    stamp audio_npy_test
fi

# ── Step 3: Visual — OmniVore extraction ─────────────────────────────────────
if done_ omnivore_test; then
    echo "=== [SKIP] OmniVore test ==="
else
    echo "=== OmniVore test ==="
    export PYTHONPATH=$OMN_DIR
    cd "$OMN_DIR"
    $VENV tools/run_net.py \
      --cfg configs/EPIC-KITCHENS/OMNIVORE_feature.yaml \
      NUM_GPUS 1 \
      OUTPUT_DIR "$VIS_OUT/omnivore_raw/test" \
      EPICKITCHENS.VISUAL_DATA_DIR "$EK_FRAMES" \
      EPICKITCHENS.TEST_LIST "$PKL" \
      TEST.BATCH_SIZE 1 \
      TEST.NUM_FEATURES 1 \
      DATA_LOADER.NUM_WORKERS 0
    stamp omnivore_test
fi

# ── Step 4: Visual — OmniVore → per-video .npy ───────────────────────────────
if done_ npy_omni_test; then
    echo "=== [SKIP] OmniVore make_npy test ==="
else
    echo "=== OmniVore make_npy test ==="
    cd "$EGOADAPT"
    # Locate the raw feature file (mmap or legacy layout)
    OMNI_RAW=""
    for candidate in \
        "$VIS_OUT/omnivore_raw/test/features_mmap.npy" \
        "$VIS_OUT/omnivore_raw/test/features/features.npy" \
        "$VIS_OUT/omnivore_raw/test/features.npy"; do
        [ -f "$candidate" ] && { OMNI_RAW="$candidate"; break; }
    done
    [ -n "$OMNI_RAW" ] || { echo "ERROR: OmniVore raw feature file not found"; exit 1; }
    $VENV data/make_npyfiles_mmap.py \
      --feature_file "$OMNI_RAW" \
      --pickle_file  "$PKL" \
      --out_dir      "$VIS_OUT/omnivore/test" \
      --skip_existing
    stamp npy_omni_test
fi

# ── Step 5: Visual — VideoMAE extraction ─────────────────────────────────────
if done_ videomae_test; then
    echo "=== [SKIP] VideoMAE test ==="
else
    echo "=== VideoMAE test ==="
    cd "$VMAE_DIR"
    export PYTHONPATH=$VMAE_DIR
    $VENV feature_extraction.py \
      --data_path "$EK_FRAMES" \
      --save_path "$VIS_OUT/videomae/test" \
      --video_csv "$PKL" \
      --ckpt_path "$VMAE_CKPT"
    stamp videomae_test
fi

# ── Step 6: Visual — Merge OmniVore + VideoMAE → D=2048 ──────────────────────
# merge_features_resume.py skips per-video files already merged (no stamp needed)
echo "=== Merging visual features (test) ==="
cd "$EGOADAPT"
$VENV data/merge_features_resume.py \
  "$VIS_OUT/omnivore" \
  "$VIS_OUT/videomae" \
  --output_path "$VIS_OUT" \
  --skip_existing

echo ""
echo "=== TEST SPLIT READY ==="
echo "  Audio features : $AUDIO_OUT/          (per-video .npy, shape N×4605)"
echo "  Visual features: $VIS_OUT/test/        (per-video .npy, shape N×2048)"
echo ""
echo "Update configs/default.yaml if not already set:"
echo "  epic_audio_feat_dir: /mnt/t7/EPIC-KITCHENS_Dataset/epic_audio_features"
echo "  epic_visual_feat_dir: $VIS_OUT"
