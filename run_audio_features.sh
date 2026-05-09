#!/usr/bin/env bash
set -e

VENV=/mnt/t7/EPIC-KITCHENS_Dataset/asf_env
ASF=/run/media/Wallyxc/Elements/egoadapt/external/TIM/feature_extractors/auditory_slowfast
ANNS=/mnt/t7/EPIC-KITCHENS_Dataset/annotations/EPIC
HDF5=/mnt/t7/EPIC-KITCHENS_Dataset/epic_audio.hdf5
CKPT=/mnt/t7/EPIC-KITCHENS_Dataset/asf_epicsounds.pyth
OUT=/mnt/t7/EPIC-KITCHENS_Dataset/epic_audio_features
LOG=/mnt/t7/EPIC-KITCHENS_Dataset/feature_extraction.log
STATUS=/mnt/t7/EPIC-KITCHENS_Dataset/feature_extraction.status

echo "STARTED $(date)" | tee "$STATUS"

source "$VENV/bin/activate"
export PYTHONPATH="$ASF:$PYTHONPATH"

run_split() {
    local split=$1
    local pkl=$2
    local num_feat=$3
    echo "=== $split ===" | tee -a "$STATUS"
    python "$ASF/tools/run_net.py" \
      --cfg "$ASF/configs/EPIC-SOUNDS/SLOWFAST_R50.yaml" \
      NUM_GPUS 1 \
      DATA_LOADER.NUM_WORKERS 0 \
      TEST.BATCH_SIZE 32 \
      OUTPUT_DIR "$OUT/$split" \
      EPICSOUNDS.AUDIO_DATA_FILE "$HDF5" \
      EPICSOUNDS.TEST_LIST "$pkl" \
      TEST.CHECKPOINT_FILE_PATH "$CKPT" \
      TEST.NUM_FEATURES "$num_feat"
    echo "$split DONE $(date)" | tee -a "$STATUS"
}

run_split train "$ANNS/EPIC_1_second_train_feature_times.pkl" 3
run_split val   "$ANNS/EPIC_1_second_validation_feature_times.pkl" 1
# test split skipped — test videos (P01_101, P02_106, etc.) not downloaded

echo "ALL DONE $(date)" | tee -a "$STATUS"
