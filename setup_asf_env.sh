#!/usr/bin/env bash
# Setup virtual environment for AuditorySlowFast feature extraction.
# Run once: bash setup_asf_env.sh
set -e

VENV_DIR="${1:-/mnt/t7/EPIC-KITCHENS_Dataset/asf_env}"

echo "Creating venv at $VENV_DIR ..."
python3 -m venv "$VENV_DIR"
source "$VENV_DIR/bin/activate"

pip install --upgrade pip

# Core packages — no strict version pins to stay compatible with Python 3.14
pip install torch torchvision
pip install h5py soundfile librosa tqdm numpy
pip install einops fvcore iopath simplejson timm pandas Pillow matplotlib

echo ""
echo "Venv ready at $VENV_DIR"
echo ""
echo "Next steps:"
echo "  1. Download the EPIC-SOUNDS AuditorySlowFast checkpoint:"
echo "     https://www.dropbox.com/scl/fi/dfggu2p5mk4wa653rmgx1/asf_epicsounds.pyth"
echo "     Save to: /mnt/t7/EPIC-KITCHENS_Dataset/asf_epicsounds.pyth"
echo ""
echo "  2. Activate the venv and build HDF5:"
echo "     source $VENV_DIR/bin/activate"
echo "     python data/build_epic_audio_hdf5.py"
echo ""
echo "  3. Run feature extraction for each split (train / val / test):"
ASF="external/TIM/feature_extractors/auditory_slowfast"
ANNS="/mnt/t7/EPIC-KITCHENS_Dataset/annotations/EPIC"
HDF5="/mnt/t7/EPIC-KITCHENS_Dataset/epic_audio.hdf5"
CKPT="/mnt/t7/EPIC-KITCHENS_Dataset/asf_epicsounds.pyth"
OUT="/mnt/t7/EPIC-KITCHENS_Dataset/epic_audio_features"
cat <<EOF
     export PYTHONPATH=$ASF/slowfast:\$PYTHONPATH
     # train (3 augmented feature sets)
     python $ASF/tools/run_net.py \\
       --cfg $ASF/configs/EPIC-SOUNDS/SLOWFAST_R50.yaml \\
       NUM_GPUS 1 \\
       OUTPUT_DIR $OUT/train \\
       EPICSOUNDS.AUDIO_DATA_FILE $HDF5 \\
       EPICSOUNDS.TEST_LIST $ANNS/EPIC_1_second_train_feature_times.pkl \\
       TEST.CHECKPOINT_FILE_PATH $CKPT \\
       TEST.NUM_FEATURES 3

     # validation (1 feature set)
     python $ASF/tools/run_net.py \\
       --cfg $ASF/configs/EPIC-SOUNDS/SLOWFAST_R50.yaml \\
       NUM_GPUS 1 \\
       OUTPUT_DIR $OUT/val \\
       EPICSOUNDS.AUDIO_DATA_FILE $HDF5 \\
       EPICSOUNDS.TEST_LIST $ANNS/EPIC_1_second_validation_feature_times.pkl \\
       TEST.CHECKPOINT_FILE_PATH $CKPT \\
       TEST.NUM_FEATURES 1

     # test (1 feature set)
     python $ASF/tools/run_net.py \\
       --cfg $ASF/configs/EPIC-SOUNDS/SLOWFAST_R50.yaml \\
       NUM_GPUS 1 \\
       OUTPUT_DIR $OUT/test \\
       EPICSOUNDS.AUDIO_DATA_FILE $HDF5 \\
       EPICSOUNDS.TEST_LIST $ANNS/EPIC_1_second_test_feature_times.pkl \\
       TEST.CHECKPOINT_FILE_PATH $CKPT \\
       TEST.NUM_FEATURES 1
EOF
echo ""
echo "  4. Post-process features.npy → per-video .npy files (run per split):"
cat <<EOF
     python $ASF/utils/make_npyfiles.py \\
       --feature_file $OUT/train/features.npy \\
       --pickle_file  $ANNS/EPIC_1_second_train_feature_times.pkl \\
       --out_dir      $OUT/train

     python $ASF/utils/make_npyfiles.py \\
       --feature_file $OUT/val/features.npy \\
       --pickle_file  $ANNS/EPIC_1_second_validation_feature_times.pkl \\
       --out_dir      $OUT/val

     python $ASF/utils/make_npyfiles.py \\
       --feature_file $OUT/test/features.npy \\
       --pickle_file  $ANNS/EPIC_1_second_test_feature_times.pkl \\
       --out_dir      $OUT/test
EOF
echo ""
echo "  5. Update configs/default.yaml:"
echo "     epic_audio_feat_dir: $OUT"
