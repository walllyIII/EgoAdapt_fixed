# ================================
# EPIC-KITCHENS Visual Extraction
# Windows PowerShell Version
# ================================

$VENV = "F:\egoadapt\.venv_windows\Scripts\python.exe"

$EK_FRAMES = "G:\EPIC-KITCHENS_Dataset\EPIC-KITCHENS"
$ANNOT = "G:\EPIC-KITCHENS_Dataset\annotations\EPIC"
$OUT = "G:\EPIC-KITCHENS_Dataset\epic_visual_features"

$OMN_DIR = "F:\egoadapt\external\TIM\feature_extractors\omnivore"
$VMAE_DIR = "F:\egoadapt\external\TIM\feature_extractors\VideoMAE"

$VMAE_CKPT = "G:\EPIC-KITCHENS_Dataset\checkpoints\videomae_epic.pth.tar"

$EGOADAPT = "F:\egoadapt"

$STAMPS = "$OUT\.stamps"

# ================================
# Create folders
# ================================

New-Item -ItemType Directory -Force -Path "$OUT\omnivore_raw\train"
New-Item -ItemType Directory -Force -Path "$OUT\omnivore_raw\val"

New-Item -ItemType Directory -Force -Path "$OUT\omnivore\train"
New-Item -ItemType Directory -Force -Path "$OUT\omnivore\val"

New-Item -ItemType Directory -Force -Path "$OUT\videomae\train"
New-Item -ItemType Directory -Force -Path "$OUT\videomae\val"

New-Item -ItemType Directory -Force -Path "$OUT\train"
New-Item -ItemType Directory -Force -Path "$OUT\val"

New-Item -ItemType Directory -Force -Path "$STAMPS"

# ================================
# Helper functions
# ================================

function Stamp($name) {
    New-Item -ItemType File -Force -Path "$STAMPS\$name" | Out-Null
}

function Done($name) {
    return Test-Path "$STAMPS\$name"
}

# ================================
# OmniVore TRAIN
# ================================

if (Done "omnivore_train") {
    Write-Host "=== [SKIP] OmniVore TRAIN ==="
}
else {

    Set-Location $OMN_DIR

    $env:PYTHONPATH = $OMN_DIR

    Write-Host "=== OmniVore TRAIN ==="

    & $VENV tools/run_net.py `
      --cfg configs/EPIC-KITCHENS/OMNIVORE_feature.yaml `
      NUM_GPUS 1 `
      OUTPUT_DIR "$OUT\omnivore_raw\train" `
      EPICKITCHENS.VISUAL_DATA_DIR "$EK_FRAMES" `
      EPICKITCHENS.TEST_LIST "$ANNOT\EPIC_1_second_train_feature_times.pkl" `
      TEST.BATCH_SIZE 1 `
      TEST.NUM_FEATURES 1 `
      DATA_LOADER.NUM_WORKERS 0

    Stamp "omnivore_train"
}

# ================================
# VideoMAE TRAIN
# ================================

if (Done "videomae_train") {
    Write-Host "=== [SKIP] VideoMAE TRAIN ==="
}
else {

    Set-Location $VMAE_DIR

    $env:PYTHONPATH = $VMAE_DIR

    Write-Host "=== VideoMAE TRAIN ==="

    & $VENV feature_extraction.py `
      --data_path "$EK_FRAMES" `
      --save_path "$OUT\videomae\train" `
      --video_csv "$ANNOT\EPIC_1_second_train_feature_times.pkl" `
      --ckpt_path "$VMAE_CKPT"

    Stamp "videomae_train"
}

# ================================
# Merge Features
# ================================

Set-Location $EGOADAPT

Write-Host "=== Merging features ==="

& $VENV data/merge_features_resume.py `
  "$OUT\omnivore" `
  "$OUT\videomae" `
  --output_path "$OUT" `
  --skip_existing

Write-Host ""
Write-Host "=== ALL DONE ==="