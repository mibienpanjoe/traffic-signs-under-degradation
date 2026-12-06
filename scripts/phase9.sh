#!/usr/bin/env bash
# Phase 9: a learned detector (Faster R-CNN, MobileNetV3-Large FPN) in place of
# the colour proposer and the HOG + SVM verifier. Needs data/gtsdb from phase7.sh
# and the small CNN runs from phase3.sh and phase5.sh.
set -euo pipefail

R=results/phase9

# Fine-tune on GTSDB training photos, once on clean photos and once with half
# of them damaged. About 3.5 hours each on an 8-core laptop CPU. A stopped run
# resumes from its last epoch; a finished one is skipped.
[ -f runs/detector-seed0/metrics.json ] ||
    uv run signs detector-train --run runs/detector-seed0
[ -f runs/detector_degrade-seed0/metrics.json ] ||
    uv run signs detector-train --run runs/detector_degrade-seed0 --degrade-prob 0.5

# AP per category, stage losses, score cut chosen on validation.
uv run signs detector-eval --run runs/detector-seed0 --out "$R/detection"
uv run signs detector-eval --run runs/detector_degrade-seed0 --out "$R/detection_degrade"

# Both on damaged test photos, 8 degradations at severities 1, 3 and 5.
# Each resumes from its CSV if stopped.
uv run signs detector-degraded --run runs/detector-seed0 \
    --detection-dir "$R/detection" --out "$R/robustness"
uv run signs detector-degraded --run runs/detector_degrade-seed0 \
    --detection-dir "$R/detection_degrade" --out "$R/robustness_degrade"
uv run signs detector-compare
