#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

# Config (default: group 04). Override via env vars if needed.
# Example:
#   MODEL=RidgeLog1P SETTING=ridge_v1 VISUALIZE=1 bash scripts/sales_inventory/run_group04.sh
GROUP_ID="${GROUP_ID:-04}"
MODEL="${MODEL:-XGBLog1P}"
SETTING="${SETTING:-default}"
VAL_FRACTION="${VAL_FRACTION:-0.2}"
VISUALIZE="${VISUALIZE:-1}"
SAVE_MODEL_RESULT="${SAVE_MODEL_RESULT:-1}"
RESULT_DIR="${RESULT_DIR:-result}"

# Train (saves artifacts under checkpoints/$SETTING/)
python run.py \
  --task_name SalesInventory \
  --is_training 1 \
  --group_id "$GROUP_ID" \
  --model "$MODEL" \
  --val_fraction "$VAL_FRACTION" \
  --setting "$SETTING" \
  --result_dir "$RESULT_DIR" \
  --visualize "$VISUALIZE" \
  --save_model_result "$SAVE_MODEL_RESULT"

# Predict (writes group$GROUP_ID.csv at project root)
python run.py \
  --task_name SalesInventory \
  --is_training 2 \
  --group_id "$GROUP_ID" \
  --model "$MODEL" \
  --val_fraction "$VAL_FRACTION" \
  --setting "$SETTING" \
  --result_dir "$RESULT_DIR" \
  --visualize "$VISUALIZE" \
  --save_model_result "$SAVE_MODEL_RESULT"

