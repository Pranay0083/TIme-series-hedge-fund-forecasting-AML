#!/usr/bin/env bash
# One-command reproduction of the modelling pipeline.
#
#   ./run_all.sh            # env + data check + LightGBM experiments + DL (GRU needs CUDA)
#   ./run_all.sh check      # only build the env and check the data
#   ./run_all.sh lgbm       # LightGBM experiments 09-14
#   ./run_all.sh dl         # tree-model DL pipeline (eval) + GRU (CUDA only)
#
# Needs `uv` (https://docs.astral.sh/uv/). uv downloads Python 3.11 if missing.
# Results go to outputs/, logs to logs/ (both git-ignored).
set -euo pipefail

cd "$(dirname "$0")"
STAGE="${1:-all}"
DATA_DIR="data/raw/combined"
PY=".venv/bin/python"

say() { printf '\n==> %s\n' "$*"; }
die() { printf '\nERROR: %s\n' "$*" >&2; exit 1; }

case "$STAGE" in
  all|check|lgbm|dl) ;;
  *) die "unknown stage '$STAGE' (use: all | check | lgbm | dl)" ;;
esac

# ---------------------------------------------------------------- 1. environment
command -v uv >/dev/null 2>&1 || die "uv not found. Install it: curl -LsSf https://astral.sh/uv/install.sh | sh"

if [ ! -x "$PY" ]; then
  say "Creating .venv with Python 3.11"
  uv venv .venv --python 3.11
fi
say "Installing requirements.txt"
uv pip install --quiet --python "$PY" -r requirements.txt

# ---------------------------------------------------------------- 2. data check
say "Checking data in $DATA_DIR"
if [ ! -f "$DATA_DIR/train.parquet" ]; then
  cat >&2 <<EOF

ERROR: $DATA_DIR/train.parquet not found.

The data comes from the Kaggle competition "ts-forecasting" (about 920 MB unzipped).
1. Accept the competition rules on kaggle.com (Competitions > ts-forecasting > Rules).
2. Put your API token in ~/.kaggle/kaggle.json (Kaggle > Settings > API > Create New Token).
3. Download and unzip:

   mkdir -p $DATA_DIR
   uvx kaggle competitions download ts-forecasting -p $DATA_DIR
   unzip $DATA_DIR/ts-forecasting.zip -d $DATA_DIR && rm $DATA_DIR/ts-forecasting.zip

You should end up with $DATA_DIR/train.parquet and $DATA_DIR/test.parquet.
EOF
  exit 1
fi
[ -f "$DATA_DIR/test.parquet" ] || echo "WARNING: $DATA_DIR/test.parquet missing: scores are computed, submission CSVs are skipped."
echo "ok: $(du -h "$DATA_DIR/train.parquet" | cut -f1) train.parquet"

[ "$STAGE" = "check" ] && { say "Environment and data are ready."; exit 0; }

run() { say "$*"; "$PY" "$@"; }

# ---------------------------------------------------------------- 3. LightGBM experiments
# Each script trains on ts_index <= 3500, scores on ts_index > 3500, and writes
# outputs/<name>_results.txt with the aggregate and per-horizon scores.
if [ "$STAGE" = "all" ] || [ "$STAGE" = "lgbm" ]; then
  for script in \
    09_advanced_lgbm.py \
    10_enhanced_lgbm.py \
    11_perhorizon_ic.py \
    12_weight_decay.py \
    13_per_horizon_per_sub_category.py \
    14_per_sub_category_per_horizon.py; do
    run "pipeline/lgbm/submissions/$script"
  done
fi

# ---------------------------------------------------------------- 4. deep-learning folder
if [ "$STAGE" = "all" ] || [ "$STAGE" = "dl" ]; then
  run pipeline/deeplearning/submissions/09_main_pipeline.py --mode eval \
    --train_data "$DATA_DIR/train.parquet"

  if "$PY" -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
    run pipeline/deeplearning/submissions/19_gru_multi_gpu_pipeline.py
  else
    say "Skipping GRU (19_gru_multi_gpu_pipeline.py): it needs a CUDA GPU."
  fi
fi

say "Done. Scores: outputs/*_results.txt   Logs: logs/"
