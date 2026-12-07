#!/usr/bin/env bash
# Push one TA-DVC stage to Kaggle, then (by default) wait and fetch the output.
#
#   scripts/kaggle_push.sh prep
#   scripts/kaggle_push.sh smoke --no-wait
#   scripts/kaggle_push.sh run-gate-task configs/kaggle/run_gate_task.json
#
# Kaggle script kernels upload exactly one file, so:
#   * the package travels as the dataset trncaotrngqu/tadvc-code
#     (publish it first with scripts/kaggle_package.sh),
#   * the stage config is inlined into the generated kernel file,
#   * a checkpoint, when the config names one, travels as trncaotrngqu/tadvc-ckpt.
set -euo pipefail

STAGE=${1:?usage: kaggle_push.sh <stage> [config.json] [--no-wait]}
CONFIG=${2:-configs/kaggle/${STAGE}.json}
WAIT=${3:-}
REPO=$(cd "$(dirname "$0")/.." && pwd)
KERNEL_DIR="$REPO/kernels/tadvc"
USER=${KAGGLE_USER:-trncaotrngqu}
SLUG=$(printf "tadvc-%s" "${STAGE}" | tr "_" "-" | tr "[:upper:]" "[:lower:]")

[[ -f "$CONFIG" ]] || { echo "config not found: $CONFIG"; exit 1; }

GPU=$(python3 -c "import json,sys;print('true' if json.load(open(sys.argv[1])).get('gpu', True) else 'false')" "$CONFIG")
SHAPE=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1])).get('machine_shape',''))" "$CONFIG")

# inline the config into the kernel file
python3 - "$KERNEL_DIR/run.py" "$KERNEL_DIR/_run_gen.py" "$CONFIG" <<'PY'
import pathlib, sys
src, dst, cfg = sys.argv[1], sys.argv[2], pathlib.Path(sys.argv[3]).read_text()
text = pathlib.Path(src).read_text()
assert "__TADVC_CONFIG_JSON__" in text, "config marker missing in run.py"
pathlib.Path(dst).write_text(text.replace("__TADVC_CONFIG_JSON__", cfg))
PY

DATASETS='["ahmedalycess/mot17-zip", "trncaotrngqu/tadvc-code"]'
if grep -q '"dataset": *"MOT20"' "$CONFIG"; then
  DATASETS='["ahmedalycess/mot17-zip", "nghanguyntrn/mot20-dataset", "trncaotrngqu/tadvc-code"]'
fi
if grep -q '"checkpoint"' "$CONFIG"; then
  DATASETS='["ahmedalycess/mot17-zip", "trncaotrngqu/tadvc-code", "trncaotrngqu/tadvc-ckpt"]'
fi

python3 "$REPO/scripts/write_metadata.py" \
  "$KERNEL_DIR/kernel-metadata.json" "$USER" "$SLUG" "$STAGE" "$GPU" "$DATASETS" "$SHAPE"

echo "== pushing ${USER}/${SLUG} (config ${CONFIG}, gpu ${GPU} ${SHAPE:-default})"
kaggle kernels push -p "$KERNEL_DIR" 2>&1 | tail -2

[[ "$WAIT" == "--no-wait" ]] && exit 0

echo "== waiting for ${USER}/${SLUG}"
for _ in $(seq 1 480); do
  STATUS=$(kaggle kernels status "${USER}/${SLUG}" 2>&1 | tail -1)
  case "$STATUS" in
    *complete*|*error*|*failed*|*cancel*) echo "$STATUS"; break ;;
  esac
  sleep 30
done

OUT="$REPO/runs/kaggle/${SLUG}"
mkdir -p "$OUT"
kaggle kernels output "${USER}/${SLUG}" -p "$OUT" 2>&1 | tail -2 || true
echo "== output in ${OUT}"
