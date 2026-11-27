#!/usr/bin/env bash
# Re-run dagm decoupled dual after cleaning 62 stale train-path entries from dagm/meta.json.
set -u
cd /media/lenovo/sda6/data/pz/visualad_dinov3 || exit 1
PY=/media/lenovo/sda7/conda/envs/visualad/bin/python
export PYTHONPATH=.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LOG=experiment/dagm_dual_rerun.log

echo "[$(date +%F' '%T)] dagm dual rerun queued" >>"$LOG"
while true; do
  FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
  if [ "${FREE:-0}" -ge 18000 ]; then
    sleep 60
    FREE2=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
    if [ "${FREE2:-0}" -ge 18000 ]; then
      echo "[$(date +%F' '%T)] GPU free ${FREE2}MiB -> start" >>"$LOG"; break
    fi
  else
    echo "[$(date +%F' '%T)] waiting, GPU free ${FREE}MiB" >>"$LOG"
  fi
  sleep 120
done

CKPT=experiment/train_visa_split_stage3_6/final_model.pth
DATA=/media/lenovo/sda7/pz/data
"$PY" -u test.py \
  --test_data_path "$DATA/dagm" --test_dataset dagm \
  --checkpoint_path "$CKPT" \
  --save_path experiment/eval_dagm_dualdecoup_splitckpt \
  --dual_branch --dual_branch_decouple_sample \
  --memory_data_path "$DATA/dagm" --memory_dataset dagm \
  > experiment/eval_dagm_dualdecoup_splitckpt_stdout.log 2>&1
echo "[$(date +%F' '%T)] dagm dual exit $?" >>"$LOG"
