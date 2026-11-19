#!/usr/bin/env bash
# Run the decoupled dual-branch eval on the visa clean-control checkpoint:
#   pixel metrics <- gated fused map (DINO memory + CLIP)
#   sample metrics <- CLIP map only (--dual_branch_decouple_sample)
set -u
cd /media/lenovo/sda6/data/pz/visualad_dinov3 || exit 1
PY=/media/lenovo/sda7/conda/envs/visualad/bin/python
export PYTHONPATH=.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LOG=experiment/visa_split_decoupled_queue.log

echo "[$(date +%F' '%T)] queue started" >>"$LOG"
while true; do
  FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
  if [ "${FREE:-0}" -ge 18000 ]; then
    sleep 60
    FREE2=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
    if [ "${FREE2:-0}" -ge 18000 ]; then
      echo "[$(date +%F' '%T)] GPU free ${FREE2}MiB -> start eval" >>"$LOG"
      break
    fi
  else
    echo "[$(date +%F' '%T)] waiting, GPU free ${FREE}MiB" >>"$LOG"
  fi
  sleep 120
done

CKPT=experiment/train_visa_split_stage3_6/final_model.pth
SPLIT=/media/lenovo/sda7/pz/data/visa_split_eval

"$PY" -u test.py \
  --test_data_path "$SPLIT" --test_dataset visa \
  --checkpoint_path "$CKPT" \
  --save_path experiment/eval_visa_split_dual_decoupled \
  --dual_branch --dual_branch_decouple_sample \
  --memory_data_path "$SPLIT" --memory_dataset visa \
  > experiment/eval_visa_split_dual_decoupled_stdout.log 2>&1
echo "[$(date +%F' '%T)] decoupled eval exit $?" >>"$LOG"
