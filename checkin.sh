#!/bin/bash
# Fine-tuning check-in: run by `at` ~23h after training started.
# Reports process status + loss trend, samples the freshest checkpoint,
# and writes a human-readable report to outputs/checkin_report.txt.
cd /home/heyu/Projects/SaShiMi-796 || exit 1
REPORT=outputs/checkin_report.txt
PY=.venv/bin/python

{
  echo "==================== FINE-TUNE CHECK-IN ===================="
  echo "Time: $(date '+%Y-%m-%d %H:%M %Z')"
  echo

  echo "--- Process status ---"
  if pgrep -f train_finetune.py >/dev/null; then
    pgrep -af train_finetune.py
    echo "STATUS: training process is ALIVE"
  else
    echo "STATUS: training process is NOT running (stopped or crashed)"
  fi
  echo

  echo "--- Loss trend (bits) since epoch 160 (baseline ~1.325) ---"
  echo "Last completed epochs (epochNNNN.pt files):"
  ls -1 models/ym-8l/epoch*.pt 2>/dev/null | tail -5
  echo
  echo "Latest log lines (epoch completions + recent steps):"
  grep -E "EPOCH|CKPT|ema=" /tmp/finetune.log 2>/dev/null | tail -15
  echo
  echo "train_loss.txt tail (raw nats per epoch):"; tail -5 models/ym-8l/train_loss.txt 2>/dev/null
  echo "validation_loss.txt tail:";               tail -5 models/ym-8l/validation_loss.txt 2>/dev/null
  echo

  echo "--- Sampling freshest checkpoint (10s primed) ---"
  if [ -f models/ym-8l/checkpoint_latest.pt ]; then
    $PY generate_demo.py 10 --prime --model models/ym-8l/checkpoint_latest.pt 2>&1 | grep -E "Loading|Priming|wrote|Done"
    cp -f outputs/primed_generated.wav outputs/primed_checkin.wav 2>/dev/null
    echo "Fresh sample saved to outputs/primed_checkin.wav"
    echo "Compare against baseline: outputs/primed_epoch160_baseline.wav"
  else
    echo "checkpoint_latest.pt not found yet."
  fi
  echo
  echo "==================== END CHECK-IN =========================="
} > "$REPORT" 2>&1

echo "Report written to $REPORT at $(date)" >> /tmp/checkin.log
