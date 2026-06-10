#!/bin/bash
# Wait for ambient training epoch 1 to finish, stop training, then generate a
# sample from the epoch-1 model. Writes outputs/eno_epoch1_report.txt + audio.
cd /home/heyu/Projects/SaShiMi-796 || exit 1
LOG=/tmp/train_eno.log
PY=.venv/bin/python
REPORT=outputs/eno_epoch1_report.txt

# 1. Wait for epoch 1 completion (the script prints "=== EPOCH 1 done ...").
until grep -q "=== EPOCH 1 done" "$LOG" 2>/dev/null; do
  # bail out early if training died before finishing the epoch
  if ! pgrep -f "[t]rain_eno.py" >/dev/null; then
    echo "Training process exited before epoch 1 finished — see $LOG" > "$REPORT"
    exit 1
  fi
  sleep 60
done

# 2. Stop training. The [t] glob keeps this script from matching its own cmdline.
pkill -f "[t]rain_eno.py"
sleep 5

# 3. Generate a 10s sample (4s ambient prime + 6s model) from the epoch-1 model.
$PY generate_demo.py 10 --prime --prime-sec 4 \
    --model models/eno-8l/epoch0001.pt \
    --clips datasets/eno-ambient/test > /tmp/eno_epoch1_gen.log 2>&1
cp -f outputs/primed_generated.wav outputs/eno_epoch1_primed.wav 2>/dev/null
cp -f outputs/original_clip.wav    outputs/eno_epoch1_original.wav 2>/dev/null

# 4. Write a human-readable report.
{
  echo "==================== EPOCH 1 RESULT ===================="
  echo "Time: $(date '+%Y-%m-%d %H:%M %Z')"
  echo
  echo "--- epoch summary (from training log) ---"
  grep "=== EPOCH 1 done" "$LOG"
  echo
  echo "--- loss history (bits): warm-start started ~3.31 ---"
  $PY -c "
import math; l=math.log(2)
def f(p):
    try: return [float(x) for x in open(p) if x.strip()]
    except: return []
tr=f('models/eno-8l/train_loss.txt'); va=f('models/eno-8l/validation_loss.txt')
for i in range(len(tr)):
    v=f'{va[i]/l:.4f}' if i<len(va) else '-'
    print(f'  epoch {i+1}: train_bits={tr[i]/l:.4f}  val_bits={v}')
"
  echo
  echo "--- generated sample ---"
  grep -E "Loading|Priming|wrote|Done" /tmp/eno_epoch1_gen.log
  echo "Listen:  outputs/eno_epoch1_primed.wav   (4s real ambient prime + 6s model)"
  echo "Compare: outputs/eno_epoch1_original.wav (real ambient clip)"
  echo "========================================================"
} > "$REPORT" 2>&1

echo "epoch1 watcher done $(date)" >> /tmp/eno_epoch1_gen.log
