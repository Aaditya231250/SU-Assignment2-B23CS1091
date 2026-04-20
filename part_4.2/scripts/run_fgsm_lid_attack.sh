#!/bin/sh
set -eu

ROOT=/home/aaditya/.su/assignment2
PYTHON=/home/aaditya/.venv/bin/python

PYTHONPATH="$ROOT/part_4.2:$ROOT/part_1.1" \
  "$PYTHON" "$ROOT/part_4.2/src/run_fgsm_lid_attack.py" \
  --device "${DEVICE:-cuda:0}" \
  --duration-sec "${DURATION_SEC:-5.0}" \
  --snr-min-db "${SNR_MIN_DB:-40.0}" \
  --eps-min "${EPS_MIN:-0.00005}" \
  --eps-max "${EPS_MAX:-0.0008}" \
  --eps-steps "${EPS_STEPS:-16}" \
  --attack-steps "${ATTACK_STEPS:-12}" \
  --save-prefix "${SAVE_PREFIX:-lid_fgsm_attack}"
