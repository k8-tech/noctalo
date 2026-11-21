#!/bin/bash
# Background training with automatic resume after a crash (up to 5 times). Log: runs/pose_v1/train.log
cd "$(dirname "$0")/.."; PY=.venv/bin/python; mkdir -p runs/pose_v1; date > runs/pose_v1/started.txt
$PY scripts/train_v1.py >> runs/pose_v1/train.log 2>&1; rc=$?
n=0; while [ $rc -ne 0 ] && [ -f runs/pose_v1/train/weights/last.pt ] && [ $n -lt 5 ]; do n=$((n+1)); echo "CRASH rc=$rc, resume #$n $(date)" >> runs/pose_v1/train.log; $PY scripts/train_v1.py resume >> runs/pose_v1/train.log 2>&1; rc=$?; done
echo "TRAIN FINISHED rc=$rc $(date)" >> runs/pose_v1/train.log
