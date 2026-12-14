#!/usr/bin/env bash
# 三组对照实验顺序执行（Windows CPU，单进程数据加载以避免线程争抢）
set -x
export OMP_NUM_THREADS=14
PY=/d/py3.9/python.exe

$PY -u src/train.py --exp-name e1_cnn_scratch --model cnn --img-size 128 \
  --epochs 15 --lr 1e-3 --batch-size 32 --num-workers 0

$PY -u src/train.py --exp-name e2_resnet18_frozen --model resnet18 --img-size 160 \
  --epochs 15 --lr 1e-3 --batch-size 32 --freeze-backbone --num-workers 0

$PY -u src/train.py --exp-name e3_resnet18_cbam_finetune --model resnet18_cbam --img-size 160 \
  --epochs 20 --lr 3e-4 --batch-size 32 --num-workers 0 --save-as-best

echo "ALL_DONE"
