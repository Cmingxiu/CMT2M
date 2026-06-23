#!/usr/bin/env bash

DATASET_NAME=t2m
NAME=my_t2m8
GPU_ID=0
TIME_STEP=8

for COND_SCALE in $(seq 1 1 10)
do
    echo "====== Running eval with COND_SCALE=${v} ======"
    python eval_t2m_trans.py \
        --dataset_name ${DATASET_NAME} \
        --name ${NAME} \
        --gpu_id ${GPU_ID} \
        --cond_scale ${COND_SCALE} \
        --time_steps ${TIME_STEP} \
        --ext cond_scale${COND_SCALE}
done
