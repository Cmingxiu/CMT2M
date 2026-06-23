#!/usr/bin/env bash

DATASET_NAME=t2m
NAME=my_t2m8
GPU_ID=0
COND_SCALE=4

for TIME_STEP in $(seq 11 1 20)
do
    echo "====== Running eval with time_steps=${TIME_STEP} ======"
    python eval_t2m_trans.py \
        --dataset_name ${DATASET_NAME} \
        --name ${NAME} \
        --gpu_id ${GPU_ID} \
        --cond_scale ${COND_SCALE} \
        --time_steps ${TIME_STEP} \
        --ext time${TIME_STEP}
done
