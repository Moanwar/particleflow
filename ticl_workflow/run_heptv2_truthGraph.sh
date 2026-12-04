#!/bin/bash
unset PYTHONPATH
source /home/moanwar/mlpf/twoD-env/bin/activate
cd /home/moanwar/mlpf/particleflow/
export PYTHONPATH=$(pwd)
export KERAS_BACKEND=torch
export TFDS_DATA_DIR=/cms/data/store/user/moanwar/mlpf_data/nano/tensorflow_datasets_truthGraph_v3
export CUDA_VISIBLE_DEVICES=0
python mlpf/pipeline.py \
  --spec-file particleflow_spec.yaml \
  --model-name pyg-cms-truthgraph-phase2-v1 \
  --production-name cms_truthgraph_phase2 \
  --data-dir $TFDS_DATA_DIR \
  --experiment-dir /cms/data/store/user/moanwar/mlpf_data/experiments_heptv2_truthgraph_phase2_v3/ \
  train \
  --gpus 1 \
  --num_steps 400000 \
  --dtype bfloat16 \
  --num_workers 4 \
  --prefetch_factor 4
