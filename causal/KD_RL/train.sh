python train.py \
  --config config.yaml \
  --dataset /root/HypoSpace/causal/datasets/node03/n3_all_observations.json \
  --device cuda \
  --output-dir results/node03 \
  --checkpoint-dir checkpoints/node03 \
  --save-every 250 \
  --overwrite \
  --mixed-episodes 500 \
  --reward-threshold 250
