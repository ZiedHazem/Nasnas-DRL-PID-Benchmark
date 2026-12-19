#!/usr/bin/env bash
# Training of all algorithms and seeds (CPU only).
# 200,000 agent steps (20 Hz) per run, gradient update every 2 steps, attitude-command control.
for seed in 0 1 2 3 4; do
  for algo in SAC MATD3 TD3 DDPG PPO; do
    echo "python3 train.py --algo $algo --seed $seed --episodes 100000 --max-steps 200000 --update-every 2 --eval-every-steps 10000 --prefill 5000 --action-repeat 5 --control attitude --out runs > logs/${algo}_s${seed}.log 2>&1"
  done
done | xargs -P 2 -I{} bash -c "{}"
