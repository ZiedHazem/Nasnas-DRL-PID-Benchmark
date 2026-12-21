#!/usr/bin/env bash
# Additional experiments (CPU only, two runs in parallel):
#   - TD3 for 1,000,000 agent steps and PPO for 2,000,000 agent steps (runs_long)
#   - TD3-M: single-agent TD3 with the MATD3 observations, reward and parameter count, 200,000 steps (runs_abl)
mkdir -p logs_extra
BASE="--episodes 100000 --update-every 2 --prefill 5000 --action-repeat 5 --control attitude --threads 1"
for seed in 0 1 2 3 4; do
  echo "python3 train.py --algo TD3M --seed $seed $BASE --max-steps 200000 --eval-every-steps 10000 --out runs_abl > logs_extra/TD3M_s${seed}.log 2>&1"
  echo "python3 train.py --algo PPO --seed $seed $BASE --max-steps 2000000 --eval-every-steps 40000 --out runs_long > logs_extra/PPO_s${seed}.log 2>&1"
  echo "python3 train.py --algo TD3 --seed $seed $BASE --max-steps 1000000 --eval-every-steps 20000 --out runs_long > logs_extra/TD3_s${seed}.log 2>&1"
done | xargs -P 2 -I{} bash -c "{}"
python3 evaluate.py --runs runs_long --algos TD3 PPO --out results_long
python3 evaluate.py --runs runs_abl --algos TD3M --out results_abl
python3 calc_extra.py
python3 export_extra_data.py --out ../matlab/data
python3 calc_profile.py --mat ../matlab/data
